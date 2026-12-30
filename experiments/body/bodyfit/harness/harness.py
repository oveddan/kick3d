"""Hidden-foot test harness (Pulisic). Any body fitter can be plugged in; it hides feet from the fitter and scores where the fitter puts them.

    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/harness/harness.py        # self-test on made-up data, writes selftest.json here

THE FITTER INTERFACE
    fitter(obs, cams) -> X   or   (X, info)
      obs["offsets"]  (T,) int      frames from ball contact, every 2nd frame, 60 frames a second
      obs["views"]    ["live", "side", "front"]          order of axis 1 below
      obs["joints"]   16 names (common.OURS)             order of axis 2 below
      obs["xy"]       (T, 3, 16, 2) float  pixels in the 1920x1080 frame; NaN where hidden, so a hidden joint cannot be read
      obs["shown"]    (T, 3, 16) bool      False = hidden from the fitter
      cams[t][v]      camera dict: position, rotation, focal, k1, k2 (project with experiments/body/baseline/sam3d/common.project)
      X               (T, 16, 3) float     metres, world axes, finite for every joint at every offset
      info            optional dict of JSON values, kept per fold (weights etc.)
    The fitter must be a module-level function (it is sent to worker processes) and must use nothing but its two arguments.
    Each test hands it its own deep copy of the cameras and the masked observations. The worker process is never sent the clip, the marks or the hidden
    joints; it checks that every hidden joint is NaN before calling the fitter. Scoring happens afterwards, in the parent process.
    A fitter that leaves a scored case without an answer stops the run. Only no_body may; its gaps are counted.

LEFT AND RIGHT, decided again inside every test (name_sides)
    clip["xy"] holds the RAW model joints with the model's own left/right labels. In a test the hidden foot joints are blanked FIRST; then the project's own rule
    (triangulate_n.resolve_lr) names legs and arms at each moment from what is left: of the four ways to exchange left and right between the three angles take the
    one whose rays meet best (keep the labels if the gain is under 4.5 px), then the orientation that changes the fewest angles. Only that moment's shown joints
    enter. No reference body enters: with three angles the rule never looks at one, and it is handed NaN to prove it.
    The hidden feet of a picture take the names its shown leg joints were given, and the automatic truth is scored under those names. Hand marks keep their own.

TRUTH, two kinds, never mixed
    hand  the person's blind marks, status "placed". Real truth, few. Toes: the 3D toe is pushed 15% along the foot to the boot tip before
          projecting, as in the main table of handmarks/score. The hand marks are read here for scoring only and are never passed to a fitter.
    auto  the automatic 2D joint that was hidden. Many, but the same model made it: this measures SELF-CONSISTENCY, NOT ACCURACY.
          Where the model itself was wrong, a good fitter is punished for being right.
UNIT  percent of his height in the picture, H_px = focal * tall / depth, the same number as handmarks/score/predictions.json.

HIDING SCHEMES, fixed here before any result was seen
    angle   one angle's feet for the whole clip (3 folds)
    window  all feet in all angles for 2, 4 or 6 neighbouring sampled moments (4, 8, 12 frames), every position with at least one shown moment
            on each side (78 folds)
    marked  the feet in exactly the hand-marked pictures of one moment (21 folds)
    none    nothing hidden (1 fold); its scores are kept apart from "shown feet", which come from the folds above
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):   # same arithmetic on every run
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/body/baseline/sam3d"))
import common as C  # noqa: E402

VIEWS = ["live", "side", "front"]
JOINTS = C.OURS
FEET = ["left_ankle", "right_ankle", "left_toe", "right_toe"]
FJ = [C.IDX[n] for n in FEET]
WINDOWS = (2, 4, 6)      # sampled moments = 4, 8, 12 frames
STRIDE = 1               # window positions: every one
PUSH = 0.15              # boot tip = toe + 15% of the foot, as handmarks/score
SEED = 20261222
EXCHANGED = ("live_-012", "side_-014")   # pictures where the marker seems to have exchanged left and right (handmarks/score/summary.md)
PHASES = ("run-up", "contact", "after")
SCHEMES = ("angle", "window", "marked")
CHAINS = ("legs", "arms")
MAY_SKIP = ("no_body",)  # the only method allowed to leave a case unanswered
POOLED = "case-pooled, mostly window tests"


def phase(o):
    return "run-up" if o < -16 else "contact" if o <= 8 else "after"


# ---------------------------------------------------------------- the real clip
def load_clip():
    """Raw automatic joints (the model's own left/right labels), cameras, hand marks, height in pixels."""
    import fit_kick as F
    D = F.load()
    offs = D["offs"]
    body = json.loads((ROOT / "experiments/body/baseline/sam3d/fit_kick/body.json").read_text())["moments"]
    tall = json.loads((ROOT / "handmarks/score/predictions.json").read_text())["tall_m"]
    cams = [[D["cams"][t, v] for v in range(3)] for t in range(len(offs))]
    # scoring unit only; never passed to a fitter
    H = np.array([[c["focal"] * tall / C.cam_z(c, C.hip_mid({n: np.array(body[str(o)]["joints"][n]) for n in ("left_hip", "right_hip")})) for c in cams[t]]
                  for t, o in enumerate(offs)])
    # fit_kick.load() applied the pipeline's left/right decisions, made with all joints: undo them. They are kept only to count how many names change.
    old = np.array([[[v in D["tri"][str(o)]["lr_flipped_views"][c] for c in CHAINS] for v in VIEWS] for o in offs])
    raw = _exchange(D["U"], old)
    marks, pictures = [], []
    for f in sorted((ROOT / "handmarks/marks").glob("*.json")):
        m = json.loads(f.read_text())
        t, v = offs.index(m["offset"]), VIEWS.index(m["view"])
        pictures.append((t, v))
        for n in FEET:
            q = m["blind"]["marks"][n]
            if q["status"] == "placed":
                marks.append(dict(id=m["picture"], t=t, v=v, joint=n, xy=[q["x"], q["y"]]))
    return dict(offsets=np.array(offs), xy=raw, old_exchanged=old, cams=cams, H=H, marks=marks, pictures=sorted(pictures))


# ---------------------------------------------------------------- left and right
def _exchange(xy, ex):
    """Exchange left and right of whole chains. xy (T,3,16,2), ex (T,3,2) bool in the order of CHAINS."""
    import triangulate_n as TN
    out = xy.copy()
    for t, v, c in np.argwhere(ex):
        out[t, v] = TN.swap_chain(out[t, v], TN.CHAINS[CHAINS[c]])
    return out


_NAMES = {}   # keyed by ALL inputs of the decision (cameras and masked joints of one moment), so nothing hidden can come back through it


def name_sides(masked, cams):
    """masked: raw joints with the hidden ones already NaN. -> exchanged (T,3,2) bool, margin (T,2) px between the chosen names and the model's labels"""
    import triangulate_n as TN
    ex, margin = np.zeros((len(masked), 3, 2), bool), np.zeros((len(masked), 2))
    for t in range(len(masked)):
        k = (masked[t].tobytes(), json.dumps(cams[t], sort_keys=True))
        if k not in _NAMES:
            fl, info = TN.resolve_lr(dict(zip(VIEWS, cams[t])), {n: masked[t, v].copy() for v, n in enumerate(VIEWS)}, VIEWS, np.full((16, 3), np.nan))
            assert all(info[c]["named_by"].startswith("model labels") for c in CHAINS), "the naming asked for a reference body"
            _NAMES[k] = [[fl[c][n] for c in CHAINS] for n in VIEWS], [info[c]["margin_px"] for c in CHAINS]
        ex[t], margin[t] = _NAMES[k]
    return ex, margin


def _mask(clip, hide):
    shown = np.isfinite(clip["xy"]).all(-1)
    shown[:, :, FJ] &= ~hide[:, :, None]
    xy = clip["xy"].copy()
    xy[~shown] = np.nan
    return xy


def named_truth(clip, hide):
    """The automatic joints, hidden ones included, under the names decided WITHOUT the hidden ones. For scoring only."""
    return _exchange(clip["xy"], name_sides(_mask(clip, hide), clip["cams"])[0])


def naming_report(clip, folds):
    """How often the names decided from shown joints differ from the pipeline's all-joints names."""
    out, least = [], np.inf
    for f in folds:
        ex, margin = name_sides(_mask(clip, f["hide"]), clip["cams"])
        for t, v in np.argwhere((ex != clip["old_exchanged"]).any(-1)):
            out.append(dict(fold=f["name"], picture=f"{VIEWS[v]} {clip['offsets'][t]:+d}", chains=[c for i, c in enumerate(CHAINS) if ex[t, v, i] != clip["old_exchanged"][t, v, i]], feet_hidden=bool(f["hide"][t, v])))
        hidden = f["hide"].any(1) & ex[..., 0].any(1)
        least = min(least, margin[hidden, 0].min()) if hidden.any() else least
    n = len(folds) * len(clip["offsets"]) * 3
    return dict(test_picture_pairs=n, pairs_with_feet_hidden=int(sum(f["hide"].sum() for f in folds)), names_changed=len(out), changed=out,
                smallest_gain_px_of_a_leg_exchange_made_with_feet_hidden=None if np.isinf(least) else float(least), exchange_needs_px=4.5)


# ---------------------------------------------------------------- folds
def make_folds(clip):
    """-> list of dict(scheme, name, hide (T,3) bool): the pictures whose four foot joints are hidden."""
    T = len(clip["offsets"])
    out = [dict(scheme="none", name="none", hide=np.zeros((T, 3), bool))]
    for v, n in enumerate(VIEWS):
        h = np.zeros((T, 3), bool)
        h[:, v] = True
        out.append(dict(scheme="angle", name=f"angle {n}", hide=h))
    for w in WINDOWS:
        for a in range(1, T - w, STRIDE):
            h = np.zeros((T, 3), bool)
            h[a:a + w] = True
            out.append(dict(scheme="window", name=f"window {2 * w} frames from {clip['offsets'][a]:+d}", hide=h))
    for t in sorted({t for t, _ in clip["pictures"]}):
        h = np.zeros((T, 3), bool)
        for t2, v in clip["pictures"]:
            if t2 == t:
                h[t, v] = True
        out.append(dict(scheme="marked", name=f"marked {clip['offsets'][t]:+d}", hide=h))
    return out


def observations(clip, hide):
    masked = _mask(clip, hide)
    xy = _exchange(masked, name_sides(masked, clip["cams"])[0])
    return dict(offsets=clip["offsets"].copy(), views=list(VIEWS), joints=list(JOINTS), xy=xy, shown=np.isfinite(xy).all(-1))


# ---------------------------------------------------------------- the baseline without a body
def triangulate(cams, uv):
    """Linear rays, then least squares on pixels (as experiments/body/bodyfit/floor/floor.py). No outlier handling."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, u in zip(cams, uv):
        d = C.unproject_dir(c, u)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ np.array(c["position"], float)
    X0 = np.linalg.solve(A, b)
    return least_squares(lambda X: np.concatenate([C.project(c, X) - u for c, u in zip(cams, uv)]), X0, method="lm", xtol=1e-10, ftol=1e-10).x


def no_body(obs, cams):
    """Each joint, each moment on its own from the shown angles; fewer than two shown: straight line in time across the gap.
    Before the first or after the last placed moment it is undefined (NaN): the only 'fitter' allowed to do that."""
    T = len(obs["offsets"])
    X = np.full((T, 16, 3), np.nan)
    for j in range(16):
        for t in range(T):
            vs = [v for v in range(3) if obs["shown"][t, v, j]]
            if len(vs) >= 2:
                X[t, j] = triangulate([cams[t][v] for v in vs], [obs["xy"][t, v, j] for v in vs])
        ok = np.where(np.isfinite(X[:, j, 0]))[0]
        for k in range(3):
            X[:, j, k] = np.interp(np.arange(T), ok, X[ok, j, k], left=np.nan, right=np.nan)
    return X


# ---------------------------------------------------------------- scoring
def project_all(cams, P):
    """P (T, n, 3) -> (T, 3, n, 2)"""
    out = np.full((len(P), 3, P.shape[1], 2), np.nan)
    for t in range(len(P)):
        for v in range(3):
            for j in range(P.shape[1]):
                if np.isfinite(P[t, j]).all():
                    p = C.project(cams[t][v], P[t, j])
                    if p is not None:
                        out[t, v, j] = p
    return out


def score(clip, fold, X):
    """-> list of cases, one per foot joint and picture (auto truth) and per placed mark (hand truth)."""
    P = X[:, FJ]
    tip = P.copy()
    tip[:, 2:] += PUSH * (P[:, 2:] - P[:, :2])
    uv, uvt = project_all(clip["cams"], P), project_all(clip["cams"], tip)
    auto = named_truth(clip, fold["hide"])
    rows = []

    def add(truth, t, v, k, e, **kw):
        px = float(np.linalg.norm(e))
        o = int(clip["offsets"][t])
        rows.append(dict(truth=truth, scheme=fold["scheme"], fold=fold["name"], offset=o, phase=phase(o), view=VIEWS[v], joint=FEET[k], kind=FEET[k].split("_")[1],
                         hidden=bool(fold["hide"][t, v]), px=px, pct=100 * px / clip["H"][t, v], **kw))
    for t in range(len(X)):
        for v in range(3):
            for k, j in enumerate(FJ):
                if np.isfinite(auto[t, v, j]).all():
                    add("auto", t, v, k, uv[t, v, k] - auto[t, v, j])
    for m in clip["marks"]:
        k = FEET.index(m["joint"])
        t, v = m["t"], m["v"]
        kx = k ^ 1 if m["id"] in EXCHANGED else k     # secondary score: left and right exchanged in the two suspect pictures
        xy = np.array(m["xy"], float)
        add("hand", t, v, k, uvt[t, v, k] - xy, id=m["id"], pct_exchanged=float(100 * np.linalg.norm(uvt[t, v, kx] - xy) / clip["H"][t, v]),
            pct_no_push=float(100 * np.linalg.norm(uv[t, v, k] - xy) / clip["H"][t, v]))
    return rows


def stats(rows, key="pct"):
    """Not rounded: decisions are made from these numbers. Round when printing."""
    a = np.array([[r[key], r["px"]] for r in rows], float).reshape(-1, 2)
    ok = np.isfinite(a[:, 0])
    out = dict(n=int(ok.sum()), undefined=int((~ok).sum()))
    if ok.any():
        q = np.percentile(a[ok], [50, 90], axis=0)
        out.update(median_pct=float(q[0, 0]), p90_pct=float(q[1, 0]))
        if key == "pct":
            out.update(median_px=float(q[0, 1]), p90_px=float(q[1, 1]))
    return out


def require_answers(name, rows):
    """A body fitter must answer every scored case: finite 3D that projects into the picture."""
    if name in MAY_SKIP:
        return
    bad = [r for r in rows if not all(np.isfinite(r[k]) for k in ("pct", "px", "pct_exchanged", "pct_no_push") if k in r)]
    if bad:
        raise RuntimeError(f"{name} left {len(bad)} scored cases unanswered, first: {bad[0]['fold']}, {bad[0]['view']} {bad[0]['offset']:+d}, {bad[0]['joint']}")


def summarise(rows):
    """rows of ONE method -> nested tables. 'all' pools every hidden case of the three schemes; a mark or joint is counted once per fold that hides it."""
    out = {}
    for truth in ("hand", "auto"):
        for kind in ("ankle", "toe"):
            R = [r for r in rows if r["truth"] == truth and r["kind"] == kind]
            H, S, N = ([r for r in R if r["hidden"]], [r for r in R if not r["hidden"] and r["scheme"] != "none"], [r for r in R if r["scheme"] == "none"])
            d = dict(hidden=stats(H), shown=stats(S), nothing_hidden=stats(N))
            d["hidden_by_scheme"] = {s: stats([r for r in H if r["scheme"] == s]) for s in ("angle", "window", "marked")}
            d["hidden_by_angle_hidden"] = {v: stats([r for r in H if r["scheme"] == "angle" and r["view"] == v]) for v in VIEWS}
            d["hidden_by_window"] = {f"{2 * w} frames": stats([r for r in H if r["fold"].startswith(f"window {2 * w} ")]) for w in WINDOWS}
            d["hidden_by_phase"] = {p: stats([r for r in H if r["phase"] == p]) for p in PHASES}
            d["shown_by_phase"] = {p: stats([r for r in S if r["phase"] == p]) for p in PHASES}
            d["hidden_by_scheme_and_phase"] = {s: {p: stats([r for r in H if r["scheme"] == s and r["phase"] == p]) for p in PHASES} for s in ("angle", "window", "marked")}
            if truth == "hand":
                for nm, key in (("two_pictures_exchanged", "pct_exchanged"), ("toe_not_pushed", "pct_no_push")):
                    d[nm] = dict(hidden=stats(H, key), shown=stats(S, key), nothing_hidden=stats(N, key), hidden_by_scheme={s: stats([r for r in H if r["scheme"] == s], key) for s in ("angle", "window", "marked")})
            out[f"{truth}/{kind}"] = d
    return out


TRUTHS = {"hand exchanged": ("hand", "pct_exchanged"), "hand as placed": ("hand", "pct"), "auto": ("auto", "pct")}


def summarise_common(rows_by_method):
    """THE HEADLINE TABLE: hidden feet, every method on the same cases (those every method answered), pooled and by scheme."""
    key = lambda r: (r["truth"], r["fold"], r["offset"], r["view"], r["joint"])
    ids, answered, skipped = None, None, {}
    for m, R in rows_by_method.items():
        require_answers(m, R)
        H = [r for r in R if r["hidden"]]
        k = {key(r) for r in H}
        assert len(k) == len(H) and (ids is None or k == ids), f"{m} was not asked the same cases"
        ids = k
        ok = {key(r) for r in H if np.isfinite(r["pct"])}
        answered = ok if answered is None else answered & ok
        skipped[m] = {f"{t}/{j}": sum(1 for r in H if r["truth"] == t and r["kind"] == j and key(r) not in ok) for t in ("hand", "auto") for j in ("ankle", "toe")}
    table = {}
    for m, R in rows_by_method.items():
        H = [r for r in R if r["hidden"] and key(r) in answered]
        table[m] = {f"{n}/{j}": {s: stats([r for r in H if r["truth"] == t and r["kind"] == j and s in ("pooled", r["scheme"])], q) for s in ("pooled",) + SCHEMES}
                    for n, (t, q) in TRUTHS.items() for j in ("ankle", "toe")}
    return dict(pooled_means=POOLED, cases_asked=len(ids), cases_answered_by_all=len(answered), unanswered=skipped, table=table)


def print_common(S):
    print(f"hidden feet, median/90th percentile, % of height, same {S['cases_answered_by_all']} of {S['cases_asked']} cases for every method; pooled = {POOLED}")
    for k in next(iter(S["table"].values())):
        for m, d in S["table"].items():
            print(f"  {k:22s}{m:13s}" + " | ".join(f"{s} {q['median_pct']:.2f}/{q['p90_pct']:.2f} n{q['n']}" for s, q in d[k].items()))
    for m, d in S["unanswered"].items():
        print(f"  unanswered, {m}: {sum(d.values())} {d}")


# ---------------------------------------------------------------- running
def check_hidden(obs, hide):
    """hide (T,3) bool is the test's own list of pictures, not taken from obs."""
    xy, shown = obs["xy"], obs["shown"]
    feet = np.zeros(shown.shape, bool)
    feet[:, :, FJ] = hide[:, :, None]
    assert np.isnan(xy[feet]).all(), "a hidden foot joint reached the fitter"
    assert not shown[feet].any(), "a hidden foot joint is marked as shown"
    assert np.isnan(xy[~shown]).all() and np.isfinite(xy[shown]).all(), "shown does not match the joints"


def _fit_one(job):
    """Runs in the worker. It gets the masked observations, its own cameras and the list of hidden pictures: no clip, no marks, no truth."""
    fitter, obs, cams, hide = job
    check_hidden(obs, hide)
    t0 = time.perf_counter()
    r = fitter(obs, cams)
    sec = time.perf_counter() - t0
    X, info = r if isinstance(r, tuple) else (r, {})
    return np.asarray(X, float), info, sec


def run(fitters, clip, workers=None):
    """fitters: {name: function}. -> dict(folds, X {name: (folds, T, 16, 3)}, info, seconds, rows)"""
    folds = make_folds(clip)
    masked = [observations(clip, f["hide"]) for f in folds]
    jobs = ((fn, copy.deepcopy(o), copy.deepcopy(clip["cams"]), f["hide"].copy()) for fn in fitters.values() for f, o in zip(folds, masked))
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    if workers == 1:
        R = [_fit_one(j) for j in jobs]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            R = pool.map(_fit_one, list(jobs), chunksize=1)      # results come back in job order, whatever order they finish in
    out = dict(folds=folds, X={}, info={}, seconds={}, rows={})
    for a, n in enumerate(fitters):
        q = R[a * len(folds):(a + 1) * len(folds)]
        for f, r in zip(folds, q):
            assert r[0].shape == (len(clip["offsets"]), 16, 3), (n, r[0].shape)
            if n not in MAY_SKIP and not np.isfinite(r[0]).all():
                raise RuntimeError(f"{n} left joints undefined in test {f['name']}")
        out["X"][n] = np.array([r[0] for r in q])
        out["info"][n] = [r[1] for r in q]
        out["seconds"][n] = [r[2] for r in q]
        out["rows"][n] = [x for f, r in zip(folds, q) for x in score(clip, f, r[0])]
        require_answers(n, out["rows"][n])
    return out


# ---------------------------------------------------------------- self-test on made-up data
def synthetic(noise_auto=2.0, noise_hand=3.0, seed=SEED):
    """A made-up body with stiff bones running along a smooth known path through the real cameras' view. -> clip, true path (T,16,3)"""
    real = load_clip()                      # cameras, height scale and which pictures are marked; no joint or mark position is used
    T = len(real["offsets"])
    t = np.arange(T) / (T - 1)
    body = json.loads((ROOT / "experiments/body/baseline/sam3d/fit_kick/body.json").read_text())["moments"]
    hip = lambda o: (np.array(body[str(o)]["joints"]["left_hip"]) + np.array(body[str(o)]["joints"]["right_hip"])) / 2
    root = np.outer(1 - t, hip(-30)) + np.outer(t, hip(30)) + np.outer(np.sin(np.pi * t), [0, 0, .5]) + [0, 0, .3]
    J = {}
    unit = lambda a, s: np.stack([np.sin(a), 0 * a, -np.cos(a)], -1) * s
    side = np.array([0, 1.0, 0])
    J["neck"] = root + [0, 0, .55]
    J["head"] = J["neck"] + [0, 0, .14]
    for s, g in (("left", 1), ("right", -1)):
        w = 2 * np.pi * 1.5 * t + (0 if g > 0 else np.pi)
        J[f"{s}_shoulder"] = J["neck"] + g * .17 * side
        J[f"{s}_elbow"] = J[f"{s}_shoulder"] + unit(.6 * np.sin(w + np.pi), .28)
        J[f"{s}_wrist"] = J[f"{s}_elbow"] + unit(.6 * np.sin(w + np.pi) + .8, .25)
        J[f"{s}_hip"] = root + g * .075 * side
        J[f"{s}_knee"] = J[f"{s}_hip"] + unit(.8 * np.sin(w), .41)
        J[f"{s}_ankle"] = J[f"{s}_knee"] + unit(.8 * np.sin(w) - .5 - .4 * np.cos(w), .39)
        J[f"{s}_toe"] = J[f"{s}_ankle"] + unit(.8 * np.sin(w) + 1.1, .19)
    X = np.stack([J[n] for n in JOINTS], 1)
    rng = np.random.default_rng(seed)
    xy = project_all(real["cams"], X)
    assert np.isfinite(xy).all()
    xy = xy + rng.normal(0, 1, xy.shape) * noise_auto
    marks = []
    for (a, v) in real["pictures"]:
        for n in FEET:
            P = X[a, C.IDX[n]]
            if "toe" in n:
                P = P + PUSH * (P - X[a, C.IDX[n.replace("toe", "ankle")]])
            marks.append(dict(id=f"made-up {a} {v}", t=a, v=v, joint=n, xy=(C.project(real["cams"][a][v], P) + rng.normal(0, 1, 2) * noise_hand).tolist()))
    return dict(real, xy=xy, marks=marks), X


def _raises(error, text, f, *a, **k):
    try:
        f(*a, **k)
    except error as e:
        return text in str(e)
    return False


def guards(true, clean):
    """Break the rules on purpose; every entry must be True. true, clean: the made-up body and its noise-free clip."""
    folds = {f["name"]: f["hide"] for f in make_folds(clean)}
    out = {}
    hide = folds["window 8 frames from -4"]
    t, v = np.argwhere(hide)[0]
    ok = lambda o, c: true
    fit = lambda o: _fit_one((ok, o, clean["cams"], hide))
    good = observations(clean, hide)
    fit(good)
    leak = copy.deepcopy(good)
    leak["xy"][t, v, FJ[0]] = clean["xy"][t, v, FJ[0]]
    out["one_leaked_hidden_joint_is_caught"] = _raises(AssertionError, "reached the fitter", fit, leak)
    leak["shown"][t, v, FJ[0]] = True
    out["also_when_marked_as_shown"] = _raises(AssertionError, "reached the fitter", fit, leak)
    flag = copy.deepcopy(good)
    flag["shown"][t, v, FJ[0]] = True
    out["hidden_joint_marked_as_shown_is_caught"] = _raises(AssertionError, "marked as shown", fit, flag)
    hole = true.copy()
    hole[3, C.IDX["left_toe"]] = np.nan
    out["fitter_with_undefined_3d_stops_the_run"] = _raises(RuntimeError, "undefined", run, {"hole": lambda o, c: hole}, clean, workers=1)
    behind = true.copy()
    cam = clean["cams"][3][0]
    behind[3, C.IDX["left_toe"]] = np.array(cam["position"]) - 5 * np.array(cam["rotation"])[2]
    out["fitter_whose_joint_does_not_project_stops_the_run"] = _raises(RuntimeError, "unanswered", run, {"behind": lambda o, c: behind}, clean, workers=1)

    def vandal(o, c):
        c[0][0]["focal"] = 1.0
        o["xy"][:] = 0
        return true
    before = json.dumps(clean["cams"])
    R = run({"vandal": vandal, "after": lambda o, c: true + 0 * c[0][0]["focal"] if c[0][0]["focal"] != 1.0 else true + 9}, clean, workers=1)
    out["a_fitter_cannot_change_cameras_or_joints_for_others"] = before == json.dumps(clean["cams"]) and max(r["px"] for m in R["rows"] for r in R["rows"][m]) < 1e-6
    # names: exchange the legs of some pictures; the names must be recovered with the feet hidden, and hidden feet must not matter
    ex = np.zeros((len(true), 3, 2), bool)
    ex[4:28, 1, 0] = True
    mixed = dict(clean, xy=_exchange(clean["xy"], ex))
    noise = dict(mixed, xy=mixed["xy"].copy())
    every = np.ones((len(true), 3), bool)
    noise["xy"][:, :, FJ] = np.random.default_rng(SEED).uniform(0, 1000, noise["xy"][:, :, FJ].shape)
    out["exchanged_legs_are_recovered_with_all_feet_hidden"] = bool((name_sides(_mask(mixed, every), clean["cams"])[0] == ex).all() and np.array_equal(named_truth(mixed, every), clean["xy"]))
    out["nonsense_in_hidden_feet_does_not_change_the_names"] = bool((name_sides(_mask(noise, every), clean["cams"])[0] == ex).all())
    out["the_same_nonsense_shown_does_change_them"] = bool((name_sides(noise["xy"], clean["cams"])[0] != ex).any())
    return out


def selftest():
    res = {}
    A, B = 2.0, 3.0                                 # px noise per axis: automatic joints, hand marks
    ray = lambda s: (s * np.sqrt(2 * np.log(2)), s * np.sqrt(2 * np.log(10)))    # median and 90th percentile of a 2D error with s px per axis
    clip, true = synthetic(A, B)
    seen = []

    def perfect(obs, cams):
        assert np.isnan(obs["xy"][~obs["shown"]]).all() and np.isfinite(obs["xy"][obs["shown"]]).all()
        seen.append(int((~obs["shown"]).sum()))
        return true
    R = run({"perfect": perfect}, clip, workers=1)
    want = [4 * int(f["hide"].sum()) for f in R["folds"]]
    res["hidden_joints_never_reach_the_fitter"] = seen == want
    S = summarise(R["rows"]["perfect"])
    res["perfect_fitter_hidden_px"] = {}
    ok = True
    for truth, s in (("auto", A), ("hand", B)):
        # pooled over every fold; a joint is hidden by several folds, so its one noise draw repeats: compare against its own expected value and the plain draws
        h = np.concatenate([[r["px"] for r in R["rows"]["perfect"] if r["truth"] == truth and r["kind"] == k and r["hidden"] and r["scheme"] == "angle"] for k in ("ankle", "toe")])
        got = np.percentile(h, [50, 90])
        tol = 0.12
        good = bool(np.all(np.abs(got / np.array(ray(s)) - 1) < tol))
        ok &= good
        res["perfect_fitter_hidden_px"][truth] = dict(noise_px_per_axis=s, n=len(h), median=round(float(got[0]), 2), expected_median=round(ray(s)[0], 2),
                                                      p90=round(float(got[1]), 2), expected_p90=round(ray(s)[1], 2), within_12_percent=good)
        res["perfect_fitter_hidden_px"][truth]["all_schemes_ankle_toe_median_p90"] = [[S[f"{truth}/{k}"]["hidden"][q] for q in ("median_px", "p90_px")] for k in ("ankle", "toe")]
    clean, true0 = synthetic(0, 0)
    R0 = run({"perfect": lambda o, c: true0, "no_body": no_body, "shifted": lambda o, c: true0 + [0, 0, .10]}, clean, workers=1)
    mx = lambda m, f: max(r["px"] for r in R0["rows"][m] if f(r) and np.isfinite(r["px"]))
    res["no_noise_perfect_fitter_max_px"] = round(mx("perfect", lambda r: True), 6)
    res["no_noise_no_body_one_angle_hidden_max_px"] = round(mx("no_body", lambda r: r["scheme"] == "angle"), 4)
    sh = [r["pct"] for r in R0["rows"]["shifted"] if r["truth"] == "auto" and r["hidden"]]
    res["fitter_wrong_by_10cm_upwards_median_pct"] = round(float(np.median(sh)), 2)
    res["10cm_is_about_pct"] = round(100 * .10 / json.loads((ROOT / "handmarks/score/predictions.json").read_text())["tall_m"], 2)
    res["folds"] = {s: sum(f["scheme"] == s for f in R["folds"]) for s in ("none", "angle", "window", "marked")}
    res["guards"] = guards(true0, clean)
    # the height unit must be handmarks/score's own
    P = json.loads((ROOT / "handmarks/score/predictions.json").read_text())["pictures"]
    c = load_clip()
    res["max_difference_from_score_H_px"] = round(max(abs(c["H"][list(c["offsets"]).index(p["offset"]), VIEWS.index(p["view"])] - p["H_px"]) for p in P.values()), 9)
    res["passed"] = bool(ok and all(res["guards"].values()) and res["hidden_joints_never_reach_the_fitter"] and res["no_noise_perfect_fitter_max_px"] < 1e-6 and res["no_noise_no_body_one_angle_hidden_max_px"] < .01
                         and abs(res["fitter_wrong_by_10cm_upwards_median_pct"] - res["10cm_is_about_pct"]) < 1.0 and res["max_difference_from_score_H_px"] < 1e-6)
    return res


if __name__ == "__main__":
    r = selftest()
    (HERE / "selftest.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    assert r["passed"], "SELF-TEST FAILED"
