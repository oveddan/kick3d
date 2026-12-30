"""Follow every segmented player in pitch metres, match them across the replays, and name the kicker without a hand-placed point. Offline.

    uv run -q --with matplotlib --with scipy python experiments/tracking/pitch/track_pitch.py

Reads (never writes) pipeline/ronaldo/auto/{plan,speed}.json, pipeline/ronaldo/auto/seg/*.json, pipeline/ronaldo/cameras.json and the video.
pipeline/ronaldo/auto/index.json (the seed-based tracker) is read only by score(), after everything has been decided.

1  Each outline gives one ray: through its lowest row, at the outline's middle column. Where that ray meets the grass is his place IF his lowest
   visible point is on the ground. It is not when he is in the air or his feet are hidden, so every place along the ray where the point would be
   0-1.3 m up is kept as a hypothesis, with a mild cost for height and a cost for an implausible body size at that distance.
2  Per shot, one integer program over the whole window picks the tracks: random walk in metres per REAL second, 10 m/s gate, kit colour, a price per
   new track, each outline used once, overlapping duplicate outlines not both used. Each track is then smoothed (height >= 0, bounded acceleration).
3  Tracks of different shots are joined when they are at the same place at the same real time and wear the same kit.
4  Kicker: the identity whose outlines are nearest the ball at the strike, the ball's 3D place coming from speed.json.
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, milp  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUTO = ROOT / "pipeline/ronaldo/auto"
W, H, LENGTH, WIDTH = 1920, 1080, 105.0, 68.0
SHOTS = ["live", "high_wide", "behind", "side_slow", "pitch_level"]
ZMAX = 1.3            # highest the lowest visible point of a player may be, m
VMAX = 10.0           # fastest a player moves, m/s
Q = 5.0               # random walk: metres^2 per second
GAP = 6               # frames a player may be missing
START, DET = 3.0, 1.5  # price of a track's start (and of its end); reward for explaining an outline of confidence 1
LIFT = 6.0            # price per metre of height and second
COLOUR, SIZE = 1.0, 1.0   # weights of kit colour inside a shot and of body size; set to 0 in ablations
load = lambda p: json.loads(Path(p).read_text())  # noqa: E731


# ---------- camera ----------
def rays(cam, px):
    """Pixels -> unit world directions, lens bend undone."""
    d = (np.atleast_2d(np.asarray(px, float)) - [W / 2, H / 2]) / cam["focal"]
    xy = d.copy()
    for _ in range(30):
        xy = d / (1 + cam.get("k1", 0) * (xy ** 2).sum(1, keepdims=True))
    r = np.c_[xy, np.ones(len(xy))] @ np.array(cam["rotation"])
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def project(cam, X):
    c = np.array(cam["rotation"]) @ (np.asarray(X, float) - cam["position"])
    q = c[:2] / c[2]
    return cam["focal"] * q * (1 + cam.get("k1", 0) * (q @ q)) + [W / 2, H / 2]


# ---------- 1. outlines ----------
def read_shot(shot, plan, views, cap):
    dets = []
    cams = {int(e["frame"]): e for e in views[shot]["frames"].values()}
    es = sorted((e for e in plan if e["shot"] == shot), key=lambda e: e["frame"])
    assert [e["frame"] for e in es] == list(range(es[0]["frame"], es[0]["frame"] + len(es))), f"{shot}: the plan has gaps or repeats; frames are read in order"
    cap.set(cv2.CAP_PROP_POS_FRAMES, es[0]["frame"])
    for e in es:
        ok, img = cap.read()
        assert ok
        rec, ce = load(AUTO / "seg" / f"{e['id']}.json"), cams[e["frame"]]
        hsv, lab = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
        teal = cv2.inRange(hsv, (90, 110, 50), (120, 255, 255)) > 0        # limits as measured in pipeline/ronaldo/auto/track.py
        yellow = cv2.inRange(hsv, (20, 120, 90), (34, 255, 255)) > 0
        kept, (x0, y0, x1, y1) = [], rec["region"]
        for k, i in sorted(enumerate(rec["instances"]), key=lambda x: -x[1]["confidence"]):
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(np.array(p, float) + [x0, y0]).astype(np.int32) for p in i["polygons"]], 1)
            m = m > 0
            if m.sum() < 60 or any((m & o["m"]).sum() / (m | o["m"]).sum() > 0.8 for o in kept):
                continue
            ys, xs = np.nonzero(m)
            lo, hi = ys.min(), ys.max()
            band = m.copy(); band[: int(lo + 0.15 * (hi - lo))] = False; band[int(lo + 0.55 * (hi - lo)) + 1:] = False
            pts = np.c_[xs, ys].astype(np.float32)
            (_, _), (a, b), _ = cv2.minAreaRect(pts)
            kept.append(dict(shot=shot, frame=e["frame"], t=e["t"], k=k, conf=i["confidence"], m=m, area=int(m.sum()), c=[float(xs.mean()), float(ys.mean())],
                             box=[int(xs.min()), int(lo), int(xs.max()) + 1, int(hi) + 1], foot=[float(np.median(xs)), float(np.percentile(ys, 99.5))],
                             span=float(max(a, b)), lab=lab[band].mean(0), teal=float(teal[m].mean()), yellow=float(yellow[m].mean()),
                             edge=[n for n, v in (("left", xs.min() <= x0 + 3), ("right", xs.max() >= x1 - 4), ("top", lo <= y0 + 3), ("bottom", hi >= y1 - 4)) if v],
                             cam=ce["camera"], verdict=ce["verdict"]))
        for a, b in combinations(range(len(kept)), 2):
            if (kept[a]["m"] & kept[b]["m"]).sum() > 0.5 * min(kept[a]["area"], kept[b]["area"]):
                kept[a].setdefault("clash", []).append(kept[b]["k"])
        dets += kept
    return dets


def kit(teal, yellow):
    return "yellow" if yellow > 0.2 else "teal" if teal > 0.25 else "other" if teal < 0.15 else "?"


def hypotheses(d, ground_only=False):
    """Places along the ray of his lowest point: list of (distance along the ray, x, y, height, unary cost)."""
    C, r = np.array(d["cam"]["position"]), rays(d["cam"], [d["foot"]])[0]
    flat = np.linalg.norm(r[:2])
    ground = -C[2] / r[2] if r[2] < -1e-6 else np.inf
    d["C"], d["r"], d["ground"] = C, r, (C + ground * r)[:2] if ground < 200 else None
    if ground_only:
        s = [ground] if ground < 200 else []
    else:
        s = np.linspace(3, 120, 2000); z = C[2] + s * r[2]
        s = s[(z >= 0) & (z <= ZMAX)]
        if len(s):
            s = np.linspace(s.max(), s.min(), int(np.ceil((s.max() - s.min()) * flat / 0.6)) + 1)
    out = []
    for v in s:
        P = C + v * r
        size = d["span"] * v / d["cam"]["focal"]                       # metres his longest side would be there
        u = SIZE * 0.5 * ((size - 1.85) / (0.35 if size > 1.85 else 0.7)) ** 2
        if -3 < P[0] < LENGTH + 3 and abs(P[1]) < WIDTH / 2 + 3 and u < 6:
            out.append((v, P[0], P[1], max(P[2], 0.0), u))
    return out


# ---------- 2. tracks within a shot ----------
def track_shot(dets, ground_only=False):
    frames = sorted({d["frame"] for d in dets}); tm = {d["frame"]: d["t"] for d in dets}
    dt1 = (tm[frames[-1]] - tm[frames[0]]) / (len(frames) - 1)
    nodes, by = [], defaultdict(list)
    for n, d in enumerate(dets):
        for h in hypotheses(d, ground_only):
            by[d["frame"]].append(len(nodes)); nodes.append((n, *h))
    N = len(nodes); A = np.array(nodes); det = A[:, 0].astype(int); xy = A[:, 2:4]; z = A[:, 4]
    dirs = np.array([dets[i]["r"][:2] / np.linalg.norm(dets[i]["r"][:2]) for i in det])
    lab, teal = np.array([dets[i]["lab"] for i in det]), np.array([dets[i]["teal"] for i in det])
    I, J, CE = [], [], []
    for a, f in enumerate(frames):
        for g in frames[a + 1: a + 1 + GAP]:
            i, j = np.array(by[f], int), np.array(by[g], int)
            if not len(i) or not len(j):
                continue
            dt, D = tm[g] - tm[f], xy[j][None] - xy[i][:, None]
            along = np.einsum("ijk,ik->ij", D, dirs[i]); across = np.sqrt(np.maximum((D ** 2).sum(2) - along ** 2, 0))
            dz = np.abs(z[j][None] - z[i][:, None])
            ok = (np.maximum(np.hypot(along, across) - 0.6, 0) <= VMAX * dt) & (dz <= 5 * dt + 0.15)
            c = across ** 2 / (2 * (Q * dt + 0.1 ** 2)) + along ** 2 / (2 * (Q * dt + 0.3 ** 2)) + COLOUR * 0.5 * (np.linalg.norm(lab[j][None] - lab[i][:, None], axis=2) / 20) ** 2
            c = c + COLOUR * 0.5 * ((teal[j][None] - teal[i][:, None]) / 0.2) ** 2 + 0.5 * ((g - f) - 1)
            a_, b_ = np.nonzero(ok & (c < 8)); I += list(i[a_]); J += list(j[b_]); CE += list(c[a_, b_])
    I, J, E = np.array(I, int), np.array(J, int), len(I)
    unary = 0.3 * A[:, 5] + LIFT * z * dt1 - DET * np.array([dets[i]["conf"] for i in det])
    # variables: edges, starts, ends.   node use = in-edges + start = out-edges + end
    nv = E + 2 * N
    cost = np.r_[np.array(CE) + unary[J] if E else [], START + unary, np.full(N, START)]
    e, n = np.arange(E), np.arange(N)
    flow = coo_matrix((np.r_[np.ones(E), np.ones(N), -np.ones(E), -np.ones(N)], (np.r_[J, n, I, n], np.r_[e, E + n, e, E + N + n])), (N, nv))
    use = coo_matrix((np.ones(E + N), (np.r_[det[J], det[n]], np.r_[e, E + n])), (len(dets), nv)).tocsr()
    cons = [LinearConstraint(flow, 0, 0), LinearConstraint(use, -np.inf, 1)]
    at = {(d["frame"], d["k"]): q for q, d in enumerate(dets)}
    pairs = [(q, at[d["frame"], k]) for q, d in enumerate(dets) for k in d.get("clash", [])]
    if pairs:
        cons.append(LinearConstraint(use[[p[0] for p in pairs]] + use[[p[1] for p in pairs]], -np.inf, 1))
    heads = max(Counter(d["frame"] for d in dets).values())
    cap = coo_matrix((np.ones(N), (np.zeros(N, int), E + n)), (1, nv))       # head count: at most the busiest frame + 3 who enter or leave
    cons.append(LinearConstraint(cap, 0, heads + 3))
    sol = milp(cost, constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, 1), options={"time_limit": 1800})  # long enough on a loaded machine; a capped solve is refused below
    assert sol.x is not None, sol.message                                    # a solve that is not optimal is judged by the caller
    x = sol.x > 0.5; nxt = {I[q]: J[q] for q in np.nonzero(x[:E])[0]}
    tracks = []
    for s in np.nonzero(x[E:E + N])[0]:
        path = [s]
        while path[-1] in nxt:
            path.append(nxt[path[-1]])
        if len(path) * dt1 >= 0.04 and len(path) >= 2:
            tracks.append(smooth([dets[det[p]] for p in path], A[path, 1], ground_only))
    tracks.sort(key=lambda t: -len(t["dets"]))
    return tracks, dict(outlines=len(dets), hypotheses=N, edges=E, tracks=len(tracks), cap=heads + 3, cap_reached=bool(x[E:E + N].sum() >= heads + 3), optimal=sol.status == 0)


def smooth(ds, s0, ground_only):
    """Continuous places for one track: along each ray (unknown distance), near a path of bounded acceleration."""
    t = np.array([d["t"] for d in ds]); n = len(ds); R, b = [], []
    def row(idx, val, rhs, sd):  # noqa: E306
        r = np.zeros(3 * n); r[idx] = np.array(val) / sd; R.append(r); b.append(rhs / sd)
    dt1 = np.median(np.diff(t)); lo, hi = np.zeros(n), np.zeros(n)
    for i, d in enumerate(ds):
        C, r = d["C"], d["r"]
        for a in (0, 1):
            row([i, n + 2 * i + a], [r[a], -1], -C[a], 0.15 / np.sqrt(min(1, dt1 / 0.04)))
        row([i], [r[2]], -C[2], 0.8 / np.sqrt(dt1 / 0.04) / 0.5)
        row([i], [1], s0[i], 3.0 / np.sqrt(dt1 / 0.04))
        ends = [q for q in ((-C[2] / r[2], (ZMAX - C[2]) / r[2]) if abs(r[2]) > 1e-6 else (3, 120)) if q > 0]
        lo[i], hi[i] = (min(ends), max(ends)) if len(ends) == 2 else (3, ends[0] if ends else 120)
        lo[i], hi[i] = max(min(lo[i], s0[i]), 1) - 1e-3, min(max(hi[i], s0[i]), 120) + 1e-3
        if ground_only: lo[i], hi[i] = s0[i] - 1e-3, s0[i] + 1e-3
    for i in range(1, n - 1):
        h0, h1 = t[i] - t[i - 1], t[i + 1] - t[i]; w = 2 / (h0 + h1)
        for a in (0, 1):
            row([n + 2 * (i - 1) + a, n + 2 * i + a, n + 2 * (i + 1) + a], [w / h0, -w / h0 - w / h1, w / h1], 0, 10 / np.sqrt((h0 + h1) / 2 / 0.04))
    x = lsq_linear(np.array(R), np.array(b), (np.r_[lo, np.full(2 * n, -200)], np.r_[hi, np.full(2 * n, 200)])).x
    z = np.array([max(0.0, d["C"][2] + x[i] * d["r"][2]) for i, d in enumerate(ds)])
    return dict(dets=ds, t=t, xy=x[n:].reshape(-1, 2), z=z, teal=float(np.median([d["teal"] for d in ds])), yellow=float(np.median([d["yellow"] for d in ds])))


# ---------- 3. the same player in different shots ----------
def at_times(tr, grid):
    ok = (grid >= tr["t"][0] - 1e-6) & (grid <= tr["t"][-1] + 1e-6)
    return np.c_[np.interp(grid, tr["t"], tr["xy"][:, 0]), np.interp(grid, tr["t"], tr["xy"][:, 1])], ok


GRID = np.arange(-12, 13) * 0.04


def cov(tr):
    """How well one camera places him: 0.35 m across the view, 0.2 m of height error turned into distance along it."""
    d = tr["dets"][len(tr["dets"]) // 2]; C = d["C"]; v = tr["xy"].mean(0) - C[:2]; dist = np.linalg.norm(v); v /= dist
    dep = min(0.35 + 0.2 * dist / max(C[2] - tr["z"].mean(), 0.3), 3.0)
    P = np.outer(v, v)
    return dep ** 2 * P + 0.35 ** 2 * (np.eye(2) - P)


def pair_gap(a, b):
    """(normalised distance, metres, common instants) of two tracks, medians over the instants both are seen."""
    pa, oa = at_times(a, GRID); pb, ob = at_times(b, GRID); ok = oa & ob
    if ok.sum() < 4:
        return None
    D = pa[ok] - pb[ok]; m = np.sqrt(np.einsum("ij,jk,ik->i", D, np.linalg.inv(cov(a) + cov(b)), D))
    return float(np.median(m)), float(np.median(np.linalg.norm(D, axis=1))), int(ok.sum())


def match(tracks):
    """Join tracks of all shots, best agreement first; never two of the same shot that are seen at the same time."""
    T = [(s, i) for s in SHOTS for i in range(len(tracks[s]))]; tr = {k: tracks[k[0]][k[1]] for k in T}
    gap = {}
    for a, b in combinations(T, 2):
        ka, kb = kit(tr[a]["teal"], tr[a]["yellow"]), kit(tr[b]["teal"], tr[b]["yellow"])
        if a[0] != b[0] and (ka == kb or "?" in (ka, kb)):
            g = pair_gap(tr[a], tr[b])
            if g: gap[a, b] = g
    group = {k: {k} for k in T}
    def cost(A, B):  # noqa: E306
        for a in A:
            for b in B:
                if a[0] == b[0] and min(tr[a]["t"][-1], tr[b]["t"][-1]) - max(tr[a]["t"][0], tr[b]["t"][0]) >= 0.0:
                    return np.inf
                if a[0] != b[0] and pair_gap(tr[a], tr[b]) and (a, b) not in gap and (b, a) not in gap:
                    return np.inf                                       # other kit
        g = [gap.get((a, b)) or gap.get((b, a)) for a in A for b in B]; g = [q for q in g if q]
        if not g or max(q[1] for q in g) > 3.5:
            return np.inf
        return np.average([q[0] for q in g], weights=[q[2] for q in g])
    while True:
        G = list({id(v): v for v in group.values()}.values())
        best = min(((cost(A, B), i, j) for (i, A), (j, B) in combinations(enumerate(G), 2)), default=(np.inf,))
        if best[0] > 2.0:
            break
        u = G[best[1]] | G[best[2]]
        for k in u: group[k] = u
    G = sorted({id(v): v for v in group.values()}.values(), key=lambda g: (-len({k[0] for k in g}), -sum(len(tr[k]["dets"]) for k in g)))
    for n, g in enumerate(G):
        for k in g: tr[k]["id"] = n
    return G, gap


# ---------- 4. the kicker ----------
def ball_gap(tr, ball, xyonly=False, t0=0.0):
    """Metres from the ball at the strike: outline to ball in the picture (default), or his pitch place to the ball's. None if not seen then."""
    near = [i for i in np.argsort(np.abs(tr["t"] - t0)) if abs(tr["t"][i] - t0) <= 0.045][:3]
    if not near: return None
    if xyonly: return float(np.linalg.norm(tr["xy"][near[0]] - ball[:2]))
    out = []
    for i in near:
        d = tr["dets"][i]; p = project(d["cam"], ball); q = np.round(p).astype(int)
        if not (0 <= q[0] < W and 0 <= q[1] < H): continue              # ball outside the picture: nothing to measure to
        px = cv2.distanceTransform((~d["m"]).astype(np.uint8), cv2.DIST_L2, 5)[q[1], q[0]]
        out.append(px * np.linalg.norm(np.array(ball) - d["C"]) / d["cam"]["focal"])
    return float(min(out)) if out else None


def choose(tracks, G, ball):
    tr = lambda k: tracks[k[0]][k[1]]  # noqa: E731
    per, res = {}, []
    for s in SHOTS:
        per[s] = {}
        for i, t in enumerate(tracks[s]):
            g = ball_gap(t, ball)
            if g is not None: per[s][i] = dict(identity=t["id"], outline_to_ball_m=g, place_to_ball_m=ball_gap(t, ball, True), top_height_m=float(np.percentile(t["z"], 90)))
    for n, g in enumerate(G):
        seen = [per[k[0]][k[1]] for k in g if k[1] in per[k[0]]]
        if len({k[0] for k in g if k[1] in per[k[0]]}) < 2: continue
        res.append(dict(identity=n, shots=len(seen), kit=kit(np.median([tr(k)["teal"] for k in g]), np.median([tr(k)["yellow"] for k in g])),
                        **{q: float(np.median([v[q] for v in seen])) for q in ("outline_to_ball_m", "place_to_ball_m", "top_height_m")}))
    res.sort(key=lambda r: r["outline_to_ball_m"])                        # ranked unrounded, written rounded (tidy)
    return res, per


def tidy(x):
    """Round the metres for writing out."""
    if isinstance(x, dict): return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, list): return [tidy(v) for v in x]
    return round(x, 2) if isinstance(x, float) else x


# ---------- score against the seed-based tracker ----------
def truth(dets):
    out = {}
    for e in load(AUTO / "index.json")["entries"]:
        c = [d for d in dets[e["shot"]] if d["frame"] == e["frame"]]
        b = min(c, key=lambda d: np.hypot(*(np.array(d["c"]) - e["mask_centroid"])))
        assert np.hypot(*(np.array(b["c"]) - e["mask_centroid"])) < 1 and b["area"] == e["area_px"]
        out[e["shot"], e["frame"]] = (b["k"], bool(e["uncertain"]))
    return out


def picks_of(tracks, who):
    out = {}
    for s in SHOTS:
        for i, t in enumerate(tracks[s]):
            if who(s, i, t):
                for d in t["dets"]: out[s, d["frame"]] = d["k"]
    return out


def score(picks, gt):
    r = {}
    for s in SHOTS:
        f = [k for k in gt if k[0] == s]
        r[s] = dict(frames=len(f), same=sum(picks.get(k) == gt[k][0] for k in f), none=[k[1] for k in f if k not in picks],
                    other=[k[1] for k in f if k in picks and picks[k] != gt[k][0]])
    r["all"] = dict(frames=len(gt), same=sum(r[s]["same"] for s in SHOTS))
    return r


def ray_check(dets, gt):
    """Camera + clock test with no pitch projection: do the rays through his outline's centre from two shots meet? Uses the seed-based choice; diagnosis only."""
    by = {s: sorted(((d["t"], d) for d in dets[s] if gt[s, d["frame"]][0] == d["k"]), key=lambda x: x[0]) for s in SHOTS}
    out = {}
    for a, b in combinations(SHOTS, 2):
        miss = []
        for first in by[a]:
            q = [first, min(by[b], key=lambda x: abs(x[0] - first[0]))]
            if abs(q[0][0] - q[1][0]) > 0.021: continue
            (Ca, ra), (Cb, rb) = [(np.array(d["cam"]["position"]), rays(d["cam"], [d["c"]])[0]) for _, d in q]
            n = np.cross(ra, rb); miss.append(abs((Cb - Ca) @ n) / np.linalg.norm(n))
        out[f"{a}-{b}"] = round(float(np.median(miss)), 2)
    return out


def main(which=("ground_only", "height_aware"), strict=True):
    plan, speed, views = load(AUTO / "plan.json")["frames"], load(AUTO / "speed.json")["adopted"], load(ROOT / "pipeline/ronaldo/cameras.json")["views"]
    ball = np.array(speed["point"]); cap = cv2.VideoCapture(str(ROOT / "video/Nt8198a0acA/source.f616.mp4"))
    dets = {s: read_shot(s, plan, views, cap) for s in SHOTS}
    runs = {}
    for name in which:
        flat = name == "ground_only"
        tracks, stats = {}, {}
        for s in SHOTS:
            tracks[s], stats[s] = track_shot(dets[s], flat); print(name, s, stats[s], flush=True)
            if strict:  # the reported runs: refuse a solve that ran out of time or was bounded by the head count
                assert stats[s]["optimal"] and not stats[s]["cap_reached"], (name, s, stats[s])
        G, gap = match(tracks); ranked, per = choose(tracks, G, ball)
        runs[name] = dict(tracks=tracks, stats=stats, G=G, gap=gap, ranked=ranked, per=per)
    return dets, runs, ball


def robustness(r, ball, right):
    """How often is the kicker still picked if the ball's place or the moment of the strike is wrong? The kicker = the identity chosen with no error."""
    rng = np.random.default_rng(0); out = {}
    def pick(b, t0):  # noqa: E306
        med = {}
        for n, g in enumerate(r["G"]):
            v = [(k[0], ball_gap(r["tracks"][k[0]][k[1]], b, t0=t0)) for k in g]; v = [x for x in v if x[1] is not None]
            if len({x[0] for x in v}) >= 2: med[n] = np.median([x[1] for x in v])
        return min(med, key=med.get)
    for sd in (0.25, 0.5, 1.0):
        out[f"ball_off_{sd}_m"] = f"{sum(pick(ball + sd * (lambda v: v / np.linalg.norm(v))(rng.normal(size=3)), 0) == right for _ in range(20))}/20"
    for t0 in (-0.2, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.2):
        out[f"strike_{t0:+.2f}_s"] = pick(ball, t0) == right
    return out


def extra(r, dets, best, r_ball):
    """Kicker's place at the strike against the hip triangulated from by-eye marks; pitch-level places against the other shots, by camera verdict."""
    hip = np.array(load(ROOT / "pipeline/ronaldo/cameras.json")["hip_at_contact"]); tr = r["tracks"]; out = {"kicker_to_marked_hip_at_strike_m": {}, "pitch_level_to_other_shots_m": {}}
    for s in SHOTS:
        for t in tr[s]:
            if t["id"] == best and t["t"][0] < 0 < t["t"][-1]:
                p = at_times(t, np.array([0.0]))[0][0]; out["kicker_to_marked_hip_at_strike_m"][s] = round(float(np.linalg.norm(p - hip[:2])), 2)
    by = defaultdict(list)
    for t in tr["pitch_level"]:
        o = [(at_times(q, t["t"])) for s in SHOTS[:4] for q in tr[s] if q["id"] == t["id"]]
        for i, d in enumerate(t["dets"]):
            v = [p[i] for p, ok in o if ok[i]]
            if v: by[d["verdict"]].append(np.linalg.norm(t["xy"][i] - np.median(v, axis=0)))
    out["pitch_level_to_other_shots_m"] = {k: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2), n=len(v)) for k, v in by.items()}
    for s in SHOTS:                                                         # what "his lowest point is on the grass" would say around the strike
        v = [None if d["ground"] is None else float(np.linalg.norm(d["ground"] - t["xy"][i])) for t in tr[s] if t["id"] == best for i, d in enumerate(t["dets"]) if abs(d["t"]) < 0.12]
        ok = [q for q in v if q is not None]
        out.setdefault("kicker_ground_point_off_near_strike", {})[s] = dict(median_m=round(float(np.median(ok)), 1) if ok else None, never_meets_grass_within_200_m=f"{len(v) - len(ok)}/{len(v)}")
        up = {i: t for i, t in enumerate(tr[s]) if t["t"][0] < 0 < t["t"][-1]}
        out.setdefault("highest_track_at_strike_is_kicker", {})[s] = up[max(up, key=lambda i: np.interp(0.0, up[i]["t"], up[i]["z"]))]["id"] == best
        near = {i: g for i, t in up.items() for g in [ball_gap(t, r_ball, True)] if g is not None}
        out.setdefault("place_nearest_ball_is_kicker", {})[s] = up[min(near, key=near.get)]["id"] == best if near else False
    for s in SHOTS:
        n = [len(t["dets"]) for t in tr[s]]; out.setdefault("outlines_in_tracks", {})[s] = f"{sum(n)}/{len(dets[s])}"
        out.setdefault("outlines_touching_region_edge", {})[s] = f"{sum(bool(d['edge']) for d in dets[s])}/{len(dets[s])}"
    return out


DEFAULT = dict(COLOUR=COLOUR, SIZE=SIZE, LIFT=LIFT, Q=Q, START=START)
ABLATIONS = {"as_is": {}, "no_colour_in_shot": {"COLOUR": 0.0}, "no_body_size": {"SIZE": 0.0}, "height_price_half": {"LIFT": 3.0}, "height_price_double": {"LIFT": 12.0},
             "walk_half": {"Q": 2.5}, "walk_double": {"Q": 10.0}, "start_price_half": {"START": 1.5}, "start_price_double": {"START": 6.0}}


def settings():
    """What the ablation numbers depend on; stored with them, so stale ones are not carried into a new results.json."""
    return dict(DEFAULT, ZMAX=ZMAX, VMAX=VMAX, GAP=GAP, DET=DET, changes=ABLATIONS)


def ablate(name):
    globals().update({k: v for d in ABLATIONS.values() for k, v in ((q, DEFAULT[q]) for q in d)}); globals().update(ABLATIONS[name])   # workers are reused: reset first
    dets, runs, ball = main(("height_aware",), strict=False); r = runs["height_aware"]; gt = truth(dets); best = r["ranked"][0]["identity"]
    sc = score(picks_of(r["tracks"], lambda s, i, t: t["id"] == best), gt)
    alone = {s: min(v, key=lambda i: v[i]["outline_to_ball_m"]) for s, v in r["per"].items() if v}
    sa = score(picks_of(r["tracks"], lambda s, i, t: alone.get(s) == i), gt)
    return name, dict(all=sc["all"]["same"], **{s: sc[s]["same"] for s in SHOTS}, each_shot_alone={s: sa[s]["same"] for s in [*SHOTS, "all"]}, kicker_kit=r["ranked"][0]["kit"], tracks=sum(len(v) for v in r["tracks"].values()), identities=len(r["G"]),
                      not_solved_to_optimality=[s for s in SHOTS if not r["stats"][s]["optimal"]], head_cap_reached=[s for s in SHOTS if r["stats"][s]["cap_reached"]])


def report(dets, runs, ball):
    gt = truth(dets); res = {"note": "same = frames where the outline chosen equals the seed-based tracker's (pipeline/ronaldo/auto/index.json)", "ball_at_strike": ball.tolist(), "runs": {}}
    for name, r in runs.items():
        tr, G = r["tracks"], r["G"]; best = r["ranked"][0]["identity"]
        alone = {s: min(r["per"][s], key=lambda i: r["per"][s][i]["outline_to_ball_m"]) for s in SHOTS if r["per"][s]}
        # upper limit: the best single track per shot
        top = {s: max((sum(gt[s, d["frame"]][0] == d["k"] for d in t["dets"]), i) for i, t in enumerate(tr[s])) for s in SHOTS}
        pairs = {}
        for a, b in combinations(SHOTS, 2):
            v = [(tr[a][k[1]]["id"], f"{k[1]}-{q[1]}", pair_gap(tr[a][k[1]], tr[b][q[1]])) for g in G for k in sorted(g) if k[0] == a for q in sorted(g) if q[0] == b]
            v = [(i, ij, x) for i, ij, x in v if x]
            wrong = [x[1] for i, ta in enumerate(tr[a]) for x in [min((pair_gap(ta, tb) for tb in tr[b] if tb["id"] != ta["id"] and pair_gap(ta, tb)), key=lambda x: x[1], default=None)] if x]
            pairs[f"{a}-{b}"] = dict(matched=len({i for i, _, _ in v}), median_m=round(float(np.median([x[1] for _, _, x in v])), 2) if v else None, each_m={f"{i}:{ij}": round(x[1], 2) for i, ij, x in v},  # identity:track-track
                                     kicker_m=round(float(np.median([x[1] for i, _, x in v if i == best])), 2) if any(i == best for i, _, _ in v) else None,
                                     nearest_other_player_m=round(float(np.median(wrong)), 2) if wrong else None)
        res["runs"][name] = dict(per_shot=r["stats"], identities=len(G), identities_in_2_or_more_shots=sum(len({k[0] for k in g}) > 1 for g in G), kicker_candidates=tidy(r["ranked"][:6]),
                                 tracks_at_strike=tidy(r["per"]), kicker_identity=best, kicker_across_shots=score(picks_of(tr, lambda s, i, t: t["id"] == best), gt),
                                 kicker_each_shot_alone=score(picks_of(tr, lambda s, i, t: alone.get(s) == i), gt),
                                 best_single_track={s: f"{top[s][0]}/{sum(k[0] == s for k in gt)}" for s in SHOTS}, pairs=pairs)
    r = runs["height_aware"]; best = r["ranked"][0]["identity"]
    res["robustness_of_kicker_choice"], res["extra"] = robustness(r, ball, best), extra(r, dets, best, ball)
    res["ray_miss_of_seeded_player_m"] = ray_check(dets, gt)
    return res, gt


def tracks_json(dets, r):
    where = {(s, d["frame"], d["k"]): (i, t, j) for s in SHOTS for i, t in enumerate(r["tracks"][s]) for j, d in enumerate(t["dets"])}
    out = {}
    for s in SHOTS:
        out[s] = {}
        for d in dets[s]:
            row = out[s].setdefault(str(d["frame"]), dict(t=d["t"], camera=d["verdict"], players=[])); w = where.get((s, d["frame"], d["k"]))
            row["players"].append(dict(instance=d["k"], conf=d["conf"], box=d["box"], kit=kit(d["teal"], d["yellow"]), region_edge=d["edge"], track=w[0] if w else None, identity=w[1]["id"] if w else None,
                                       xy=np.round(w[1]["xy"][w[2]], 2).tolist() if w else None, low_point_height=round(float(w[1]["z"][w[2]]), 2) if w else None,
                                       xy_if_on_ground=np.round(d["ground"], 2).tolist() if d.get("ground") is not None else None))
    return out


if __name__ == "__main__":
    if "--ablate" in sys.argv:                                              # about 5 minutes; adds "ablations" to results.json
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as ex: ab = dict(ex.map(ablate, ABLATIONS))
        res = load(HERE / "results.json"); res["ablations_frames_same_of_210"], res["ablation_settings"] = ab, settings()
        (HERE / "results.json").write_text(json.dumps(res, indent=1)); print(json.dumps(ab, indent=1)); sys.exit()
    dets, runs, ball = main()
    res, gt = report(dets, runs, ball)
    old = load(HERE / "results.json") if (HERE / "results.json").exists() else {}
    if old.get("ablation_settings") == settings():
        res["ablations_frames_same_of_210"], res["ablation_settings"] = old["ablations_frames_same_of_210"], old["ablation_settings"]
    elif old.get("ablations_frames_same_of_210"):
        print("ablations in results.json were made with other settings: dropped, run --ablate again")
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    (HERE / "tracks.json").write_text(json.dumps(tracks_json(dets, runs["height_aware"])))
    import figures
    figures.draw(dets, runs["height_aware"], res, gt, ball)
    for n, r in res["runs"].items():
        print(n, "kicker", r["kicker_identity"], {s: f"{v['same']}/{v['frames']}" for s, v in r["kicker_across_shots"].items()})
    print(json.dumps({k: res[k] for k in ("robustness_of_kicker_choice", "extra", "ray_miss_of_seeded_player_m")}, indent=1))
