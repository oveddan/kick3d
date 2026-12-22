"""Pictures and numbers for the "automatic camera, step by step" part of the page. Runs the real code in autocam/ again on two frames and keeps what it finds on the way.
    uv run python v2/build_autocam.py [--cache FILE]     (a few minutes; --cache keeps the solved cameras so that a second run only redraws)
Needs autocam/work (frames and the network's stored answers). Writes v2/autocam.json, and pictures in v2/autocam/ (footage: ignored by git). Writes nothing in autocam/."""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "autocam"))
import cv2, numpy as np                                                        # noqa: E402
import assign as A, learned_solve as B, judge as J                             # noqa: E402
from common import sample_feature                                              # noqa: E402
from draw import NEAR                                                          # noqa: E402
from evaluate import PTS, compare                                              # noqa: E402
from lines import grass_mask                                                   # noqa: E402
from shots import CONTACT, frame, hand                                         # noqa: E402

SHOTS = [("ronaldo", "high_wide"), ("ronaldo", "pitch_level")]
WAYS = ("classical", "learned_MV"); THR = .15                                  # .15: the lowest confidence learned_solve.starts uses
OUT = HERE / "autocam"


def solve(job):
    (clip, shot), way = job; n = CONTACT[clip, shot]; ev = A.Evidence(frame(clip, n))
    return job, A.classical(ev.im, ev)[0] if way == "classical" else B.solve(ev, B.REC["MV"][f"{clip}_{n}"])[2]


def outline(cam):
    """{marking: [polyline, ...]} in picture pixels, drawn the way autocam/draw.py does."""
    out = {}
    for n in NEAR:
        q, ok = sample_feature(cam, n, 400); ok = ok & (np.abs(np.nan_to_num(q, nan=1e6) - [960, 540]) < [1300, 900]).all(1); runs = np.split(np.arange(len(q)), np.nonzero(np.diff(ok.astype(int)))[0] + 1)
        L = [q[r] for r in runs if ok[r[0]] and len(r) > 1]
        if L: out[n] = [cv2.approxPolyDP(p.astype(np.float32), .15, False)[:, 0].round(1).tolist() for p in L]
    return out


def paint_share(ev, cam, want, tol=4.0):
    """The visible template in half-metre pieces, on paint or not: the same test as the ground part of assign.score, checked against its share P."""
    a3, b3, idx = A.FINE; m3 = (a3 + b3) / 2; c = (m3 - cam.position) @ cam.rotation.T; r = np.hypot(*(c[:, :2] / np.where(c[:, 2:] > .3, c[:, 2:], 1)).T)
    a, b, m = cam.project(a3), cam.project(b3), cam.project(m3); hit, miss, tot = [], [], [0., 0.]
    for i in range(len(m)):
        if not (c[i, 2] > .3 and r[i] < A.safe(cam) and np.isfinite([a[i], b[i]]).all() and 4 < m[i, 0] < 1900 and 4 < m[i, 1] < 1076): continue
        L = float(np.linalg.norm(a[i] - b[i])); x, y = m[i].astype(int); on = ev.dt[y, x] < tol
        if L >= 900 or not (on or ev.grass[y, x] > 0): continue
        (hit if on else miss).append(np.r_[a[i], b[i]].round(1).tolist()); tot[0] += L * on; tot[1] += L
    P = tot[0] / max(tot[1], 150); assert abs(P - want) < 1e-3, ("paint share not reproduced", P, want)
    return dict(hit=hit, miss=miss)


def worst(auto, h):
    """Where the two cameras disagree most, among the points evaluate.compare uses."""
    p, q = h.project(PTS), auto.project(PTS); c = (PTS - h.position) @ h.rotation.T; r = np.hypot(*(c[:, :2] / np.where(c[:, 2:] > .3, c[:, 2:], 1)).T); lim = 9 if h.k1 >= 0 else .9 / np.sqrt(-3 * h.k1)
    ok = (c[:, 2] > .3) & (r < lim) & (np.nan_to_num(p, nan=-1) >= 0).all(1) & (np.nan_to_num(p, nan=1e6) < [1920, 1080]).all(1); d = np.where(ok, np.linalg.norm(np.nan_to_num(q - p, nan=0), axis=1), -1); i = int(d.argmax())
    return dict(auto=q[i].round(2).tolist(), hand=p[i].round(2).tolist(), px=round(float(d[i]), 2))


def one(clip, shot, res, stored):
    n = CONTACT[clip, shot]; im = frame(clip, n); ev = A.Evidence(im); h, _ = hand(clip, shot); J_ = {w: J.judge(res[w]) for w in WAYS}; S = {w: res[w] and res[w]["check"]["S"] for w in WAYS}
    # the rule of autocam/post.py: accepted ones only, learned unless classical scores higher at 3 decimals; where all are refused, show the camera there is
    ok = [(round(S[w], 3), w) for w in WAYS if J_[w]["accepted"]]; way = max(ok)[1] if ok else next(w for w in WAYS if res[w]); assert (max(ok)[1] if ok else None) == stored["combined"]["source"]
    r, j = res[way], J_[way]; cam, q = r["cam"], r["check"]; vs = compare(cam, h); old = stored[way]
    print(shot, way, vs, j, "stored:", old["vs_hand"], old["score"])
    assert abs(vs["mean_px"] - old["vs_hand"]["mean_px"]) < .1 and abs(q["P"] - old["score"]["P"]) < .005 and j["accepted"] == old["accepted"], "differs from autocam/results.json"
    cv2.imwrite(str(OUT / f"{clip}_{shot}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    g = grass_mask(im) > 0; pic = (im * .25).astype(np.uint8); pic[g] = (im[g] * .55 + np.array([60, 90, 20]) * .45).astype(np.uint8)
    pic[cv2.dilate(ev.t.astype(np.uint8), np.ones((3, 3))) > 0] = (255, 255, 255); cv2.imwrite(str(OUT / f"{clip}_{shot}_paint.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rec = B.REC["MV"][f"{clip}_{n}"]; L = lambda p: np.asarray(p, float).round(1).tolist()     # noqa: E731
    net = dict(points=[[*L(v[:2]), round(v[2], 2)] for v in rec["kp"].values() if v[2] >= THR], lines=[[B.LN[int(i)], *L([v[0], v[1], v[3], v[4]]), round(min(v[2], v[5]), 2)] for i, v in rec["lines"].items() if min(v[2], v[5]) >= THR and np.hypot(v[0] - v[3], v[1] - v[4]) >= 25],
               camera=res["learned_MV"] is not None)
    return dict(clip=clip, shot=shot, frame=n, picture=f"autocam/{clip}_{shot}.jpg", paint=f"autocam/{clip}_{shot}_paint.jpg", way=way, scores={w: S[w] and round(S[w], 3) for w in WAYS}, tried=res["classical"].get("n_hyp"),
                lines=[L(np.r_[l["a"], l["b"]]) for l in ev.lines], net=net, found={k: L(v) for k, v in r["feats"].items()},
                auto=outline(cam), hand=outline(h), vs_hand=vs, worst=worst(cam, h), on_paint=paint_share(ev, cam, q["P"]), hand_P=round(A.score(ev, h, 4.0)["P"], 3),
                check=dict(accepted=j["accepted"], why=j["why"], n=j["n"], P=round(q["P"], 3), goal=None if q["goal"] is None else round(q["goal"], 3), loo=j["loo_median_px"], loo_worst=j["loo_worst_px"], sd=j["sd_rel"]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None
    if cache and cache.exists(): R = pickle.loads(cache.read_bytes())
    else:
        with ProcessPoolExecutor(4) as p: R = dict(p.map(solve, [(s, w) for s in SHOTS for w in WAYS]))
        if cache: cache.write_bytes(pickle.dumps(R))
    D = json.loads((ROOT / "autocam/results.json").read_text()); stored = {(c["clip"], c["shot"]): c for c in D["contact"]}
    assert not any(stored[s]["dev_shot"] for s in SHOTS); t = D["split"]["contact"]["non_dev_shots"]["combined"]
    pitch = {n: [A.pts3(n, 1.0)[:, :2].round(2).tolist()] for n in A.GROUND}
    out = dict(limits=J.LIMITS, headline=dict(shots=t["frames"], accepted=t["accepted"]), pitch=pitch, shots=[one(*s, {w: R[s, w] for w in WAYS}, stored[s]) for s in SHOTS])
    (HERE / "autocam.json").write_text(json.dumps(out, separators=(",", ":"))); print((HERE / "autocam.json").stat().st_size, "bytes")
