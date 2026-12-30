"""Cameras from the hosted keypoints, with autocam's learned path unchanged: learned_solve.solve (PnP starts, solver, paint search) and judge.judge.
    uv run python experiments/camera/autocam_rf/solve.py dev            # the 28 development-shot frames, every candidate version and threshold -> work/dev_solve.json
    uv run python experiments/camera/autocam_rf/solve.py final M:V:THR [M:V:THR]   # all 70 frames -> work/final_solve.json
The points are given PnLCalib's numbers so that its code path reads them; points under the threshold are dropped, the rest get confidence 1,
so learned_solve's own three thresholds (.15, .3, .5) all see the same points. No lines are given: these models do not find any."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from schema import ROOT, turn, points
from raw import FR, best
from rf import DEV, W
from shots import frame, hand
import assign as A, learned_solve as B
from judge import judge  # noqa: F401
from run_all import pack
from evaluate import compare
THRS = (.05, .3, .5, .7); CAND = ("soccer-field-localization:9", "soccer-field-localization:8", "football-field-detection-f07vi:15", "football-field-detection-f07vi:14")
PNL = [1, 4, 8, 20, 24, 28, 9, 21, 45, 5, 31, 34, 25, 2, 32, 35, 29, 6, 33, 36, 26, 57, 10, 22, 3, 7, 11, 23, 27, 30, 50, 52]       # class_id -> PnLCalib number


def check_table():
    """The two numberings must name the same places (PnLCalib's far end is given with the far goal as origin)."""
    P = points(7.32); Q = turn(P)
    for i, k in enumerate(PNL):
        X, right = B.world(k); assert np.linalg.norm((Q if right else P)[i] - X) < .15, (i, k, X, P[i], Q[i])


def rec(a, thr): return dict(kp={PNL[q["class_id"]]: [q["x"], q["y"], 1.0] for q in best(a) if q["confidence"] >= thr}, lines={})


def one(e, jobs):
    im = frame(e["clip"], e["frame"]); h = hand(e["clip"], e["shot"], e["off"])[0]; ev = A.Evidence(im); k = f"{e['clip']}_{e['frame']}"; out = []; done = {}
    for mv, thr in jobs:
        A.ERRORS.clear(); m, v = mv.split(":"); r0 = rec(json.loads((W / f"{m}_{v}.json").read_text())[k], thr); key = json.dumps([mv, r0])
        if key not in done:
            t = time.time(); err = None
            try: raw, solved, r = B.solve(ev, r0)
            except Exception as x: raw = solved = r = None; err = repr(x)
            o = pack(r, h, time.time() - t); o.pop("feats", None); done[key] = dict(o, network_only=raw and compare(raw, h), network_plus_solver=solved and compare(solved, h), errors=dict(A.ERRORS), error=err)
        out.append(dict(e, model=mv, thr=thr, n_points=len(r0["kp"]), dev_shot=(e["clip"], e["shot"]) in DEV, **done[key]))
    return out


if __name__ == "__main__":
    check_table()
    if sys.argv[1] == "dev": F, J, O = [e for e in FR if (e["clip"], e["shot"]) in DEV], [(c, t) for c in CAND for t in THRS], W / "dev_solve.json"
    else: F, J, O = FR, [(":".join(a.split(":")[:2]), float(a.split(":")[2])) for a in sys.argv[2:]], W / "final_solve.json"
    R = []
    with ProcessPoolExecutor(10) as p:
        for f in as_completed([p.submit(one, e, J) for e in F]):
            R += f.result(); O.write_text(json.dumps(R))
            for r in f.result(): print(r["clip"], r["shot"], r["off"], r["model"], r["thr"], "n", r["n_points"], r["accepted"], r.get("vs_hand", {}).get("mean_px"), r["check"].get("why"), r["seconds"], r["error"], flush=True)
