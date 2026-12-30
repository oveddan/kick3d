"""Joint solve of each shot's camera from the tracked features, with held-out features, then a per-frame score.

    uv run python pipeline/ronaldo/solve_shots.py SHOT

Model (default): one camera position and one lens distortion (kd, pitchcam.ptz units) for the shot; rotation and
focal per frame; principal point at the image centre. Alternative: position free per frame (tied to the shot's
position by a 0.5 m Gaussian). The alternative is kept only if the held-out features improve by more than 10 % AND
0.2 px in median (the penalty for the extra freedom); otherwise the fixed position stands.

Held-out features (HOLDOUT, about a fifth of the named features of each shot, elevated ones included where seen)
never enter any fit; they are only measured.

Frames with fewer than 2 fitted features are carried by background matches to the nearest solved frame.

Per frame: paint_rms_px (used features), heldout_rms_px, n_features, spread (fraction of the picture inside the
convex hull of the used paint pixels), and a verdict:
  good   used rms <= 2 px, >= 3 features, held-out rms <= 3 px where any is seen, spread >= 0.04
  fail   used rms > 3.5 px or held-out rms > 5 px
  weak   anything in between, or a frame carried by matches only
  unsolvable  no features and no matches
"""
import json
import sys

import cv2
import numpy as np

from common import HERE, SHOTS, SIZE, Frames, cam_json, cam_of
from pitchcam.ptz import image_kd, transfer
from solver import feat_res, fit_rotation, per_feature, rms_of, solve_shot
from track import kp, match

WORK = HERE / "work"
HOLDOUT = {
    "live": ["crossbar", "six_left", "box_right"],
    "high_wide": ["crossbar", "six_left", "box_right"],
    "behind": ["post_right", "six_right"],
    "side_slow": ["crossbar", "box_right"],
    "low_goal": ["crossbar"],
    "pitch_level": ["crossbar", "touch_left"],
    "tight": [],
}
MAXPIX = 60


def thin(feats, held):
    out = {}
    for n, p in feats.items():
        if n in held:
            continue
        p = np.asarray(p, float)
        if len(p) > MAXPIX:
            p = p[np.linspace(0, len(p) - 1, MAXPIX).astype(int)]
        out[n] = p
    return out


def spread(feats):
    pts = [np.asarray(p, float) for p in feats.values()]
    if not pts:
        return 0.0
    pts = np.vstack(pts).astype(np.float32)
    if len(pts) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(pts)) / (SIZE[0] * SIZE[1]))


def verdict(rms, n, held, sp, carried):
    if n == 0 and not carried:
        return "unsolvable"
    if (rms is not None and rms > 3.5) or (held is not None and held > 5):
        return "fail"
    if carried or rms is None:
        return "weak"
    if rms <= 2 and n >= 3 and (held is None or held <= 3) and sp >= 0.04:
        return "good"
    return "weak"


def run(shot, model="auto", kd_bound=0.05):
    tr = json.load(open(WORK / f"{shot}_track.json"))
    frames = sorted(int(f) for f in tr["frames"])
    held = set(HOLDOUT.get(shot, []))
    feats = {f: tr["frames"][str(f)]["features"] for f in frames}
    starts = {f: cam_of(tr["frames"][str(f)]["camera"]) for f in frames}
    fit_frames = [f for f in frames if len(thin(feats[f], held)) >= 2]
    ff = [thin(feats[f], held) for f in fit_frames]
    st = [starts[f] for f in fit_frames]
    results = {}
    for name, free in (("fixed", False), ("free", True)):
        if model != "auto" and model != name:
            continue
        cams, pos, kd = solve_shot(ff, st, kd_bound=kd_bound, free_position=free, pos_sigma=0.5)
        ho = []
        for f, c in zip(fit_frames, cams):
            hf = {n: p for n, p in feats[f].items() if n in held}
            if hf:
                ho.append(rms_of(per_feature(c, hf)))
        used = [rms_of(per_feature(c, x)) for c, x in zip(cams, ff)]
        results[name] = dict(cams=dict(zip(fit_frames, cams)), pos=pos, kd=kd, held_median=float(np.median(ho)) if ho else None,
                             used_median=float(np.median(used)))
        print(shot, name, "pos", np.round(pos, 2), "kd", round(kd, 4), "used median", round(results[name]["used_median"], 2),
              "held-out median", None if not ho else round(float(np.median(ho)), 2), "n held frames", len(ho))
    choice = "fixed"
    if "free" in results and results["free"]["held_median"] is not None and results["fixed"]["held_median"] is not None:
        a, b = results["fixed"]["held_median"], results["free"]["held_median"]
        if b < 0.9 * a and a - b > 0.2:
            choice = "free"
    R = results[choice]
    cams = dict(R["cams"])
    # frames without enough features: carried by matches from the nearest solved frame
    rest = [f for f in frames if f not in cams]
    carried = set()
    if rest:
        F = Frames()
        for f in sorted(rest, key=lambda f: min(abs(f - g) for g in cams)):
            g = min(cams, key=lambda g: abs(f - g))
            m = match(kp(F.get(g)), kp(F.get(f)))
            if m is None:
                continue
            cams[f] = fit_rotation(thin(feats[f], held), cams[g], [(cams[g], m[0], m[1])])
            carried.add(f)
    out = {}
    for f in frames:
        if f not in cams:
            out[f] = dict(verdict="unsolvable", camera=None, paint_rms_px=None, heldout_rms_px=None, n_features=0, n_heldout=0, spread=0)
            continue
        c = cams[f]
        uf = {n: p for n, p in feats[f].items() if n not in held}
        hf = {n: p for n, p in feats[f].items() if n in held}
        pu, ph = per_feature(c, uf), per_feature(c, hf)
        ru, rh = rms_of(pu), rms_of(ph)
        sp = spread(uf)
        out[f] = dict(camera=cam_json(c), paint_rms_px=None if ru is None else round(ru, 2), heldout_rms_px=None if rh is None else round(rh, 2),
                      n_features=len(uf), n_heldout=len(hf), spread=round(sp, 3), per_feature={k: round(v, 2) for k, v in {**pu, **ph}.items()},
                      verdict=verdict(ru, len(uf), rh, sp, f in carried),
                      source=("carried by background matches from the nearest solved frame; " if f in carried else "") +
                      f"joint shot solve ({choice} position, shared kd), features: {tr['frames'][str(f)]['source']}")
    summary = dict(shot=shot, model=choice, models={k: dict(position=np.round(v["pos"], 3).tolist(), kd=round(v["kd"], 4), held_median_px=v["held_median"],
                                                         used_median_px=v["used_median"]) for k, v in results.items()},
                   position=np.round(R["pos"], 3).tolist(), kd=round(R["kd"], 4), holdout=sorted(held))
    json.dump(dict(summary=summary, frames={str(f): v for f, v in out.items()}), open(WORK / f"{shot}_solved.json", "w"))
    v = [o["verdict"] for o in out.values()]
    hm = [o["heldout_rms_px"] for o in out.values() if o.get("heldout_rms_px") is not None]
    print(shot, "model", choice, {k: v.count(k) for k in ("good", "weak", "fail", "unsolvable")},
          "median used", np.median([o["paint_rms_px"] for o in out.values() if o.get("paint_rms_px") is not None]),
          "median held-out", np.median(hm) if hm else None)
    return out


if __name__ == "__main__":
    run(sys.argv[1], *(sys.argv[2:3] or ["auto"]))
