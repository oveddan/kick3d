"""Step 2: cameras for contact-2..+2 in the four views, and a check against the painted pitch lines.

Usage: uv run -q python experiments/first_kick/timing/cameras.py
Reads  experiments/first_kick/results/bicycle/cameras_v3.json (contact cameras; front and low also hold the +-1 frames of their multi-frame PTZ solves),
       experiments/first_kick/timing/frames/*.png, experiments/first_kick/timing/masks/*.png
Writes experiments/first_kick/timing/cameras.json

How each camera is made (position fixed, so a pure rotation and zoom of the contact camera):
  live, side : background matches contact -> frame (SIFT, static graphics masked, RANSAC drops the players), then rotation and focal are fitted
               so that the contact camera's rays land on the matched pixels. Position and (image-plane) lens distortion kd are held.
  front, low : +-1 are taken from the existing PTZ shot solves; +-2 are registered from the +-1 camera the same way.
               The registration fit of +-1 from the contact frame is reported as a cross-check of the solves.
Check: the contact camera's template lines are projected into each frame, snapped onto the white paint (pitchcam.marks.snap, reach 12 px,
stray samples dropped) and the distance from the snapped paint to the projected line is measured. The same is done with the contact camera
left unmoved ("static") to show what the registration buys. Players are not masked here: snap/keep_smooth drop samples that are not on a line.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
from common import CONTACT, CROPS, OFFSETS, ROOT, TIMING, VIEWS, features, match

from pitchcam.camera import Camera, line_distances
from pitchcam.marks import keep_smooth, snap
from pitchcam.ptz import image_kd, ptz_camera, transfer
from pitchcam.shot import carry_lines
from pitchcam.template import soccer_penalty_area

T = soccer_penalty_area()
SIZE = (1920, 1080)
REACH = 12
MIN_PIXELS = 25


def cam_from_json(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)), float(d["k1"]))


def cam_to_json(cam, **extra):
    return dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), size=list(cam.size), k1=cam.k1, kd=image_kd(cam), **extra)


def register_camera(ref, p_ref, p_new):
    """Rotation and focal of a camera at ref's position that carries ref's pixels p_ref onto p_new. Distortion kd held."""
    kd = image_kd(ref)
    rv0 = cv2.Rodrigues(ref.rotation)[0].ravel()

    def build(x):
        return ptz_camera(ref.position, cv2.Rodrigues(x[1:4])[0], np.exp(x[0]), ref.size, kd)

    def res(x):
        e = transfer(ref, build(x), p_ref) - p_new
        return np.nan_to_num(e, nan=1e3).ravel()

    x0 = np.concatenate([[np.log(ref.focal)], rv0])
    fit = least_squares(res, x0, x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=500)
    cam = build(fit.x)
    e = np.linalg.norm(transfer(ref, cam, p_ref) - p_new, axis=1)
    return cam, float(np.sqrt(np.mean(e**2))), float(np.median(e))


def lines_in_frame(cam, grey):
    tr = carry_lines(cam, T, np.eye(3), SIZE)
    obs = {}
    for n, t in tr.items():
        t = np.asarray(t, float)
        if len(t) > 12:
            t = np.vstack([t[:: max(1, len(t) // 10)], t[-1:]])
        s = snap(grey, t, REACH)
        if len(s) >= MIN_PIXELS:
            k = keep_smooth(s)
            if len(k) >= MIN_PIXELS:
                obs[n] = k
    return obs


def line_error(cam, grey):
    """rms over lines (each line counts equally) of snapped-paint to projected-line distance, px; and per line."""
    obs = lines_in_frame(cam, grey)
    per = {n: float(np.sqrt(np.mean(line_distances(cam, p, T.lines[n]) ** 2))) for n, p in obs.items()}
    med = {n: float(np.median(np.abs(line_distances(cam, p, T.lines[n])))) for n, p in obs.items()}
    rms = float(np.sqrt(np.mean([v**2 for v in per.values()]))) if per else None
    return rms, per, {n: len(p) for n, p in obs.items()}, med


def main():
    stored = json.load(open(ROOT / "experiments/first_kick/results/bicycle/cameras_v3.json"))
    out = {"note": "cameras for contact-2..+2; position fixed to the contact camera's; see experiments/first_kick/timing/cameras.py", "views": {}}
    for v, c in CONTACT.items():
        img = {k: cv2.imread(str(TIMING / "frames" / f"{v}_{c + k}.png")) for k in (0, *OFFSETS)}
        grey = {k: i.min(axis=2) for k, i in img.items()}  # white paint stays bright in the minimum channel
        mask = cv2.imread(str(TIMING / "masks" / f"{v}.png"), 0) > 0
        feats = {k: features(i, mask) for k, i in img.items()}
        cams = {0: cam_from_json(stored[v])}
        info = {0: dict(source="existing contact camera")}
        use_solve = {1: "front_p1", -1: "front_m1"} if v == "front" else {1: "low_p1", -1: "low_m1"} if v == "low" else {}
        for k in (-1, 1, -2, 2):
            ref_k = k - np.sign(k) if (abs(k) == 2 and use_solve) else 0  # +-2 chain from the +-1 solve camera for front/low
            ref_cam = cams[int(ref_k)]
            _, p, q, ncand = match(feats[int(ref_k)], feats[k])
            cam, rms, med = register_camera(ref_cam, p, q)
            if k in use_solve:
                solve_cam = cam_from_json(stored[use_solve[k]])
                # cross-check: where do the contact camera's pixels over the player crop land in frame k under the two cameras?
                ox, oy, s = CROPS[v]
                g = np.array([[ox + s * a, oy + s * b] for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)], float)
                diff = np.linalg.norm(transfer(cams[0], cam, g) - transfer(cams[0], solve_cam, g), axis=1)
                info[k] = dict(source="PTZ shot solve " + use_solve[k], registration_crosscheck_px_over_crop=float(diff.max()),
                               registration_rms_px=rms, n_matches=int(len(p)))
                cams[k] = solve_cam
            else:
                info[k] = dict(source=f"registered from frame {c + int(ref_k)} (rotation+zoom, position fixed)", registration_rms_px=rms,
                               registration_median_px=med, n_matches=int(len(p)), n_candidates=int(ncand))
                cams[k] = cam
        rows = {}
        for k in (0, *sorted(OFFSETS, key=lambda x: (abs(x), x))):
            rms, per, n, med = line_error(cams[k], grey[k])
            srms, sper, _, _ = line_error(cams[0], grey[k]) if k else (None, {}, {}, {})
            rows[k] = dict(line_rms_px=rms, per_line_rms=per, per_line_samples=n, line_median_abs_px=med, static_contact_camera_line_rms_px=srms)
            ox, oy, s = CROPS[v]
            ctr = np.array([[ox + s / 2, oy + s / 2]])
            shift = float(np.linalg.norm(transfer(cams[0], cams[k], ctr) - ctr)) if k else 0.0
            rows[k]["background_shift_at_player_px"] = shift
            print(f"{v:5s} k={k:+d} frame {c + k}: line rms {rms if rms is None else round(rms, 2)} px over {len(per)} lines {sorted(per)}  "
                  f"(static contact camera: {None if srms is None else round(srms, 2)})  shift at player {shift:.1f}px  "
                  f"{info[k].get('registration_rms_px', '')}")
            if "registration_crosscheck_px_over_crop" in info[k]:
                print(f"       existing solve vs registration over the crop: max {info[k]['registration_crosscheck_px_over_crop']:.2f} px")
        out["views"][v] = {str(c + k): dict(offset=k, camera=cam_to_json(cams[k]), **info[k], check=rows[k]) for k in cams}
    (TIMING / "cameras.json").write_text(json.dumps(out, indent=1))
    print("wrote experiments/first_kick/timing/cameras.json")


if __name__ == "__main__":
    main()
