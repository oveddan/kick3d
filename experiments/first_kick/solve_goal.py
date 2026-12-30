"""Re-solve the in-goal ("goal") camera with richer lens models, judged ONLY on pitch markings.

Usage: uv run -q python experiments/first_kick/solve_goal.py
Reads  experiments/first_kick/marks/bicycle/goal.json (line traces), video/pulisic-bicycle-kick.mp4, experiments/first_kick/results/bicycle/cameras_v2.json (old goal camera)
Writes experiments/first_kick/results/bicycle/goal_lens.json

The goal shot (about 3800-4005) is locked off: background registration between 3815 and 4004 moves image corners
by under 1 px. So a per-pixel median over 39 frames removes the players and the same lines can be snapped on that
clean image. Models: k1 only (as before), k1+k2, k1 + free principal point, k1+k2 + principal point.
Tests, none of which touch the player: every line left out in turn and predicted; the penalty arc (never fitted);
the penalty spot (hand-marked centroid on the median image, experiments/first_kick/marks/bicycle/goal.json held_out_points).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import Camera, line_distances, refine_camera, solve_camera  # noqa: E402
from pitchcam.marks import snap, snap_line  # noqa: E402
from solve_front import SIZE, T, held_out_arc, read_frames

FRAMES = list(range(3810, 4004, 5))
NEAR = [np.array([7.2, -7.1, z]) for z in (0.0, 1.0, 2.0)]
MODELS = {"k1": dict(), "k1+k2": dict(k2=True), "k1+pp": dict(principal=True), "k1+k2+pp": dict(k2=True, principal=True)}


def spot_pixel(grey, guess, half=30):
    """Brightest small blob (white-hat) within `half` px of `guess`; None if nothing stands out."""
    x, y = (int(round(v)) for v in guess)
    if not (half <= x < SIZE[0] - half and half <= y < SIZE[1] - half):
        return None
    win = grey[y - half : y + half + 1, x - half : x + half + 1].astype(np.float32)
    hat = win - cv2.morphologyEx(win, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if hat.max() < 15:
        return None
    m = hat > 0.5 * hat.max()
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    k = 1 + int(np.argmax([hat[lab == i].sum() for i in range(1, n)]))
    return np.array([x - half + cent[k][0], y - half + cent[k][1]])


def fit(observed, start, model):
    if not model:
        return solve_camera(observed, T, SIZE, distortion=True)
    return refine_camera(observed, T, start, **MODELS[model])


def ray_shift(a: Camera, b: Camera):
    """cm: how far b's sight lines through a's pixels of the player area pass from the points."""
    out = []
    for p in NEAR:
        d = b.rays(a.project(p[None]))[0]
        v = p - b.position
        out.append(np.linalg.norm(v - (v @ d) * d) * 100)
    return max(out)


def main():
    marks = json.load(open("experiments/first_kick/marks/bicycle/goal.json"))
    images = read_frames(set(FRAMES) | {marks["frame"]})
    median = np.median(np.stack([images[f] for f in FRAMES]), axis=0).astype(np.uint8)
    sources = {"single 3912": images[marks["frame"]].min(axis=2), "median 39 frames": median.min(axis=2)}
    old = json.load(open("experiments/first_kick/results/bicycle/cameras_v2.json"))["goal"]
    old_cam = Camera(old["focal"], np.array(old["rotation"]), np.array(old["position"]), tuple(old["size"]), old["k1"])
    report = {"frames": FRAMES, "models": {}}
    for src, grey in sources.items():
        observed = {n: snap_line(grey, ends, marks.get("reach", 8)) for n, ends in marks["lines"].items()}
        observed = {n: p for n, p in observed.items() if len(p) >= 10}
        print(f"\n== {src}: pixels per line", {n: len(p) for n, p in observed.items()})
        base = solve_camera(observed, T, SIZE, distortion=True).camera
        for model in MODELS:
            s = fit(observed, base, model)
            cam = s.camera
            lolo = {}
            for n in observed:
                rest = {k: v for k, v in observed.items() if k != n}
                try:
                    b2 = solve_camera(rest, T, SIZE, distortion=True).camera
                    c2 = fit(rest, b2, model).camera
                    lolo[n] = float(np.sqrt(np.mean(line_distances(c2, observed[n], T.lines[n]) ** 2)))
                except ValueError:
                    lolo[n] = None
            arc = held_out_arc(cam, grey)
            guess = cam.project(np.array([T.landmarks["penalty_spot"]]))[0]
            found = np.array(marks["held_out_points"]["penalty_spot"], float)
            spot_px = None if found is None else float(np.linalg.norm(found - guess))
            spot_m = None if found is None else (cam.on_ground(found[None])[0][:2] - np.array([11.0, 0])).tolist()
            row = dict(rms=s.rms, per_line=s.per_line, held_out_line_px=lolo, arc=None if arc is None else dict(samples=arc[0], median_px=arc[1]),
                       spot_px=spot_px, spot_found=None if found is None else found.tolist(), spot_ground_error_m=spot_m,
                       focal=cam.focal, k1=cam.k1, k2=cam.k2, principal=None if cam.principal is None else list(cam.principal),
                       position=cam.position.tolist(), rotation=cam.rotation.tolist(), ray_cm_vs_old=ray_shift(old_cam, cam))
            report["models"][f"{src} | {model}"] = row
            lol = [v for v in lolo.values() if v is not None]
            spot_vec = found - guess
            row["spot_vec_px"] = spot_vec.tolist()
            print(f"  {model:9} rms {s.rms:.2f}px  left-out lines median {np.median(lol):.1f} max {max(lol):.1f}px  "
                  f"arc {('%d samples %.1fpx' % arc) if arc else 'n/a'}  spot {spot_px:.1f}px ({spot_vec[0]:+.0f},{spot_vec[1]:+.0f}) = {np.linalg.norm(spot_m)*100:.0f} cm on the ground"
                  f"  pp {None if cam.principal is None else np.round(np.array(cam.principal) - np.array(SIZE) / 2, 1)}  k1 {cam.k1:+.3f} k2 {cam.k2:+.3f}"
                  f"  focal {cam.focal:.0f}  pos {cam.position.round(2)}  player-area rays vs old {ray_shift(old_cam, cam):.1f} cm")
    # old camera on the same tests
    grey = sources["single 3912"]
    arc = held_out_arc(old_cam, grey)
    guess = old_cam.project(np.array([T.landmarks["penalty_spot"]]))[0]
    found = np.array(marks["held_out_points"]["penalty_spot"], float)
    print(f"\nold v2 goal camera: arc {arc}, spot offset {None if found is None else round(float(np.linalg.norm(found - guess)), 1)} px")
    report["old"] = dict(arc=arc, spot_px=None if found is None else float(np.linalg.norm(found - guess)))
    json.dump(report, open("experiments/first_kick/results/bicycle/goal_lens.json", "w"), indent=1)
    cv2.imwrite("experiments/first_kick/results/bicycle/goal_median.png", median)


if __name__ == "__main__":
    main()
