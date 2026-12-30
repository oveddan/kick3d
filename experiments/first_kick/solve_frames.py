"""Solve a clip's cameras from the hand marks, then check them on markings they never saw.

Usage: python experiments/first_kick/solve_frames.py [bicycle|napoli]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import line_distances, solve_camera, triangulate  # noqa: E402
from pitchcam.marks import snap, snap_line  # noqa: E402
from pitchcam.template import soccer_penalty_area  # noqa: E402

TEMPLATE = soccer_penalty_area()
CLIPS = {"napoli": ("live", "a", "b"), "bicycle": ("live", "front", "side", "goal")}
CLIP = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in CLIPS else "bicycle"
FRAMES = CLIPS[CLIP]


def load(name):
    marks = json.load(open(f"experiments/first_kick/marks/{CLIP}/{name}.json"))
    image = cv2.imread(f"experiments/first_kick/frames/{CLIP}/{name}.png")
    grey = image.min(axis=2)  # white paint is bright in every channel, grass is not
    return marks, image, grey


def draw(image, camera, fitted):
    out = image.copy()
    for name, (a, b) in TEMPLATE.lines.items():
        points = np.array(a, float) + np.linspace(0, 1, 200)[:, None] * (np.array(b, float) - a)
        draw_path(out, camera.project(points), (255, 0, 255) if name in fitted else (0, 200, 255))
    draw_path(out, camera.project(TEMPLATE.curves["arc"]), (0, 200, 255))
    x, y = camera.project(np.array(TEMPLATE.landmarks["penalty_spot"]))[0]
    cv2.circle(out, (round(x), round(y)), 9, (0, 200, 255), 2, cv2.LINE_AA)
    return out


def draw_path(image, px, colour):
    for p, q in zip(px[:-1], px[1:]):
        if np.isfinite([*p, *q]).all() and np.abs([*p, *q]).max() < 5000:
            cv2.line(image, tuple(int(v) for v in p.round()), tuple(int(v) for v in q.round()), colour, 2, cv2.LINE_AA)


def main():
    cameras, spots, report = {}, [], {}
    for name in FRAMES:
        marks, image, grey = load(name)
        size = (image.shape[1], image.shape[0])
        seen = {n: snap_line(grey, ends, marks.get("reach", 8)) for n, ends in marks["lines"].items()}
        print(f"\n== {name}: pixels per line", {n: len(p) for n, p in seen.items()})
        for distortion in (False, True):
            s = solve_camera(seen, TEMPLATE, size, distortion)
            c = s.camera
            print(f"distortion={distortion!s:5} rms {s.rms:.2f}px focal {c.focal:.0f} k1 {c.k1:+.3f} "
                  f"position {c.position.round(2)}", {n: round(v, 2) for n, v in s.per_line.items()})
            # held-out markings
            arc = c.project(TEMPLATE.curves["arc"])
            arc = arc[np.all((arc >= 0) & (arc < size), axis=1)]
            real = snap(grey, arc, reach=20)
            if len(real):
                miss = np.abs(np.linalg.norm(c.on_ground(real)[:, :2] - [11, 0], axis=1) - 9.09)
                off = np.array([np.linalg.norm(arc - p, axis=1).min() for p in real])
                print(f"   held-out arc: {len(real)} samples, median {np.median(off):.1f}px / {np.median(miss)*100:.0f}cm, 90% under {np.quantile(miss,.9)*100:.0f}cm")
            for n, ends in marks["held_out_lines"].items():
                p = snap_line(grey, ends)
                y = c.on_ground(p)[:, 1]
                print(f"   held-out {n}: {np.sqrt(np.mean(line_distances(c, p, TEMPLATE.lines[n])**2)):.1f}px; real line is at y={np.median(y):.2f} m (68 m pitch: 33.94)")
            spot = marks["held_out_points"].get("penalty_spot")
            if spot:
                print(f"   held-out spot: measured at {c.on_ground(np.array(spot, float))[0][:2].round(2)}, truth [11, 0]")
            if distortion:
                cameras[name], keep = c, s
        # how much does the answer move if any one line is left out?
        moved = []
        for n in seen:
            try:
                moved.append(solve_camera({k: v for k, v in seen.items() if k != n}, TEMPLATE, size, distortion=True).camera)
            except ValueError as e:
                print("   without", n, "->", e)
        here = np.array([[8.0, -5.0, 0.0], [8.0, -5.0, 1.0]])
        at = cameras[name].project(here)
        shift = [np.linalg.norm(m.on_ground(at[:1])[0] - here[0]) for m in moved]
        print(f"   leave one line out: camera moves up to {max(np.linalg.norm(m.position - cameras[name].position) for m in moved):.2f} m, "
              f"a point near the kick moves up to {max(shift)*100:.0f} cm")
        c = cameras[name]
        if "penalty_spot" in marks["held_out_points"]:
            spots.append((c, marks["held_out_points"]["penalty_spot"]))
        report[name] = dict(frame=marks["frame"], focal=c.focal, rotation=c.rotation.tolist(), position=c.position.tolist(), size=size, k1=c.k1, rms=keep.rms)
        cv2.imwrite(f"experiments/first_kick/results/{CLIP}/{name}_overlay.jpg", draw(image, c, seen), [1, 93])
    point, errors = triangulate([c for c, _ in spots], np.array([p for _, p in spots], float))
    print(f"\npenalty spot triangulated from {len(spots)} views:", point.round(3), "truth [11 0 0]; errors px", errors.round(1))
    json.dump(report, open(f"experiments/first_kick/results/{CLIP}/cameras.json", "w"), indent=1)


if __name__ == "__main__":
    main()
