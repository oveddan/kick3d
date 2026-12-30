"""Solve the reverse-angle ("front") camera of the bicycle kick as ONE pan-tilt-zoom camera over its shot, then test it.

Usage: uv run -q python experiments/first_kick/solve_front.py [--quick]      (--quick skips leave-one-line-out)
Reads  experiments/first_kick/marks/bicycle/front_ptz.json, video/pulisic-bicycle-kick.mp4
Writes experiments/first_kick/results/bicycle/front_ptz.json (cameras, tests), experiments/first_kick/results/bicycle/cameras_v2.json (live/side/goal unchanged,
       front replaced by the shot solution at frame 2664, plus front_m1/front_p1 for 2663/2665), experiments/first_kick/results/bicycle/front_overlay_v2.jpg

The shot (1890-2802) is one camera on a fixed head. Twelve well-spread frames carry snapped pitch lines; consecutive
ones are tied by background registration (SIFT every 4 frames, RANSAC homographies, composed), and 2663/2665 are tied
to 2664 directly. One position and one bounded lens distortion are shared; rotation and focal are per frame.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import line_distances  # noqa: E402
from pitchcam.marks import keep_smooth, snap  # noqa: E402
from pitchcam.ptz import image_kd, ray_offset, solve_ptz  # noqa: E402
from pitchcam.template import soccer_penalty_area  # noqa: E402
from solve_frames import draw

T = soccer_penalty_area()
SIZE = (1920, 1080)
VIDEO = "video/pulisic-bicycle-kick.mp4"
STEP = 4
KD_BOUND = 0.03
"""|kd| <= 3% stretch at 1000 px. The free fit lands inside it (about 2.2%, pincushion), and the crossbar bends the way
that predicts, which a crowned pitch would not do. kd 0 and 0.01 are kept as alternatives."""
NEAR = [np.array([7.2, -7.1, z]) for z in (0.0, 1.0, 2.0)]
"""Points where the player is."""
REACH = {"post_left": 14, "post_right": 14, "crossbar": 14}
RNG = np.random.default_rng(0)


def read_frames(wanted):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(wanted))
    out = {}
    for i in range(min(wanted), max(wanted) + 1):
        ok, f = cap.read()
        if i in wanted:
            out[i] = f
    return out


SIFT = cv2.SIFT_create(5000)
FLANN = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))


def features(image):
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full(g.shape, 255, np.uint8)
    mask[:110, :450] = 0  # broadcaster logo
    return SIFT.detectAndCompute(g, mask)


def register(fa, fb):
    """Background homography a -> b (moving players fall out in RANSAC) and its inlier pixels."""
    (ka, da), (kb, db) = fa, fb
    m = [x for x, y in FLANN.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    p = np.float32([ka[x.queryIdx].pt for x in m])
    q = np.float32([kb[x.trainIdx].pt for x in m])
    h, inl = cv2.findHomography(p, q, cv2.RANSAC, 1.5)
    inl = inl.ravel().astype(bool)
    return cv2.findHomography(p[inl], q[inl], 0)[0], p[inl], q[inl]


def build(marks):
    frames = sorted(int(f) for f in marks["frames"])
    c = marks["contact_frame"]
    chain = sorted({*range(frames[0], frames[-1] + 1, STEP), *frames})
    images = read_frames(set(chain) | {c - 1, c + 1})
    feats = {i: features(images[i]) for i in images}
    hs, first = {}, {}
    for a, b in zip(chain[:-1], chain[1:]):
        hs[(a, b)], first[a], _ = register(feats[a], feats[b])
    matches, weakest = [], []
    for k, (a, b) in enumerate(zip(frames[:-1], frames[1:])):
        p = first[a][RNG.choice(len(first[a]), min(400, len(first[a])), replace=False)].astype(float)
        q, ok = p.copy(), np.ones(len(p), bool)
        for s, t in zip(chain[chain.index(a):chain.index(b)], chain[chain.index(a) + 1:chain.index(b) + 1]):
            q = cv2.perspectiveTransform(q[None], hs[(s, t)])[0]
            ok &= np.all((q > 0) & (q < SIZE), axis=1)
        matches.append((k, k + 1, p[ok][:150], q[ok][:150]))
        weakest.append(int(ok.sum()))
    order = frames + [c - 1, c + 1]
    for extra in (c - 1, c + 1):
        _, p, q = register(feats[c], feats[extra])
        pick = RNG.choice(len(p), min(150, len(p)), replace=False)
        matches.append((order.index(c), order.index(extra), p[pick].astype(float), q[pick].astype(float)))
    observed = []
    for f in frames:
        grey = images[f].min(axis=2)
        obs = {}
        for n, trace in marks["frames"][str(f)]["lines"].items():
            s = snap(grey, np.array(trace, float), REACH.get(n, 10))
            if len(s) >= 8:
                obs[n] = keep_smooth(s)
        observed.append(obs)
    observed += [{}, {}]
    print(f"{len(frames)} line frames, {len(chain)} registered frames; composed matches per pair {weakest}")
    return order, observed, matches, images


def near_report(ref, cam):
    """Sight-line offset (cm) near the player, and the old metric: where the ground pixel lands (cm)."""
    rays = [ray_offset(ref, cam, p) * 100 for p in NEAR]
    ground = np.linalg.norm(cam.on_ground(ref.project(NEAR[0]))[0] - NEAR[0]) * 100
    return max(rays), ground


def held_out_arc(cam, grey):
    a = T.curves["arc"]
    t = np.linspace(0, len(a) - 1, 20 * len(a))
    dense = np.column_stack([np.interp(t, np.arange(len(a)), a[:, k]) for k in range(3)])
    arc = cam.project(dense)
    arc = arc[np.all((arc >= 10) & (arc < np.array(SIZE) - 10), axis=1)]
    if len(arc) < 10:
        return None
    real = snap(grey, arc[::20], reach=12)
    if len(real) < 10:
        return None
    off = np.array([np.linalg.norm(arc - p, axis=1).min() for p in real])
    return len(real), float(np.median(off))


def goal_size(cams, observed, order):
    """Posts and crossbar measured with a camera that never saw them: rays cut the goal-line plane."""
    plane_x = T.lines["post_left"][0][0]
    out = []
    for i, (cam, obs) in enumerate(zip(cams, observed)):
        if not {"post_left", "post_right", "crossbar"} <= set(obs):
            continue
        meet = lambda px: cam.position + cam.rays(px) * ((plane_x - cam.position[0]) / cam.rays(px)[:, :1])
        y = {n: float(np.median(meet(obs[n])[:, 1])) for n in ("post_left", "post_right")}
        bar = meet(obs["crossbar"])
        inside = (bar[:, 1] < y["post_left"]) & (bar[:, 1] > y["post_right"])
        out.append((order[i], y["post_left"] - y["post_right"], float(np.median(bar[inside, 2]))))
    return out


def main():
    quick = "--quick" in sys.argv
    marks = json.load(open("experiments/first_kick/marks/bicycle/front_ptz.json"))
    order, observed, matches, images = build(marks)
    c = order.index(marks["contact_frame"])
    report = {"shot": marks["shot"], "frames": order}

    sols = {}
    for bound in (KD_BOUND, 0.01, 0.0):
        s = solve_ptz(observed, T, SIZE, matches, distortion=bound)
        sols[bound] = s
        print(f"\n== distortion bound {bound}: rms {s.rms:.2f}px over {sum(map(len, observed))} lines, background matches {s.match_rms:.2f}px, "
              f"position {s.position.round(2)}, kd {s.kd:+.4f}, focal at contact {s.cameras[c].focal:.0f} (frames {min(x.focal for x in s.cameras):.0f}-{max(x.focal for x in s.cameras):.0f})")
    sol = sols[KD_BOUND]
    ref = sol.cameras[c]
    for bound, s in sols.items():
        r, g = near_report(ref, s.cameras[c])
        print(f"   bound {bound}: sight lines near the player move {r:.1f} cm from the primary (ground point {g:.0f} cm)")
    report["solutions"] = {str(b): dict(rms=s.rms, match_rms=s.match_rms, position=s.position.tolist(), kd=s.kd, focal_contact=s.cameras[c].focal,
                                        ray_cm_vs_primary=near_report(ref, s.cameras[c])[0]) for b, s in sols.items()}
    print("per-frame line rms:", {order[i]: round(float(np.sqrt(np.mean([v**2 for v in d.values()]))), 2) for i, d in enumerate(sol.per_line) if d})
    print("lines at contact:", {n: round(v, 2) for n, v in sol.per_line[c].items()})

    # held-out arc
    arcs = {}
    for i, f in enumerate(order[: len(order) - 2]):
        a = held_out_arc(sol.cameras[i], images[f].min(axis=2))
        if a:
            arcs[f] = a
    print("\nheld-out arc (never fitted): " + ", ".join(f"{f}: {n} samples median {m:.1f}px" for f, (n, m) in arcs.items()))
    report["held_out_arc"] = {f: dict(samples=n, median_px=m) for f, (n, m) in arcs.items()}

    # goal frame from a solve that never saw posts or crossbar
    ground = [{n: p for n, p in o.items() if n not in ("post_left", "post_right", "crossbar")} for o in observed]
    g = solve_ptz(ground, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
    sizes = goal_size(g.cameras, observed, order)
    print(f"goal measured by a ground-lines-only solve (position {g.position.round(1)}, kd {g.kd:+.4f}): "
          + ", ".join(f"{f}: {w:.2f} x {h:.2f} m" for f, w, h in sizes) + "  (truth, centre to centre: 7.44 x 2.50)")
    report["goal_size_ground_only"] = [dict(frame=f, width=w, height=h) for f, w, h in sizes]
    print(f"   that solve's sight lines near the player differ by {near_report(ref, g.cameras[c])[0]:.1f} cm")

    # leave one frame's lines out (its camera then comes only from registration)
    print("\n== leave one frame's lines out (camera kept through background matches)")
    lofo = {}
    for i, f in enumerate(order[: len(order) - 2]):
        drop = [o if k != i else {} for k, o in enumerate(observed)]
        s = solve_ptz(drop, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
        pred = np.sqrt(np.mean(np.concatenate([line_distances(s.cameras[i], p, T.lines[n]) ** 2 for n, p in observed[i].items()])))
        r, gr = near_report(ref, s.cameras[c])
        lofo[f] = dict(position_move_m=float(np.linalg.norm(s.position - sol.position)), held_out_line_rms_px=float(pred), contact_ray_cm=r, contact_ground_cm=gr)
        print(f"  without {f}: position moves {lofo[f]['position_move_m']:.1f} m, its own lines predicted at {pred:.1f}px rms, "
              f"contact sight lines move {r:.1f} cm (ground point {gr:.0f} cm)")
    report["leave_one_frame_out"] = lofo

    alts = {f"kd<={b}": s.cameras[c] for b, s in sols.items() if b != KD_BOUND}
    if not quick:
        print("\n== leave one line out")
        rows = []
        for i, obs in enumerate(observed):
            for n in obs:
                drop = [dict(o) for o in observed]
                del drop[i][n]
                s = solve_ptz(drop, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
                held = float(np.sqrt(np.mean(line_distances(s.cameras[i], obs[n], T.lines[n]) ** 2)))
                r, gr = near_report(ref, s.cameras[c])
                rows.append(dict(frame=order[i], line=n, position_move_m=float(np.linalg.norm(s.position - sol.position)), held_out_px=held, contact_ray_cm=r, contact_ground_cm=gr))
                alts[f"drop {order[i]} {n}"] = s.cameras[c]
        worst = max(rows, key=lambda r: r["contact_ray_cm"])
        print(f"  {len(rows)} solves: position moves up to {max(r['position_move_m'] for r in rows):.1f} m (median {np.median([r['position_move_m'] for r in rows]):.1f}); "
              f"contact sight lines move up to {worst['contact_ray_cm']:.1f} cm (dropping {worst['frame']} {worst['line']}), median {np.median([r['contact_ray_cm'] for r in rows]):.1f} cm; "
              f"ground point up to {max(r['contact_ground_cm'] for r in rows):.0f} cm")
        held = np.array([r["held_out_px"] for r in rows])
        print(f"  each dropped line predicted at: median {np.median(held):.1f}px, 90% {np.quantile(held, .9):.1f}px, worst {held.max():.1f}px ("
              + ", ".join(f"{r['frame']} {r['line']} {r['held_out_px']:.1f}" for r in sorted(rows, key=lambda r: -r["held_out_px"])[:4]) + ")")
        report["leave_one_line_out"] = rows

    report["cameras"] = {str(f): dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), k1=cam.k1, kd=image_kd(cam))
                         for f, cam in zip(order, sol.cameras)}
    report["contact_alternatives"] = {k: dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), k1=cam.k1) for k, cam in alts.items()}
    json.dump(report, open("experiments/first_kick/results/bicycle/front_ptz.json", "w"), indent=1)

    old = json.load(open("experiments/first_kick/results/bicycle/cameras.json"))
    new = {k: v for k, v in old.items() if k != "front"}
    for name, f in (("front", 0), ("front_m1", -1), ("front_p1", 1)):
        cam = sol.cameras[order.index(marks["contact_frame"] + f)]
        new[name] = dict(frame=marks["contact_frame"] + f, focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(),
                         size=list(SIZE), k1=cam.k1, rms=sol.rms, model="ptz shot solve (experiments/first_kick/solve_front.py)")
    json.dump(new, open("experiments/first_kick/results/bicycle/cameras_v2.json", "w"), indent=1)
    out = draw(images[marks["contact_frame"]], ref, observed[c])
    for n, p in observed[c].items():
        for q in p[::2]:
            cv2.circle(out, tuple(int(v) for v in q.round()), 2, (0, 255, 0), -1)
    cv2.putText(out, f"front {marks['contact_frame']}: shot solve, {len(order) - 2} frames, kd {sol.kd:+.3f}; magenta fitted lines, orange unfitted, green snapped paint",
                (20, 1060), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite("experiments/first_kick/results/bicycle/front_overlay_v2.jpg", out, [1, 92])
    print("\nwrote experiments/first_kick/results/bicycle/front_ptz.json, cameras_v2.json, front_overlay_v2.jpg")


if __name__ == "__main__":
    main()
