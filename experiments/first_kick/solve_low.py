"""Solve the low touchline ("low") camera of the bicycle kick as ONE pan-tilt-zoom camera over its shot, then test it.

Usage: uv run -q python experiments/first_kick/solve_low.py [--quick]      (--quick skips leave-one-line-out)
Reads  experiments/first_kick/marks/bicycle/low_ptz.json (seed traces), video/pulisic-bicycle-kick.mp4
Writes experiments/first_kick/results/bicycle/low_ptz.json (cameras, tests), experiments/first_kick/results/bicycle/low_overlay.jpg

The shot runs 3362-3785. At contact (3654) only the six-yard front is in view, and the camera is panning fast, so the
contact frame is reached through background registration (SIFT, every frame, composed) from frames either side
that see the goal and six-yard box. Seed: one frame (3710) solved alone from hand traces; its lines are carried to
every line frame through the registration chain and snapped onto the paint, then the whole shot is solved with one
position and one bounded lens distortion, and lines are re-carried from the solved cameras and snapped once more.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import line_distances, solve_camera  # noqa: E402
from pitchcam.marks import keep_smooth, snap  # noqa: E402
from pitchcam.ptz import image_kd, solve_ptz  # noqa: E402
from pitchcam.shot import carry_lines, compose, map_pixels  # noqa: E402
from solve_front import KD_BOUND, NEAR, RNG, SIZE, T, features, goal_size, held_out_arc, near_report, read_frames, register
from solve_frames import draw

FIRST, LAST = 3520, 3785
LINE_STEP = 8
SEED = 3710
REACH = {"post_left": 12, "post_right": 12, "crossbar": 12}
MIN_PIXELS = 25
HELD_OUT = ("box_right", "box_front", "goal_line_far")
"""Not used for the fit; checked afterwards if visible (goal_line_far is never a template line; see below)."""


def snap_lines(grey, traces, reach_default=10):
    obs = {}
    for n, t in traces.items():
        t = np.asarray(t, float)
        if len(t) > 12:
            t = np.vstack([t[:: max(1, len(t) // 10)], t[-1:]])
        s = snap(grey, t, REACH.get(n, reach_default))
        if len(s) >= MIN_PIXELS:
            k = keep_smooth(s)
            if len(k) >= MIN_PIXELS:
                obs[n] = k
    return obs


def main():
    quick = "--quick" in sys.argv
    marks = json.load(open("experiments/first_kick/marks/bicycle/low_ptz.json"))
    c = marks["contact_frame"]
    chain_frames = list(range(FIRST, LAST + 1))
    images = read_frames(set(chain_frames))
    feats = {i: features(images[i]) for i in chain_frames}
    chain, inl = {}, {}
    for a, b in zip(chain_frames[:-1], chain_frames[1:]):
        chain[(a, b)], inl[a], _ = register(feats[a], feats[b])
    print(f"registered {len(chain)} neighbouring pairs, fewest inliers {min(len(v) for v in inl.values())}")

    grey = {f: images[f].min(axis=2) for f in chain_frames}
    seed_obs = {int(f): snap_lines(grey[int(f)], tr, 20) for f, tr in marks["seed_frames"].items()}
    seed = solve_camera(seed_obs[SEED], T, SIZE, distortion=True)
    print(f"seed {SEED} alone: rms {seed.rms:.2f}px, position {seed.camera.position.round(2)}, focal {seed.camera.focal:.0f}, kd {image_kd(seed.camera):+.4f}")
    singles = {}
    for f, o in seed_obs.items():
        if len(o) >= 4:
            s = solve_camera(o, T, SIZE, distortion=True)
            singles[f] = s
            print(f"  {f} alone: rms {s.rms:.2f}px, position {s.camera.position.round(2)}, focal {s.camera.focal:.0f}")

    frames = sorted({*range(FIRST, LAST + 1, LINE_STEP), c, *seed_obs} - set(marks["shot"].get("repeat", [])[1:]))
    fit_lines = [n for n in T.lines if n not in HELD_OUT]

    def observe(cams_by_frame):
        obs = []
        for f in frames:
            if cams_by_frame is None:
                tr = carry_lines(seed.camera, T, compose(chain, chain_frames, SEED, f), SIZE, names=fit_lines)
            else:
                tr = carry_lines(cams_by_frame[f], T, np.eye(3), SIZE, names=fit_lines)
            o = snap_lines(grey[f], tr)
            if f in seed_obs:  # hand-traced lines win where both exist
                o.update(seed_obs[f])
            obs.append(o)
        return obs

    def matches_for(order):
        out = []
        for k, (a, b) in enumerate(zip(order[:-1], order[1:])):
            p = inl[a][RNG.choice(len(inl[a]), min(400, len(inl[a])), replace=False)].astype(float)
            q = map_pixels(compose(chain, chain_frames, a, b), p)
            ok = np.all((q > 0) & (q < SIZE), axis=1)
            out.append((k, k + 1, p[ok][:150], q[ok][:150]))
        return out

    order = frames + [c - 1, c + 1]
    matches = matches_for(frames)
    for extra in (c - 1, c + 1):
        _, p, q = register(feats[c], feats[extra])
        pick = RNG.choice(len(p), min(150, len(p)), replace=False)
        matches.append((order.index(c), order.index(extra), p[pick].astype(float), q[pick].astype(float)))

    observed = observe(None) + [{}, {}]
    sol = solve_ptz(observed, T, SIZE, matches, distortion=KD_BOUND)
    print(f"first pass: rms {sol.rms:.2f}px, matches {sol.match_rms:.2f}px, position {sol.position.round(2)}, kd {sol.kd:+.4f}")
    observed = observe(dict(zip(order, sol.cameras))) + [{}, {}]
    ci = order.index(c)
    report = {"shot": marks["shot"], "frames": order, "lines_per_frame": {order[i]: sorted(o) for i, o in enumerate(observed) if o}}
    print("lines per frame:", {order[i]: len(o) for i, o in enumerate(observed[:-2])})
    print("lines at contact:", {n: len(p) for n, p in observed[ci].items()})

    sols = {}
    for bound in (KD_BOUND, 0.01, 0.0):
        s = solve_ptz(observed, T, SIZE, matches, distortion=bound, start=sol.cameras)
        sols[bound] = s
        print(f"\n== distortion bound {bound}: rms {s.rms:.2f}px over {sum(map(len, observed))} lines, background matches {s.match_rms:.2f}px, "
              f"position {s.position.round(2)}, kd {s.kd:+.4f}, focal at contact {s.cameras[ci].focal:.0f} (frames {min(x.focal for x in s.cameras):.0f}-{max(x.focal for x in s.cameras):.0f})")
    sol = sols[KD_BOUND]
    ref = sol.cameras[ci]
    for bound, s in sols.items():
        r, g = near_report(ref, s.cameras[ci])
        print(f"   bound {bound}: sight lines near the player move {r:.1f} cm from the primary (ground point {g:.0f} cm)")
    report["solutions"] = {str(b): dict(rms=s.rms, match_rms=s.match_rms, position=s.position.tolist(), kd=s.kd, focal_contact=s.cameras[ci].focal,
                                        ray_cm_vs_primary=near_report(ref, s.cameras[ci])[0]) for b, s in sols.items()}
    per_frame = {order[i]: round(float(np.sqrt(np.mean([v**2 for v in d.values()]))), 2) for i, d in enumerate(sol.per_line) if d}
    print("per-frame line rms:", per_frame)
    print("lines at contact:", {n: round(v, 2) for n, v in sol.per_line[ci].items()})
    report["per_frame_rms"] = per_frame

    # is the camera really fixed? solve frames that can stand alone, each on its own
    alone = {}
    for i, f in enumerate(order[:-2]):
        try:
            s = solve_camera(observed[i], T, SIZE, distortion=True)
        except ValueError:
            continue
        if s.rms < 3:
            alone[f] = dict(position=s.camera.position.tolist(), rms=s.rms, n_lines=len(observed[i]))
    pos = np.array([v["position"] for v in alone.values()])
    if len(pos):
        print(f"\nframes solved alone: {len(pos)}; positions spread (sd) {pos.std(0).round(2)} m; shared position {sol.position.round(2)}")
        for f, v in alone.items():
            print(f"   {f}: {np.round(v['position'], 2)} ({v['n_lines']} lines, {v['rms']:.2f}px)")
    report["solved_alone"] = alone

    # held-out markings: any template line never fitted (box lines) that is in view, and the arc
    held = {}
    for i, f in enumerate(order[:-2]):
        tr = carry_lines(sol.cameras[i], T, np.eye(3), SIZE, names=[n for n in HELD_OUT if n in T.lines])
        o = snap_lines(grey[f], tr)
        for n, p in o.items():
            held.setdefault(n, []).append((f, len(p), float(np.sqrt(np.mean(line_distances(sol.cameras[i], p, T.lines[n]) ** 2)))))
        a = held_out_arc(sol.cameras[i], grey[f])
        if a:
            held.setdefault("arc", []).append((f, a[0], a[1]))
    for n, rows in held.items():
        print(f"held-out {n}: " + ", ".join(f"{f}: {k} px-samples {e:.1f}px" for f, k, e in rows))
    report["held_out"] = held

    # goal size from a solve that never saw posts or crossbar
    ground = [{n: p for n, p in o.items() if n not in ("post_left", "post_right", "crossbar")} for o in observed]
    g = solve_ptz(ground, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
    sizes = goal_size(g.cameras, observed, order)
    print(f"goal measured by a ground-lines-only solve (position {g.position.round(1)}, kd {g.kd:+.4f}): "
          + ", ".join(f"{f}: {w:.2f} x {h:.2f} m" for f, w, h in sizes) + "  (truth, centre to centre: 7.44 x 2.50)")
    report["goal_size_ground_only"] = [dict(frame=f, width=w, height=h) for f, w, h in sizes]
    report["goal_only_ground_contact_ray_cm"] = near_report(ref, g.cameras[ci])[0]
    print(f"   that solve's sight lines near the player differ by {report['goal_only_ground_contact_ray_cm']:.1f} cm")

    # leave one frame's lines out
    print("\n== leave one frame's lines out (camera kept through background matches)")
    lofo, extra_alts = {}, {}
    for i, f in enumerate(order[:-2]):
        if not observed[i]:
            continue
        drop = [o if k != i else {} for k, o in enumerate(observed)]
        s = solve_ptz(drop, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
        pred = np.sqrt(np.mean(np.concatenate([line_distances(s.cameras[i], p, T.lines[n]) ** 2 for n, p in observed[i].items()])))
        r, gr = near_report(ref, s.cameras[ci])
        lofo[f] = dict(position_move_m=float(np.linalg.norm(s.position - sol.position)), held_out_line_rms_px=float(pred), contact_ray_cm=r, contact_ground_cm=gr)
        extra_alts[f"drop frame {f}"] = s.cameras[ci]
        print(f"  without {f}: position moves {lofo[f]['position_move_m']:.2f} m, its own lines predicted at {pred:.1f}px rms, contact sight lines move {r:.1f} cm")
    report["leave_one_frame_out"] = lofo

    # strongest test of a fixed position: lines only from before contact, or only from after (contact keeps its own)
    print("\n== halves of the shot")
    halves = {}
    for name, keep in (("before", lambda f: f <= c), ("after", lambda f: f >= c)):
        drop = [o if (i >= len(order) - 2 or keep(order[i])) else {} for i, o in enumerate(observed)]
        s = solve_ptz(drop, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
        other = [i for i in range(len(order) - 2) if not keep(order[i]) and observed[i]]
        pred = np.sqrt(np.mean(np.concatenate([line_distances(s.cameras[i], p, T.lines[n]) ** 2 for i in other for n, p in observed[i].items()])))
        r, gr = near_report(ref, s.cameras[ci])
        extra_alts[f"lines {name} contact only"] = s.cameras[ci]
        halves[name] = dict(position=s.position.tolist(), rms=s.rms, other_half_line_rms_px=float(pred), contact_ray_cm=r, contact_ground_cm=gr)
        print(f"  lines {name} contact only: position {s.position.round(2)}, rms {s.rms:.2f}px, other half predicted at {pred:.1f}px, contact sight lines move {r:.1f} cm")
    report["halves"] = halves

    alts = {f"kd<={b}": s.cameras[ci] for b, s in sols.items() if b != KD_BOUND}
    alts.update(extra_alts)
    if not quick:
        print("\n== leave one line out")
        rows = []
        for i, obs in enumerate(observed):
            for n in obs:
                drop = [dict(o) for o in observed]
                del drop[i][n]
                s = solve_ptz(drop, T, SIZE, matches, distortion=KD_BOUND, start=sol.cameras)
                h = float(np.sqrt(np.mean(line_distances(s.cameras[i], obs[n], T.lines[n]) ** 2)))
                r, gr = near_report(ref, s.cameras[ci])
                rows.append(dict(frame=order[i], line=n, position_move_m=float(np.linalg.norm(s.position - sol.position)), held_out_px=h, contact_ray_cm=r, contact_ground_cm=gr))
                alts[f"drop {order[i]} {n}"] = s.cameras[ci]
        worst = max(rows, key=lambda r: r["contact_ray_cm"])
        held_px = np.array([r["held_out_px"] for r in rows])
        print(f"  {len(rows)} solves: position moves up to {max(r['position_move_m'] for r in rows):.2f} m; contact sight lines move up to "
              f"{worst['contact_ray_cm']:.1f} cm (dropping {worst['frame']} {worst['line']}), median {np.median([r['contact_ray_cm'] for r in rows]):.1f} cm")
        print(f"  each dropped line predicted at: median {np.median(held_px):.1f}px, 90% {np.quantile(held_px, .9):.1f}px, worst {held_px.max():.1f}px")
        report["leave_one_line_out"] = rows

    report["contact_neighbours"] = {str(order[i]): dict(focal=sol.cameras[i].focal, rotation=sol.cameras[i].rotation.tolist(), position=sol.cameras[i].position.tolist(), k1=sol.cameras[i].k1)
                                    for i in (len(order) - 2, len(order) - 1)}
    report["cameras"] = {str(f): dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), k1=cam.k1, kd=image_kd(cam))
                         for f, cam in zip(order, sol.cameras)}
    report["contact_alternatives"] = {k: dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), k1=cam.k1) for k, cam in alts.items()}
    json.dump(report, open("experiments/first_kick/results/bicycle/low_ptz.json", "w"), indent=1)

    out = draw(images[c], ref, observed[ci])
    for n, p in observed[ci].items():
        for q in p[::2]:
            cv2.circle(out, tuple(int(v) for v in q.round()), 2, (0, 255, 0), -1)
    cv2.putText(out, f"low {c}: shot solve, {len(order) - 2} frames, kd {sol.kd:+.3f}; magenta fitted lines, orange unfitted, green snapped paint",
                (20, 1060), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite("experiments/first_kick/results/bicycle/low_overlay.jpg", out, [1, 92])
    print("\nwrote experiments/first_kick/results/bicycle/low_ptz.json, low_overlay.jpg")


if __name__ == "__main__":
    main()
