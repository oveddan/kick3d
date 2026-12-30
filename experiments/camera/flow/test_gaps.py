"""TEST 1. Pretend solved frames have no lines, carry the camera across, compare with the per-frame solved cameras.
    uv run -q --with matplotlib python experiments/camera/flow/test_gaps.py          -> gaps.json (merged into results.json by report.py)
"""
import json
import sys
import time

import numpy as np

from flow_camera import *  # noqa: F401,F403

PUL, RON = ROOT / "video/pulisic-bicycle-kick.mp4", ROOT / "video/Nt8198a0acA/source.f616.mp4"
UEFA = (1640, 20, 1900, 140)
SHOTS = {"pulisic_live": dict(cams="ball", view="live", video=PUL, graphics=[(50, 40, 730, 150), (1500, 60, 1920, 140)], player=(7.2, -7.24)),
         "ronaldo_live": dict(cams="ronaldo", view="live", video=RON, graphics=[UEFA], player=(11.27, -2.17)),
         "ronaldo_high_wide": dict(cams="ronaldo", view="high_wide", video=RON, graphics=[UEFA], player=(11.27, -2.17)),
         "ronaldo_pitch_level": dict(cams="ronaldo", view="pitch_level", video=RON, graphics=[UEFA], player=(11.27, -2.17))}
GAPS = (10, 25, 50, 80, 100)
HEIGHTS = (0.0, 1.0, 1.8)


def solved(shot):
    s = SHOTS[shot]; r = json.loads((ROOT / s["cams"] / "cameras.json").read_text())["views"][s["view"]]; r = r.get("frames", r)
    cams, verdict = {}, {}
    for x in r.values():
        if x["camera"]:
            c = x["camera"]; cams[x["frame"]] = Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), SIZE, c["k1"]); verdict[x["frame"]] = x["verdict"]
    return cams, verdict


def points(player):
    g = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    return np.array([(player[0] + dx, player[1] + dy, z) for z in HEIGHTS for dx, dy in g])


def px_err(a, b, P):
    """Mean distance in px per height."""
    return np.linalg.norm(a.project(P) - b.project(P), axis=1).reshape(len(HEIGHTS), -1).mean(1)


def pan_tilt(c):
    z = c.rotation[2]; return np.degrees([np.arctan2(z[1], z[0]), np.arcsin(z[2])])


def interpolate(ca, a, cb, b):
    x = delta(ca, cb)
    return {k: add(ca, x * (k - a) / (b - a), ca.position + (cb.position - ca.position) * (k - a) / (b - a)) for k in range(a + 1, b)}


def averaged_anchor(links, cams, a, away, n=8):
    """Anchor camera averaged over n solved frames: each neighbour (on the side away from the gap) is carried to a."""
    xs, base = [np.zeros(4)], cams[a]; far = a + away * (n - 1)
    for k in range(a + away, far + away, away):
        if k not in cams: break
        c = carry(links, cams[k], k, a)
        if a in c: xs.append(delta(base, c[a][0]))
    return add(base, np.median(xs, axis=0))


def summary(E):
    if not len(E): return dict(median=None, p90=None, max=None)      # every frame lost
    E = np.array(E); return dict(median=round(float(np.median(E)), 2), p90=round(float(np.percentile(E, 90)), 2), max=round(float(E.max()), 2))


def med(D, i, nd):
    return round(float(np.median([d[i] for d in D])), nd) if D else None


def run(shot, mode):
    s = SHOTS[shot]; cams, _ = solved(shot); fr = sorted(cams); kd = float(np.median([kd_of(c) for c in cams.values()]))
    P = points(s["player"]); L = Links(shot, s["video"], mode, kd, s["graphics"]); res = {}
    for f in fr[:-1]: L.get(f, f + 1)
    n = [len(L.get(f, f + 1)[0]) for f in fr[:-1]]
    rms = [relative(*L.get(f, f + 1), cams[f].focal, kd)[2] for f in fr[:-1]]
    res["links"] = dict(points_median=int(np.median(n)), points_min=int(min(n)), rms_px_median=round(float(np.median(rms)), 3), rms_px_max=round(float(max(rms)), 3))
    methods = {"chain": dict(skips=(1,)), "long": dict(skips=(1, 5, 25))}
    for gap in GAPS:
        room = len(fr) - gap - 2
        if room < 0: continue
        starts = sorted(set(np.linspace(0, room, min(12, room + 1)).astype(int)))
        E = {}; D = {}; curves = {}
        for i in starts:
            a, b = fr[i], fr[i] + gap + 1; ks = range(a + 1, b)
            tracks = {"interpolated": interpolate(cams[a], a, cams[b], b)}
            for m, kw in methods.items():
                f, g, d = carry_gap(L, cams[a], a, cams[b], b, **kw)
                tracks |= {m + "_forward": f, m + "_backward": g, m + "_blend": d}
                if m == "long":
                    tracks["long_blend_cov"] = carry_gap(L, cams[a], a, cams[b], b, how="covariance", **kw)[2]
                    aa, bb = averaged_anchor(L, cams, a, -1), averaged_anchor(L, cams, b, 1)
                    tracks["long_blend_avg_anchor"] = carry_gap(L, aa, a, bb, b, **kw)[2]
            for m, t in tracks.items():
                curves.setdefault(m, {}); lost = [k for k in ks if k not in t]
                E.setdefault(m, []); D.setdefault(m, []); D.setdefault(m + "_lost", 0); D[m + "_lost"] += len(lost)
                for k in ks:
                    if k in t:
                        e = px_err(t[k], cams[k], P); E[m].append(e); pt = pan_tilt(t[k]) - pan_tilt(cams[k]); D[m].append([*np.abs(pt), abs(t[k].focal / cams[k].focal - 1) * 100])
                        n_from = (k - a) if "backward" not in m else (b - k)
                        curves[m].setdefault(n_from, []).append(float(e[1]))
        res[str(gap)] = {m: dict(px_1m=summary([e[1] for e in v]), px_0m=summary([e[0] for e in v]), px_1p8m=summary([e[2] for e in v]),
                                 pan_deg=med(D[m], 0, 4), tilt_deg=med(D[m], 1, 4),
                                 focal_pct=med(D[m], 2, 3), lost_frames=D[m + "_lost"], n=len(v),
                                 by_distance={str(k): round(float(np.median(x)), 2) for k, x in sorted(curves[m].items())}) for m, v in E.items()}
        res[str(gap)]["placements"] = len(starts)
    # jitter: how far a fixed world point's picture position is from the average of its two neighbours, solved against carried
    # (true camera acceleration is in both; the extra in one of them is noise)
    mid = len(fr) // 2; f = {fr[0]: cams[fr[0]]} | {k: v[0] for k, v in carry(L, cams[fr[0]], fr[0], fr[-1]).items()}
    def jit(c):
        q = np.array([c[k].project(P[9:18])[4] for k in fr if k in c]); return round(float(np.median(np.linalg.norm(q[1:-1] - (q[:-2] + q[2:]) / 2, axis=1))), 3)
    def rough(c):   # frame-to-frame difference between a camera path and the flow link itself
        return None
    res["jitter_px"] = dict(solved=jit(cams), carried_chain=jit(f))
    # noise of one solved frame: solved minus carried from the previous 1 frame
    one = [px_err(carry(L, cams[k], k, k + 1)[k + 1][0], cams[k + 1], P)[1] for k in fr[:-1] if k + 1 in cams]
    res["solved_vs_flow_one_step_px"] = dict(median=round(float(np.median(one)), 3), p90=round(float(np.percentile(one, 90)), 3))
    L.save(); return res


if __name__ == "__main__":
    out = {}
    for shot in ("pulisic_live", "ronaldo_live", "ronaldo_high_wide"):
        for mode in ("grass", "grass_blank", "all"):
            t = time.time(); r = out.setdefault(shot, {})[mode] = run(shot, mode)
            print(f"\n## {shot} {mode} {time.time() - t:.0f}s links {r['links']} jitter {r['jitter_px']} one-step {r['solved_vs_flow_one_step_px']}")
            for g in GAPS:
                if str(g) in r:
                    print(g, r[str(g)]["placements"], {m: (v["px_1m"]["median"], v["px_1m"]["p90"], v["px_1m"]["max"], v["lost_frames"]) for m, v in r[str(g)].items() if m != "placements"}, flush=True)
            (CACHE / "gaps.json").write_text(json.dumps(out, indent=1))
