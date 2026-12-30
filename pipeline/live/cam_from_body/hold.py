"""Test 1: a camera we trust is held out and solved again from the body the other views give. -> hold.json
    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_from_body/hold.py            (needs work/looks from collect.py; the bodies are kept in work/bodies/)"""
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np

import fit as F
from collect import LOOKS, ROOT, RUN, stored, videos

import shots  # noqa: E402,F401  (puts pipeline/ronaldo/ on the path)
import body3d
import sequence

BODIES = LOOKS.parent / "bodies"
nan = lambda p: [np.nan] * 3 if p is None else p        # noqa: E731


def looked(clip, n, tag=""):
    p = LOOKS / ("%s_%d%s.pkl" % (clip, n, tag))
    r = pickle.loads(p.read_bytes()) if p.exists() else dict(failed="not looked at")
    return None if r.get("failed") else r


def balls():
    """clip -> (contact position, launch or None), as measured before with all cameras (ball_finder_check.py, SAM 3, try 1; Ronaldo's launch from its first run)"""
    out = {}
    for line in (ROOT / "live/out/ball-finder/results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "sam3" and r["n"] == 1 and r["event"].get("contact"):
            out[r["clip"]] = r["event"]
    E = [json.loads(x) for x in (ROOT / "live/out/all-clips/ronaldo/events.jsonl").read_text().splitlines()]
    if not out["ronaldo"].get("launch"):
        out["ronaldo"]["launch"] = [e for e in E if e["step"] == "ball"][-1]["launch"]
    return out


def ball_path(event):
    L = event.get("launch")
    if not L:
        return np.array([event["contact"]["position"]])
    t = np.arange(0, 13)[:, None] / 60
    return np.array(L["start"]) + np.array(L["velocity"]) * t + np.array([0, 0, -4.905]) * t ** 2


def bodies(clip, held, S, video, pool):
    """The body at contact and in motion without `held` and its twins (cameras within 3 m)."""
    path = BODIES / ("%s_without_%s.pkl" % (clip, held))
    if path.exists():
        return pickle.loads(path.read_bytes())
    place = lambda n: np.array(S["cams"][n]["camera"]["position"])      # noqa: E731
    rest = [n for n in sorted(S["cams"]) if held is None or np.linalg.norm(place(n) - place(held)) > 3]
    given = [dict(shot=n, frame=S["contact"][n], camera=S["cams"][n]["camera"], score=S["cams"][n]["score"], range=S["cuts"]["shots"][n][:2], people=looked(clip, n)["people"]) for n in rest]
    b = body3d.solve(given)
    s = sequence.build(video, given, b, pool, fps=video.fps) if b["joints"] else dict(verdict="refused", joints=None, why=["no body"])
    r = dict(rest=rest, body=b, seq=json.loads(json.dumps(s, default=lambda o: o.item())))
    path.write_bytes(pickle.dumps(r))
    return r


def arrays(b, s):
    """-> 19 x 3 at contact, Body of the motion or None"""
    X = np.array([nan(p) for p in b["joints"]] + [nan(b["left_toe"]), nan(b["right_toe"])], float) if b.get("joints") else None
    m = None
    if s and s.get("joints") and len(s["times"]) >= 6:
        m = F.Body(s["times"], [[nan(p) for p in q] + [nan(a), nan(c)] for q, a, c in zip(s["joints"], s["left_toe"], s["right_toe"])])
    return X, m


def of_person(p):
    return np.r_[p["xy"], p.get("toes", np.full((2, 2), np.nan))], np.r_[p["conf"], p.get("toe_conf", np.zeros(2))]


def carried(r, own=False):
    """The motion of one view -> clock, xy (in the contact picture unless own), w, offsets"""
    class T(sequence.Track):
        def aim(self):
            pass
    ks = sorted(k for k in r["motion"] if k in r["clock"] and (own or k in r["H"]))
    seen, keep = set(), []
    for k in sorted(ks, key=abs):
        if r["clock"][k] not in seen:
            seen.add(r["clock"][k])
            keep.append(k)
    ks = sorted(keep)
    if len(ks) < 2:
        return None
    t = T.__new__(T)
    t.k, t.c = ks, np.array([r["clock"][k] for k in ks], float)
    t.xy, t.conf = np.array([r["motion"][k][0] for k in ks], float), np.array([r["motion"][k][1] for k in ks], float)
    t.swapped = {g: np.zeros(len(ks), bool) for g in sequence.GROUPS}
    t.steady()
    toe, tc = np.array([r["toe"][k][0] for k in ks], float), np.array([r["toe"][k][1] for k in ks], float)
    x = t.swapped["legs"]
    toe[x], tc[x] = toe[x][:, ::-1], tc[x][:, ::-1]
    xy, w = np.concatenate([t.xy, toe], 1), np.concatenate([t.conf, tc], 1)
    if not own:
        for i, k in enumerate(ks):
            q = np.c_[np.nan_to_num(xy[i]), np.ones(19)] @ np.linalg.inv(r["H"][k]).T
            xy[i] = np.where(np.isnan(xy[i]), np.nan, q[:, :2] / q[:, 2:])
    return t.c, xy, w, ks


def solve_view(clip, n, X, motion, with_c=True):
    """The three forms for one view -> {"A", "B", "C", "used"}"""
    r, long = looked(clip, n), looked(clip, n, "_long")
    out = {}
    if X is not None:
        got = [F.one(X, *of_person(p)) for p in r["people"]]
        got = [dict(g, person=i) for i, g in enumerate(got) if g]
        out["A"] = min(got, key=lambda g: g["cost"] / g["n"]) if got else None
    if motion is None or not out.get("A"):
        return dict(out, used="A" if out.get("A") else None)
    fps = r["fps"]
    b = carried(r)
    if b and len(b[0]) >= 8:
        g = F.shot(motion, *b[:3], fps, first=out["A"])
        if g and g["speed"] < 0.7 and long:             # a slow replay: further out, to cover the same time
            b2 = carried(long)
            x = b2[0] * g["speed"] / fps
            ok = (x >= motion.t[0] - 0.02) & (x <= motion.t[-1] + 0.02)
            if ok.sum() >= 8:
                g = F.shot(motion, b2[0][ok], b2[1][ok], b2[2][ok], fps, speeds=(g["speed"], g["speed"] * 0.75, g["speed"] * 1.33), first=g)
        out["B"] = g
    if with_c or not out.get("B"):
        c = carried(r, own=True)
        if c and len(c[0]) >= 4:
            s = (out.get("B") or {}).get("speed")
            if s and s < 0.7 and long:
                c = carried(long, own=True)
                ok = (c[0] * s / fps >= motion.t[0] - 0.02) & (c[0] * s / fps <= motion.t[-1] + 0.02)
                c = (c[0][ok], c[1][ok], c[2][ok])
            if len(c[0]) >= 4:
                out["C"] = F.free(motion, *c[:3], fps, out.get("B") or out["A"])
    return dict(out, used="B" if out.get("B") else "C" if out.get("C") else "A")


def accepted(g):
    """The rule fixed in settings.json -> [] or why not"""
    a, why = F.S["accept"], []
    R, pos = np.array(g["camera"]["rotation"]), g["camera"]["position"]
    if g["miss_pct"] > a["fit_pct"]:
        why.append("fit %.1f%%" % g["miss_pct"])
    if not g["sd_rel"] <= a["sd_rel"]:
        why.append("place known to %.0f%%" % (100 * min(g["sd_rel"], 9.99)))
    if g["other"] is not None and g["other"] < a["other_direction_cost"]:
        why.append("another direction fits as well (x%.2f)" % g["other"])
    if not (.3 < pos[2] < 60 and 400 < g["camera"]["focal"] < 40000 and abs(pos[0] - 40) < 160 and abs(pos[1]) < 160 and abs(np.degrees(np.arcsin(np.clip(R[0, 2], -1, 1)))) < 8):
        why.append("not a place for a camera")
    return why


def compare(g, true, C, ball):
    """The body camera against the paint camera of the same picture."""
    from draw import NEAR
    from common import sample_feature
    import ptz_track as track
    a, b = track.from_json(true), track.from_json(g["camera"])
    d = float(np.linalg.norm(a.position - C))
    tall = 1.8 * a.focal / max(1, float(a.rotation[2] @ (C - a.position)))
    u, v = (x / np.linalg.norm(x) for x in (a.position - C, b.position - C))
    line, point = [], []
    for n in NEAR:
        p, ok = sample_feature(a, n, 400)
        q, _ = sample_feature(b, n, 400)
        ok = np.asarray(ok, bool) & np.isfinite(p).all(1) & (p > 0).all(1) & (p[:, 0] < 1920) & (p[:, 1] < 1080)
        if ok.sum() < 5:
            continue
        good = np.isfinite(q).all(1)
        point += np.where(good[ok], np.linalg.norm(np.nan_to_num(q[ok]) - p[ok], axis=1), 4000).tolist()
        Q = q[good]
        if len(Q) < 2:
            line += [4000.0] * int(ok.sum())
            continue
        s, e = Q[:-1], Q[1:]
        L = ((e - s) ** 2).sum(1) + 1e-9
        t = np.clip(((p[ok][:, None] - s) * (e - s)).sum(2) / L, 0, 1)
        line += np.minimum(np.linalg.norm(p[ok][:, None] - s - t[..., None] * (e - s), axis=2).min(1), 4000).tolist()
    P = ball_path(ball)
    p, q = a.project(P), b.project(P)
    inside = np.isfinite(p).all(1) & (p > 0).all(1) & (p[:, 0] < 1920) & (p[:, 1] < 1080)
    e = np.where(np.isfinite(q).all(1), np.linalg.norm(np.nan_to_num(q) - p, axis=1), 4000)[inside]
    pct = lambda x: None if not len(x) else [round(float(np.median(x)), 1), round(100 * float(np.median(x)) / tall, 1)]       # noqa: E731
    return dict(distance_m=round(d, 1), tall_px=round(tall), apart_m=round(float(np.linalg.norm(a.position - b.position)), 1), apart_rel=round(float(np.linalg.norm(a.position - b.position)) / d, 3), direction_deg=round(float(np.degrees(np.arccos(np.clip(u @ v, -1, 1)))), 1),
                distance_ratio=round(float(np.linalg.norm(b.position - C)) / d, 2), focal_pct=round(100 * (b.focal / a.focal - 1), 1), markings_line=pct(line), markings_point=pct(point), ball=pct(e), ball_worst_pct=round(100 * float(e.max()) / tall, 1) if len(e) else None, ball_points=int(inside.sum()))


def paint_miss(clip, n, X, true):
    """The same body drawn with the paint camera: what no body camera can be blamed for. % of his height, the better naming."""
    V = body3d.View(dict(shot=n, people=[], camera=true))
    C = np.nanmean(X[5:17], 0)
    V.scale(C)
    best = 1e9
    for p in looked(clip, n)["people"]:
        q, w = of_person(p)
        for k in F.ORDER.values():
            ok = ~np.isnan(X[:, 0]) & (w[k] >= 0.2) & ~np.isnan(q[k][:, 0])
            ok[1:5] = False
            best = min(best, 100 * float(np.median(np.linalg.norm(V.px(X[ok]) - q[k][ok], axis=1))) / V.ppm / 1.8)
    return round(best, 1)


def job(a):
    clip, n, r, true, ball = a
    X, m = arrays(r["body"], r["seq"])
    if X is None:
        return clip, n, dict(failed="no body without it", rest=r["rest"])
    t = time.time()
    got = solve_view(clip, n, X, m)
    C = np.nanmean(X[5:17], 0)
    out = dict(rest=r["rest"], body=r["body"]["verdict"], motion=r["seq"]["verdict"], instants=len(r["seq"].get("times") or []), paint_miss_pct=paint_miss(clip, n, X, true), used=got["used"])
    for f in "ABC":
        if got.get(f):
            out[f] = dict({k: got[f].get(k) for k in ("camera", "naming", "miss_px", "miss_pct", "sd_rel", "other", "speed", "shift", "pictures", "by_name", "cost")}, why_not=accepted(got[f]), **compare(got[f], true, C, ball))
    return clip, n, dict(out, seconds=round(time.time() - t, 1))


def main():
    from finish import stored_video
    import solve as cam
    BODIES.mkdir(parents=True, exist_ok=True)
    V, B, jobs = videos(), balls(), []
    with ProcessPoolExecutor(4, initializer=cam.warm) as pool:
        for c in RUN:
            S, video = stored(c), stored_video(V[c])
            for n in [*sorted(S["cams"]), None]:            # None: all views, for Test 2
                r = bodies(c, n, S, video, pool)
                if n is not None:
                    jobs.append((c, n, r, S["cams"][n]["camera"], B[c]))
                print(c, "without", n, "from", r["rest"], r["body"]["verdict"], "motion", r["seq"]["verdict"], len(r["seq"].get("times") or []), flush=True)
    out = {}
    with ProcessPoolExecutor(12) as run:
        for c, n, r in run.map(job, jobs):
            out.setdefault(c, {})[str(n)] = r
            print(c, n, r.get("failed") or "used %s, %s s" % (r["used"], r["seconds"]), flush=True)
    Path(__file__).with_name("hold.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item()) + "\n")


if __name__ == "__main__":
    main()
