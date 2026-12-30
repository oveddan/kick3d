#!/usr/bin/env python3
"""What the halfway line, the centre circle and the other left-out markings do to the camera step (run.py --cam-markings), on the stored contact frames of all seven clips. No keys, no
outside calls; the 3D steps ask the local pose service. Results in cam_midfield.md.

    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_midfield_check.py cams changes refit refit_bodies shift passer bodies motion      (any of them, in this order)

Writes only to pipeline/live/out/cam-midfield-check/."""
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out" / "cam-midfield-check"
sys.path[:0] = [str(HERE), str(HERE / "cam")]
from cam_parallel_check import CLIPS, answer, key  # noqa: E402

# markings, other frames, how: the first two and the last-but-one repeat what is stored in cam-parallel-check
WAYS = [("goal", "off", "parallel"), ("goal", "off", "serial"), ("midfield", "off", "parallel"), ("all", "off", "parallel"),
        ("goal", "on", "parallel"), ("midfield", "on", "parallel"), ("all", "on", "parallel"), ("midfield", "on", "serial")]


def cams():
    (OUT / "cams").mkdir(parents=True, exist_ok=True)
    for marks, other, way in WAYS:
        for clip in CLIPS:
            f = OUT / "cams" / ("%s_%s_%s_%s.json" % (clip, marks, other, way))
            if f.exists():
                continue
            while os.getloadavg()[0] > 20:              # somebody else needs the machine
                time.sleep(20)
            t = time.time()
            with open(f.with_suffix(".log"), "w") as log:
                code = subprocess.run([sys.executable, "-B", str(HERE / "cam_parallel_check.py"), "--one", clip, "burst", other, way, str(f)], stdout=log, stderr=log,
                                      env=dict(os.environ, KICK3D_CAM_MARKINGS=marks)).returncode
            print(f.stem, "exit", code, "%.0f s" % (time.time() - t), flush=True)
    same()


def load(clip, marks, other, way="parallel"):
    return json.loads((OUT / "cams" / ("%s_%s_%s_%s.json" % (clip, marks, other, way))).read_text())


def same():
    """The option left off: every shot's answer and every single solve against the runs made before the change; and with it on: parallel against serial."""
    for clip in CLIPS:
        for a, b, what in ((("goal", "off", "parallel"), "off_parallel", "off, before the change"), (("goal", "off", "serial"), "off_serial", "off, before the change"),
                           (("goal", "on", "parallel"), "on_parallel", "other frames, before"), (("midfield", "on", "parallel"), None, "midfield, parallel against serial")):
            x = load(clip, *a)
            y = load(clip, "midfield", "on", "serial") if b is None else json.loads((HERE / "out" / "cam-parallel-check" / ("%s_burst_%s_0.json" % (clip, b))).read_text())
            bad = [n for n in y["cameras"] if answer(x["cameras"][n]) != answer(y["cameras"][n])]
            p, q = key(x["solves"]), key(y["solves"])
            both = p.keys() & q.keys()
            print("%-11s %-34s shots %2d different %s   solves compared %3d different %d" % (clip, what, len(y["cameras"]), bad or 0, len(both), sum(p[k] != q[k] for k in both)))


# ---- the 3D body with one set of cameras or another
def stored(clip):
    folder = HERE / "out" / CLIPS[clip][0]
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    cuts = [e for e in events if e["step"] == "cuts"][-1]
    return folder, events, cuts, {e["shot"]: e["frame"] for e in events if e["step"] == "contact" and e["frame"] is not None}


def people(clip):
    """The joints of the kicker in every contact picture, accepted camera or not, from the local pose service: step 5 as finish.py runs it. Asked once and kept."""
    f = OUT / ("people_%s.pkl" % clip)
    if not f.exists():
        import cv2
        import finish
        folder, _, cuts, contact = stored(clip)
        fin = finish.Finish(lambda *a, **k: None, "vitpose")
        for n, frame in contact.items():
            fin.joints(n, cuts["shots"][n], cuts["fps"], frame, cv2.imread(str(folder / ("contact_%d.jpg" % n))), json.loads((folder / ("trace_%d.json" % n)).read_text()),
                       dict(frame=frame, camera=None, score=None))
        assert set(fin.asked) == {"vitpose"}, fin.asked
        f.write_bytes(pickle.dumps({v["shot"]: v for v in fin.views}))
    return pickle.loads(f.read_bytes())


def body(clip, cameras):
    """cameras: {shot: (camera, score)} -> the body3d event"""
    import body3d
    who = people(clip)
    return body3d.solve([dict(who[n], camera=c, score=s) for n, (c, s) in sorted(cameras.items())])


def off_others(clip, cameras):
    """{shot: metres between him in this view and the body the OTHER views give (middle of 12 joints, best of the four namings)}"""
    import body3d
    import numpy as np
    who, out = people(clip), {}
    for n in cameras:
        r = body(clip, {m: c for m, c in cameras.items() if m != n})
        if not r["joints"] or not who[n]["people"]:
            out[n] = None
            continue
        J = np.array([[np.nan] * 3 if p is None else p for p in r["joints"]], float)
        V = body3d.View(dict(who[n], camera=cameras[n][0], score=cameras[n][1]))
        V.scale(np.nanmean(J[5:], 0))
        q = V.px(J)
        out[n] = round(min(float(np.nanmedian(np.linalg.norm(q - k[body3d.order(*s)], axis=1)[5:])) for k in V.k for s in body3d.SWAPS) / V.ppm, 3)
    return out


def accepted(clip, marks, other):
    return {int(n): (c["camera"], c["score"]) for n, c in load(clip, marks, other)["cameras"].items() if c["accepted"]}


def rescue(base, more):
    """The cameras there are anyway, unchanged, and only for refused shots those of the other column."""
    return {**more, **base}


def brief(r):
    pct = [v["miss_pct"] for v in r["views"] if v["used"]]
    import numpy as np
    return dict(verdict=r["verdict"], views=r["n_views"], doubtful=len(r["doubtful"]), pct=pct, middle=round(float(np.median(pct)), 1) if pct else None, worst=max(pct, default=None), why=[w.split(":")[0] for w in r["why"]])


def columns(clip):
    """Every set of cameras that is compared: {name: {shot: (camera, score)}}"""
    a = {(m, o): accepted(clip, m, o) for m in ("goal", "midfield", "all") for o in ("off", "on")}
    out = {"today": a["goal", "off"]}
    for m in ("midfield", "all"):
        out["%s: rescue only" % m] = rescue(a["goal", "off"], a[m, "off"])
        out["%s: everywhere" % m] = a[m, "off"]
    out["other frames"] = a["goal", "on"]
    for m in ("midfield", "all"):
        out["other frames + %s: rescue only" % m] = rescue(a["goal", "on"], a[m, "on"])
        out["other frames + %s: everywhere" % m] = a[m, "on"]
    return out


def bodies():
    table = {}
    for clip in CLIPS:
        table[clip], base = {}, None
        for name, cameras in columns(clip).items():
            r = body(clip, cameras)
            row = dict(brief(r), cameras=len(cameras), shots=sorted(cameras), off_others=off_others(clip, cameras), joints=r["joints"])
            table[clip][name] = row
            print("%-11s %-38s cameras %d %s\n             %s views %d doubtful %d  middle/worst %s/%s %%  %s\n             off the others, m: %s" % (
                clip, name, len(cameras), sorted(cameras), row["verdict"], row["views"], row["doubtful"], row["middle"], row["worst"], row["why"], row["off_others"]), flush=True)
    (OUT / "bodies.json").write_text(json.dumps(table))


def split(a, b):
    """How camera b (dict) differs from a: metres along a's viewing direction and across it, degrees, focal length in per cent, and pixels at the goal area."""
    import numpy as np
    import cv2
    d, R = np.subtract(b["position"], a["position"]), np.array(a["rotation"], float)
    along = float(R[2] @ d)
    return dict(along_m=round(along, 2), across_m=round(float(np.linalg.norm(d - along * R[2])), 2), turn_deg=round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(np.array(b["rotation"]) @ R.T)[0]))), 3),
                focal_pct=round(100 * (b["focal"] / a["focal"] - 1), 2))


def changes():
    """Shots whose answer is not the same with the new markings."""
    for clip in CLIPS:
        for other in ("off", "on"):
            g = load(clip, "goal", other)["cameras"]
            for m in ("midfield", "all"):
                for n, c in load(clip, m, other)["cameras"].items():
                    if answer(c) != answer(g[n]):
                        print(clip, "other frames", other, m, "shot", n, "accepted %s -> %s" % (g[n]["accepted"], c["accepted"]), "score", g[n]["score"], c["score"], c.get("method"), c.get("choice"),
                              split(g[n]["camera"], c["camera"]) if g[n]["accepted"] and c["accepted"] else "", (c.get("why") or [""])[0][:160], "| was:", (g[n].get("why") or [""])[0][:160])


# ---- cameras the chain accepts already, fitted again with the extra markings
MID = ["halfway", "centre_circle"]


def tools():
    os.environ["KICK3D_CAM_MARKINGS"] = "all"            # so that every marking has its curve; which are used is said call by call
    import solve
    solve.warm()
    import assign as A
    import paint
    import ptz_track as track
    return A, paint, track


def find(im, cam, names, reach):
    """solve.confirm's way of looking: {marking: at most 60 pixels}"""
    _, paint, _ = tools()
    import numpy as np
    out = {}
    for n in names:
        try:
            p = paint.snap(im, cam, n, reach=reach)
        except Exception:  # noqa: BLE001
            p = None
        if p is not None and len(p):
            out[n] = np.asarray(p)[:: max(1, len(p) // 60)]
    return out


def px(cam, feats):
    A, _, _ = tools()
    return {n: round(v, 2) for n, v in A.S.per_feature(cam, feats).items()}


def left_out(cam, feats, only=None):
    """judge.leave_one_out, for some markings: fit without it, how far is it missed (px)."""
    from judge import leave_one_out
    got = leave_one_out(cam, feats)
    return {n: round(v, 2) for n, v in got.items() if only is None or n in only}


def middle(d):
    import numpy as np
    d = [v for v in d.values() if v is not None]
    return round(float(np.median(d)), 2) if d else None


def refit_shot(job):
    """One accepted shot. At contact: the stored camera, the same fitted again to the goal markings (that is the noise of refitting), and with the midfield ones.
    Over the pan: pictures up to 2.5 s either way, one place and lens for all, with and without them."""
    clip, n, camera = job
    A, paint, track = tools()
    import cv2
    import finish
    import numpy as np
    cv2.setNumThreads(1)
    _, _, cuts, contact = stored(clip)
    shot, frame, video = cuts["shots"][n], contact[n], finish.stored_video(ROOT.parent / "video" / CLIPS[clip][1])
    goal = [m for m in paint.NAMES if m not in paint.EXTRA and m != "corner_arc"]
    full = lambda im: im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)     # noqa: E731
    im, cam = full(video.grab([frame])[frame]), track.from_json(camera)
    out = dict(clip=clip, shot=n, frame=frame)

    def again(cam, names, reaches=(7, 7)):
        for r in reaches:
            feats = find(im, cam, names, r)
            if len(feats) < 4:
                return None, feats
            new = A.resolve(feats, cam, .05 if len(feats) >= 6 else 0.0)
            if not A.sane(new):
                return None, feats
            cam = new
        return cam, find(im, cam, names, 7)
    a, fa = again(cam, goal)
    b, fb = again(cam, goal + MID, (24, 7, 7))
    out["contact"] = dict(goal=sorted(fa), midfield=[m for m in MID if m in fb], midfield_near=sorted(find(im, cam, MID, 24)))
    if a is not None:
        out["contact"]["again"] = dict(camera=track.to_json(a), **split(camera, track.to_json(a)), left_out=left_out(a, fa))
    if b is not None and out["contact"]["midfield"]:
        old = {m: p for m, p in fb.items() if m not in MID}
        only = A.resolve(old, cam, .05 if len(old) >= 6 else 0.0) if len(old) >= 4 else None      # the same pixels without the midfield ones
        out["contact"]["with"] = dict(camera=track.to_json(b), **split(camera, track.to_json(b)), px=px(b, fb), stored_px=px(cam, fb), left_out=left_out(b, fb),
                                      left_out_goal_only=left_out(only, old) if A.sane(only) else None, midfield_missed_without=px(only, {m: fb[m] for m in MID if m in fb}) if A.sane(only) else None)
    # the pan
    step, reach = max(1, round(video.fps / 3)), round(2.5 * video.fps)
    lo, hi = max(shot[0] + 2, frame - reach), min(shot[1] - 2, frame + reach)
    cams, stop = {frame: cam}, []
    for side, end in ((-1, lo), (1, hi)):
        ks = list(range(frame, end + side, side))
        if len(ks) < 2:
            continue
        grey = {}
        for i in range(0, len(ks), 40):
            grey.update({k: cv2.cvtColor(full(x), cv2.COLOR_BGR2GRAY) for k, x in video.grab(ks[i:i + 40]).items()})
        got, _, why = track.follow([grey[k] for k in ks], cam)
        cams.update(dict(zip(ks, got)))
        if why:
            stop.append("%+d: %s" % (ks[len(got) - 1] - frame, why))
    at = sorted(k for k in cams if (k - frame) % step == 0)
    pics = {k: full(x) for k, x in video.grab(at).items()}
    out["pan"] = dict(pictures=len(at), stop=stop)

    def pulled(c, feats):
        from scipy.optimize import least_squares
        return track.turned(c, least_squares(lambda x: A.S.feat_res(track.turned(c, x), feats), np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=1.0, max_nfev=30).x)
    here, feats = {}, {}
    for k in at:
        c, f = cams[k], {}
        for r in (20, 10, 6):
            f = find(pics[k], c, goal + MID, r)
            if len(f) < 3:
                break
            c = pulled(c, f)
        if len(f) >= 3:
            here[k], feats[k] = c, f
    out["pan"]["used"] = len(here)
    out["pan"]["with_midfield"] = [k - frame for k in here if set(feats[k]) & set(MID)]
    out["pan"]["markings"] = {str(k - frame): sorted(feats[k]) for k in here}
    if not out["pan"]["with_midfield"] or frame not in here:
        return out

    def joint(names):
        ks = [k for k in here if len(set(feats[k]) & set(names)) >= 3]
        if frame not in ks:
            return None
        cs, _, _ = A.S.solve_shot([{m: p for m, p in feats[k].items() if m in names} for k in ks], [here[k] for k in ks])
        return dict(zip(ks, cs))

    def missed(j, m, names):
        """How far marking m lies from where a joint fit without it puts it, middle over the pictures; pictures the fit left out are turned and zoomed onto `names` first."""
        e = []
        for k in here:
            f = {x: p for x, p in feats[k].items() if x in names}
            if m in feats[k] and (k in j or len(f) >= 2):
                c = j[k] if k in j else A.S.fit_rotation(f, A.S.make(A.S.rot_x(here[k]), A.S.image_kd(j[frame]), j[frame].position))
                e.append(px(c, {m: feats[k][m]})[m])
        return round(float(np.median(e)), 2) if e else None
    old, new = joint(goal), joint(goal + MID)
    if old is None or new is None:
        return out
    pan = out["pan"]
    pan["goal_only"] = dict(camera=track.to_json(old[frame]), **split(camera, track.to_json(old[frame])))
    pan["with"] = dict(camera=track.to_json(new[frame]), **split(camera, track.to_json(new[frame])), against_goal_only=split(track.to_json(old[frame]), track.to_json(new[frame])))
    pan["stored_place_px"] = {m: round(float(np.median([px(here[k], {m: feats[k][m]})[m] for k in here if m in feats[k]])), 2) for m in goal + MID if any(m in feats[k] for k in here)}
    pan["with_px"] = {m: round(float(np.median([px(new[k], {m: feats[k][m]})[m] for k in new if m in feats[k]])), 2) for m in goal + MID if any(m in feats[k] for k in new)}
    seen = [m for m in goal + MID if sum(m in f for f in feats.values()) >= 1]
    pan["left_out_goal_only"], pan["left_out_with"] = {}, {}
    pan["midfield_missed_without"] = {m: missed(old, m, goal) for m in MID if m in seen}
    for m in seen:
        if m in MID:
            continue
        for where, names in (("left_out_goal_only", goal), ("left_out_with", goal + MID)):
            rest = [x for x in names if x != m]
            j = joint(rest)
            pan[where][m] = missed(j, m, rest) if j else None
    return out


def refit():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(clip, n, c) for clip in CLIPS for n, (c, _) in sorted(accepted(clip, "goal", "off").items())]
    rows = []
    with ProcessPoolExecutor(12, initializer=tools) as pool:
        for f in [pool.submit(refit_shot, j) for j in jobs]:
            try:
                rows.append(f.result())
            except Exception as error:  # noqa: BLE001
                print("failed:", repr(error)[:300], flush=True)
                continue
            r = rows[-1]
            print(r["clip"], r["shot"], "contact", {k: v for k, v in r["contact"].items() if k not in ("again", "with")}, "| pan", {k: r["pan"][k] for k in ("pictures", "used", "with_midfield", "stop") if k in r["pan"]}, flush=True)
    (OUT / "refit.json").write_text(json.dumps(rows))


def refit_bodies():
    """The 3D body with the accepted cameras as they are, and with those that have a refit in its place. The goal-only refits are the control: what refitting does by itself."""
    import numpy as np
    rows, table = json.loads((OUT / "refit.json").read_text()), {}
    for clip in CLIPS:
        base = accepted(clip, "goal", "off")
        sets = {"stored": base}
        for name, get in (("contact, goal only", lambda r: r["contact"].get("again") if "with" in r["contact"] else None), ("contact, with midfield", lambda r: r["contact"].get("with")),
                          ("pan, goal only", lambda r: r["pan"].get("goal_only")), ("pan, with midfield", lambda r: r["pan"].get("with"))):
            new = {r["shot"]: (get(r)["camera"], base[r["shot"]][1]) for r in rows if r["clip"] == clip and get(r)}
            if new:
                sets[name] = {**base, **new}
        first = None
        for name, cameras in sets.items():
            r = body(clip, cameras)
            row = dict(brief(r), shots=[n for n in cameras if cameras[n] != base[n]], off_others=off_others(clip, cameras), joints=r["joints"], by_shot={v["shot"]: v.get("miss_pct") for v in r["views"]})
            first = first or row
            both = [j for j in range(5, 17) if r["joints"] and first["joints"] and r["joints"][j] and first["joints"][j]]
            d = np.array([np.subtract(r["joints"][j], first["joints"][j]) for j in both]) if both else np.zeros((1, 3))
            row["moved_cm"], row["shape_cm"] = round(100 * float(np.median(np.linalg.norm(d, axis=1))), 1), round(100 * float(np.median(np.linalg.norm(d - np.median(d, 0), axis=1))), 1)
            o = [x for x in row["off_others"].values() if x is not None]
            row["off_middle"], row["off_worst"] = (round(float(np.median(o)), 3), max(o)) if o else (None, None)
            table.setdefault(clip, {})[name] = row
            print("%-11s %-24s refitted %-15s %-7s views %d doubtful %2d  miss %% %s/%s  off the others m %s/%s %s  body moved %s cm, shape %s" % (clip, name, row["shots"], row["verdict"], row["views"], row["doubtful"], row["middle"], row["worst"],
                  row["off_middle"], row["off_worst"], row["off_others"], row["moved_cm"], row["shape_cm"]), flush=True)
    (OUT / "refit_bodies.json").write_text(json.dumps(table))


def shift():
    """Serie A only. (1) pipeline/passer/joint.py's refitted cameras at the shot on goal: how they moved, how sure the stored place is each way, the pixels they move the player by, and the 3D body.
    (2) The resting ball at the pass, with each candidate place and lens turned and zoomed onto the lines of that picture."""
    A, paint, track = tools()
    import cv2
    import finish
    import numpy as np
    import judge as J
    base = accepted("seriea", "goal", "off")
    joint = pickle.loads((ROOT / "passer" / "out" / "joint.pkl").read_bytes())
    rows = {r["shot"]: r for r in json.loads((OUT / "refit.json").read_text()) if r["clip"] == "seriea"}
    _, _, _, contact = stored("seriea")
    ball = json.loads((ROOT / "passer" / "out" / "ball_at_pass.json").read_text())["views"]
    video, goal = finish.stored_video(ROOT.parent / "video" / CLIPS["seriea"][1]), [m for m in paint.NAMES if m not in paint.EXTRA and m != "corner_arc"]
    r0, out, new = body("seriea", base), {}, {}
    X = np.array([p for p in r0["joints"] if p])
    for n, (c, score) in sorted(base.items()):
        im, cam = video.grab([contact[n]])[contact[n]], track.from_json(c)
        im = im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        far = joint[n][max(joint[n])]
        new[n] = (far, score)
        f = find(im, cam, goal, 7)
        x0 = np.r_[A.S.rot_x(cam), cam.position, A.S.image_kd(cam)]             # judge.spread, but split into along and across
        h = np.array([1e-4] * 4 + [1e-2] * 3 + [1e-4])
        res = lambda x: A.S.feat_res(A.S.make(x[:4], x[7], x[4:7]), f)       # noqa: E731
        D = np.column_stack([(res(x0 + h * (np.arange(8) == i)) - res(x0 - h * (np.arange(8) == i))) / (2 * h[i]) for i in range(8)])
        C = np.linalg.pinv(D.T @ D / J.SIGMA ** 2 + np.diag([0] * 7 + [1 / .03 ** 2]))[4:7, 4:7]
        a = cam.rotation[2]
        P = np.eye(3) - np.outer(a, a)
        out[n] = dict(split(c, far), expected_along_m=round(float(np.sqrt(a @ C @ a)), 2), expected_across_m=round(float(np.sqrt(np.trace(P @ C @ P))), 2),
                      player_px=round(float(np.median(np.linalg.norm(track.from_json(far).project(X) - cam.project(X), axis=1))), 1), goal_px_stored=middle(px(cam, f)), goal_px_refit=middle(px(track.from_json(far), f)))
        print("shot", n, out[n], flush=True)
    for name, cams in (("stored", base), ("passer's refit", new)):
        r = body("seriea", cams)
        o = off_others("seriea", cams)
        print(name, {k: v for k, v in brief(r).items() if k != "why"}, "off the others", o, "middle %.3f worst %.3f" % (np.median(list(o.values())), max(o.values())),
              "body moved cm %.1f" % (100 * np.median([np.linalg.norm(np.subtract(p, q)) for p, q in zip(r["joints"], r0["joints"]) if p and q])))
    frames, spots = {0: 111, 2: 1327, 3: 1621, 6: 2623, 8: 3432, 9: 4139}, {}
    for n, f in frames.items():
        im = video.grab([f])[f]
        im = im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        near = track.from_json(joint[n][min(joint[n], key=lambda k: abs(k - f))])
        feats = find(im, near, goal + MID, 10)
        for name, d in (("stored place", base[n][0]), ("pan, goal only", rows[n]["pan"].get("goal_only", {}).get("camera")), ("pan, with midfield", rows[n]["pan"].get("with", {}).get("camera")), ("passer's refit", joint[n][max(joint[n])])):
            if d is None or len(feats) < 2:
                continue
            c = track.from_json(d)
            c = A.S.fit_rotation(feats, A.S.make(A.S.rot_x(near), A.S.image_kd(c), c.position))
            spots.setdefault(name, {})[n] = (np.round(c.on_ground(np.array([ball[str(n)]["px"]]), 0.11)[0, :2], 2).tolist(), px(c, feats))
    for name, s in spots.items():
        P = np.array([v[0] for v in s.values()])
        print("ball,", name, {n: v[0] for n, v in s.items()}, "| furthest two apart %.2f m" % max(np.linalg.norm(a - b) for a in P for b in P), "| line px", {n: middle(v[1]) for n, v in s.items()}, flush=True)
    (OUT / "shift.json").write_text(json.dumps(dict(shots=out, ball=spots)))


# ---- the six midfield views of pipeline/passer/README.md, solved afresh; the ball lies still there
def passer_one(marks):
    """In its own process, because the markings are chosen when paint.py is loaded."""
    import finish
    import nets
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    import solve
    import ptz_track as track
    P = ROOT / "passer" / "out"
    ball, joint = json.loads((P / "ball_at_pass.json").read_text())["views"], pickle.loads((P / "joint.pkl").read_bytes())
    old = pickle.loads((P / "cams.pkl").read_bytes())
    video, out = finish.stored_video(ROOT.parent / "video" / CLIPS["seriea"][1]), {}
    frames = {0: 111, 2: 1327, 3: 1621, 6: 2623, 8: 3432, 9: 4139}          # two pictures before the pass: where the ball was measured
    pics = video.grab([frames[0]])
    for n in list(frames)[1:]:
        pics.update(video.grab([frames[n]]))
    with ProcessPoolExecutor(6, initializer=solve.warm) as pool, ProcessPoolExecutor(1) as net:
        marks_seen = {n: net.submit(nets.look, pics[f]).result() for n, f in frames.items()}
        jobs = {n: (pool.submit(solve.solve, "learned", pics[f], marks_seen[n]), pool.submit(solve.solve, "classical", pics[f]), pool.submit(track.anchor, pics[f], old[n][f]) if f in old[n] else None)
                for n, f in frames.items()}
        for n, (a, b, c) in jobs.items():
            row = {}
            for kind, r in (("learned", a.result()), ("classical", b.result()), ("the shot camera followed there", c and c.result())):
                if r is None:
                    continue
                cam = r["camera"] or r.get("found")
                row[kind] = dict(accepted=r["accepted"], why=r["why"], score=r.get("score"), markings=r.get("markings"), camera=cam)
                if cam:
                    near = joint[n][min(joint[n], key=lambda k: abs(k - frames[n]))]
                    q = track.from_json(cam).on_ground(np.array([ball[str(n)]["px"]]), 0.11)[0, :2]
                    row[kind].update(ball=np.round(q, 2).tolist(), ball_off_m=round(float(np.linalg.norm(q - [57.05, -5.05])), 2), place_against_refit_m=round(float(np.linalg.norm(np.subtract(cam["position"], near["position"]))), 1))
            out[n] = row
    (OUT / ("passer_%s.json" % marks)).write_text(json.dumps(out))


def passer():
    for marks in ("goal", "midfield", "all"):
        subprocess.run([sys.executable, "-B", __file__, "passer_one:" + marks], env=dict(os.environ, KICK3D_CAM_MARKINGS=marks), check=True)
        for n, row in json.loads((OUT / ("passer_%s.json" % marks)).read_text()).items():
            for kind, r in row.items():
                print("%-9s shot %s %-31s %-7s score %s markings %s ball off %s m, place %s m from the refit  %s" % (marks, n, kind, "ACCEPT" if r["accepted"] else "refuse", r["score"], r["markings"], r.get("ball_off_m"), r.get("place_against_refit_m"), "; ".join(r["why"] or [])[:150]), flush=True)


# ---- the motion through the kick, from stored runs whose camera events are replaced
def motion():
    """finish.from_run, as run.py --from-run does it, without the ball. One after the other: they share one pose service."""
    rows = json.loads((OUT / "motion.json").read_text()) if (OUT / "motion.json").exists() else {}
    for clip in CLIPS:
        seen = {}
        folder, events, _, contact = stored(clip)
        for name, cameras in columns(clip).items():
            if name.startswith("all") or "+ all" in name:
                continue
            marks = "midfield" if "midfield" in name else "goal"            # the motion step's own line check looks for the same markings
            tag = json.dumps([marks if "everywhere" in name else "goal", {n: c for n, (c, _) in sorted(cameras.items())}])
            if "%s|%s" % (clip, name) in rows:
                seen[tag] = rows["%s|%s" % (clip, name)]
                continue
            if tag not in seen:
                src, dst = OUT / "motion" / clip / ("in_%d" % len(seen)), OUT / "motion" / clip / ("out_%d" % len(seen))
                src.mkdir(parents=True, exist_ok=True)
                for n in contact:
                    for f in ("contact_%d.jpg" % n, "trace_%d.json" % n):
                        (src / f).unlink(missing_ok=True)
                        (src / f).symlink_to(folder / f)
                ev = [e if e["step"] != "camera" else dict(e, accepted=e["shot"] in cameras, camera=cameras.get(e["shot"], (None, 0))[0], score=cameras.get(e["shot"], (None, e["score"]))[1]) for e in events]
                (src / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
                with open(OUT / "motion" / clip / ("log_%d" % len(seen)), "w") as log:
                    code = subprocess.run([sys.executable, "-B", str(HERE / "run.py"), str(ROOT.parent / "video" / CLIPS[clip][1]), "--from-run", str(src), "--out", str(dst), "--pose", "vitpose", "--sequence", "--no-ball",
                                           "--cam-markings", marks if "everywhere" in name else "goal"], stdout=log, stderr=log).returncode
                got = [json.loads(x) for x in (dst / "events.jsonl").read_text().splitlines()] if code == 0 else []
                b, q = ([e for e in got if e["step"] == s] for s in ("body3d", "body3d_seq"))
                seen[tag] = dict(exit=code, body=dict(brief(b[0]), joints=b[0]["joints"]) if b else None,
                                 motion=dict(verdict=q[0]["verdict"], instants=len(q[0]["times"]), views=[v["shot"] for v in q[0]["views"] if v.get("used")], n_views=q[0].get("n_views"), miss_cm=[v.get("miss_cm") for v in q[0]["views"] if v.get("used")],
                                             foot=q[0].get("peak_foot_speed"), why=[w.split(":")[0] for w in q[0]["why"]]) if q else None)
            rows["%s|%s" % (clip, name)] = seen[tag]
            r = seen[tag]
            print("%-11s %-38s body %s %s views | motion %s" % (clip, name, r["body"] and r["body"]["verdict"], r["body"] and r["body"]["views"], r["motion"] and {k: v for k, v in r["motion"].items() if k != "n_views"}), flush=True)
            (OUT / "motion.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        globals()[step.split(":")[0]](*step.split(":")[1:])
