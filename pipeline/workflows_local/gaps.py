"""The three things no hosted Workflow does, as steps of a Workflow on this laptop. One example or two of each, compared with the live chain.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_local/gaps.py video|frame|streaks

video    a: a video file through the engine's own video pipeline (pipeline/workflow/cuts/cut_accumulate.json, which remembers every frame until the last), and through one block that opens the file itself
frame    b and c: a file, a frame number and the kicker's box in; the camera (two networks and our solver) and the joints with toes out
streaks  why kick3d-ball-streaks differs a little here: the same request with the hosted service's JPEG step imitated, and what it does to the ball's speed
"""
import json
import sys
import time

import engine
from engine import HERE, ROOT

sys.path[:0] = [str(ROOT / "live"), str(ROOT / "live/cam"), str(ROOT / "workflow/cuts"), str(ROOT / "workflows_hosted"), str(ROOT / "cuts_cloud")]
import local_steps  # noqa: E402

RUN = ROOT / "workflows_hosted/e2e/out/run1"
RESULTS = HERE / "results.json"


def save(name, row):
    r = json.loads(RESULTS.read_text())
    r.setdefault("gaps", {})[name] = row
    RESULTS.write_text(json.dumps(r, indent=1) + "\n")
    print(name, json.dumps(row), flush=True)


def film(clip):
    import clips
    return ROOT.parent / "video" / clips.FILM[clip]


def video():
    from inference import InferencePipeline
    spec, out = json.loads((ROOT / "workflow/cuts/cut_accumulate.json").read_text()), {}
    for clip in ("yamal", "pulisic"):
        want = next(e for e in map(json.loads, (RUN / clip / "events.jsonl").read_text().splitlines()) if e["step"] == "cuts")
        rows, _, t = [], None, time.time()

        def sink(prediction, frame):
            rows.append({k: prediction[k] for k in ("done", "shots", "frames_seen")})
        p = InferencePipeline.init_with_workflow(video_reference=str(film(clip)), workflow_specification=spec, api_key=engine.KEY, on_prediction=sink, max_fps=None)
        p.start()
        p.join()
        s = round(time.time() - t, 1)
        last = rows[-1] if rows else {}
        t = time.time()
        one, _, _ = engine.run(local_steps.VIDEO_TO_SHOTS, {"path": str(film(clip))})
        out[clip] = dict(frames=want["frames_read"], shots=len(want["shots"]),
                         pipeline=dict(seconds=s, times_called=len(rows), frames_remembered=last.get("frames_seen"), done=last.get("done"), shots=len(last.get("shots") or []), same_as_live=[list(x[:2]) for x in last.get("shots") or []] == [x[:2] for x in want["shots"]]),
                         one_block=dict(seconds=round(time.time() - t, 1), shots=len(one[0]["shots"]), same_as_live=[x[:2] for x in one[0]["shots"]] == [x[:2] for x in want["shots"]]))
        save("a_video", out)


def apart(a, b):
    """As pipeline/workflows_hosted/camera/solve_hosted.py: where two cameras put the ground seen in the picture (px, middle), and metres between their places."""
    import numpy as np
    from common import cam_of
    a, b = cam_of(a), cam_of(b)
    g = np.array([[x, y, 0] for x in np.arange(0, 53, 2.) for y in np.arange(-34, 35, 2.)], float)
    p, q = a.project(g), b.project(g)
    ok = (((g - a.position) @ a.rotation.T)[:, 2] > 0.5) & np.isfinite(p).all(1) & np.isfinite(q).all(1) & (p > 0).all(1) & (p[:, 0] < 1920) & (p[:, 1] < 1080)
    return dict(px=round(float(np.median(np.linalg.norm(p - q, axis=1)[ok])), 3), m=round(float(np.linalg.norm(a.position - b.position)), 3))


def frame():
    import judge, learned_solve  # noqa: F401,E401      first: pipeline/live/cam and pipeline/step1/pick each have a common.py
    import numpy as np
    import clips
    out = {}
    for clip, shot in (("yamal", 6), ("pulisic", 7)):
        ev = clips.events(clip)
        cam = next(e for e in ev if e["step"] == "camera" and e["shot"] == shot)
        him = next(e for e in ev if e["step"] == "joints" and e["shot"] == shot)
        pack = json.loads((clips.folder(clip) / ("trace_%d.json" % shot)).read_text())
        cuts = [e for e in ev if e["step"] == "cuts"][-1]
        box = box_at(pack, cuts["shots"][shot], him["frame"], cuts["fps"])
        rows, s, sent = engine.run(local_steps.FRAME_TO_CAMERA, dict(path=str(film(clip)), frame=him["frame"], kicker_box=box))
        c, k = rows[0]["camera"], engine.plain(rows[0]["kicker"])
        toes = [None if a is None or b is None else round(float(np.linalg.norm(np.array(a) - b)), 2) for a, b in zip(k["toes"], (him["left_toe"], him["right_toe"]))]
        out[clip] = dict(shot=shot, frame=him["frame"], workflow_seconds=s, requests_through_helper=len(sent),
                         camera=dict(accepted=c["accepted"], why=c["why"], score=c["score"], live_accepted=cam["accepted"], live_score=cam["score"], live_method=cam.get("method"), from_live=apart(cam["camera"], c["camera"]) if c["camera"] and cam["camera"] else None,
                                     **{n: c[n] for n in ("load_s", "networks_s", "solve_s")}),
                         toes=dict(live_pose=him["pose"], joints_from_live_px=dict(middle=round(float(np.median(np.linalg.norm(np.array(k["xy"]) - him["xy"], axis=1))), 2), worst=round(float(np.linalg.norm(np.array(k["xy"]) - him["xy"], axis=1).max()), 2)),
                                   toes_from_live_px=toes, toe_conf=[round(x, 2) for x in k["toe_conf"]]))
        save("bc_frame", out)


def box_at(trace, shot, f, fps):
    """pipeline/live/joints.py `box_at`, without importing pipeline/live/contact.py (it brings the other common.py)."""
    import ast
    import numpy as np
    at = next(ast.literal_eval(n.value) for n in ast.parse((ROOT / "live/contact.py").read_text()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BOX_AT")
    seen = [(g, b) for g, b in zip(sorted({max(shot[0], trace["centre"] - round(s * fps)) for s in at}), trace["box"]) if b]
    b = np.array([x[1] for x in seen], float)[:, [1, 0, 3, 2]] / 1000 * [1920, 1080, 1920, 1080]
    return [round(float(np.interp(f, [x[0] for x in seen], b[:, k])), 1) for k in range(4)]


def streaks():
    import subprocess
    import compare
    out = {}
    for clip in ("yamal", "pulisic"):
        c, folder = compare.Clip(clip), HERE / "out" / clip
        kept = lambda n: json.loads((folder / ("motion_%s.json" % n)).read_text())       # noqa: E731
        s = kept("kick3d-ball-streaks")
        ask, = c.ball_streaks({"motion/kick3d-ball": kept("kick3d-ball")["hosted"]})

        def speed(found):
            ball = engine.run(compare.spec("motion/kick3d-ball"), dict(views=c.given, motion=c.m["motion"], body=c.m["body"], fps=c.fps, finds=c.m["finds"], streaks=[found]))[0][0]["ball"]
            return (ball["launch"] or {}).get("speed_ms")
        (folder / "jpeg_ask.json").write_text(json.dumps(dict(workflow="motion/kick3d-ball-streaks", inputs=ask)))
        subprocess.run([sys.executable, "-B", str(HERE / "jpeg.py"), str(folder / "jpeg_ask.json"), str(folder / "jpeg_answer.json")], check=True, capture_output=True,
                       env=engine.BEFORE)
        n, far, other = compare.diff(json.loads((folder / "jpeg_answer.json").read_text()), s["hosted"][0])
        out[clip] = dict(speed_with_local_streaks=speed(s["local"][0][0]["streaks"]), speed_with_hosted_streaks=speed(s["hosted"][0][0]["streaks"]),
                         with_hosted_jpeg_imitated=dict(numbers=n, different=len(far), largest=round(max((d for d, _ in far), default=0), 6), other=len(other)))
    save("streaks", out)


if __name__ == "__main__":
    {"video": video, "frame": frame, "streaks": streaks}[sys.argv[1]]()
    print("connections tried past the helper:", engine.blocked)
