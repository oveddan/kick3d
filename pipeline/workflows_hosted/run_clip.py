"""Drive the Workflows for one of the seven clips, from the video file to the 3D body, and say which part ran where.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/run_clip.py ronaldo

On this machine: decoding the video, drawing the sheets, the exact contact frame, the kicker's box and the camera. The last three are NOT worked out here: they
are read from the live chain's stored run of the clip. Everything else is a hosted Workflow. This is a script calling Workflows, not one Workflow.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import clips
import hosted

sys.path.append(str(clips.ROOT / "cuts_cloud"))
import run_cloud  # noqa: E402


def main(clip):
    out, took = clips.OUT / "run" / clip, {}
    out.mkdir(parents=True, exist_ok=True)

    def timed(name, f):
        t = time.time()
        r = f()
        took[name] = round(time.time() - t, 1)
        print("%-46s %6.1f s" % (name, took[name]), flush=True)
        return r

    spec = json.loads((clips.ROOT / "cuts_cloud/cut_chunk.json").read_text())
    changes, about = timed("cuts (decode here, Workflow hosted)", lambda: run_cloud.detect(clips.ROOT.parent / "video" / clips.FILM[clip], run_cloud.hosted(spec)))
    starts = [0] + [t["first"] for t in changes]
    ranges = [(a, b - 1) for a, b in zip(starts, starts[1:] + [about["frames"]])]
    d = timed("sheets drawn (here)", lambda: clips.prepare(clip, ranges, about["fps"], out))
    rows, _ = timed("kick3d-pick (hosted)", lambda: hosted.run("kick3d-pick", {"sheets": [hosted.image(out / ("shot_%d.jpg" % x["n"])) for x in d["shots"]], "shots": [{k: v for k, v in x.items() if k != "frames"} for x in d["shots"]], "fps": d["fps"]}))
    picked = [p["shot"] for p in rows[0]["picks"] if p["picked"]]
    with ThreadPoolExecutor(4) as pool:
        coarse = timed("kick3d-contact, %d shots (hosted)" % len(picked), lambda: list(pool.map(lambda n: hosted.run("kick3d-contact", {"sheet": [hosted.image(out / ("coarse_%d.jpg" % n))], "frames": [d["shots"][n]["frames"]]})[0][0]["frame"], picked)))
    views = [v for v in clips.views(clip) if v["camera"]]                # stored: exact contact frame, box, camera
    inside = {v["frame"]: next(i for i, (a, b) in enumerate(ranges) if a <= v["frame"] <= b) for v in views}
    rows, _ = timed("kick3d-views-to-body, %d views (hosted)" % len(views), lambda: hosted.run("kick3d-views-to-body", {
        "image": [hosted.image(v["path"]) for v in views], "kicker_box": [v["box"] for v in views], "camera": [dict(shot=v["shot"], camera=v["camera"], score=v["score"], size=v["size"]) for v in views]}))
    stored = [e for e in clips.events(clip) if e["step"] == "cuts"][-1]["shots"]
    result = dict(clip=clip, shots=ranges, same_shots_as_live=[list(r) for r in ranges] == [s[:2] for s in stored], picked=picked, coarse_contact=dict(zip(picked, coarse)),
                  stored_views=[dict(shot=v["shot"], frame=v["frame"], in_a_picked_shot=inside[v["frame"]] in picked) for v in views], verdict=rows[0]["verdict"], joints=rows[0]["joints"], seconds=took, hosted_calls=len(hosted.calls) + about["requests"])
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "joints"}))


if __name__ == "__main__":
    main(sys.argv[1])
