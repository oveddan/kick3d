"""kick3d-body and kick3d-views-to-body (hosted) against pipeline/live/body3d.py on this machine, one 3D body a clip, cameras from the stored runs.
    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/compare_body.py [ask | table]"""
import json
import sys

import numpy as np

import clips      # first: it finds the live chain
import body3d
import hosted

STORE = clips.OUT / "body"


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else v.item()))


def local(rows):
    return plain(body3d.solve([dict(v, people=[dict(p, xy=np.array(p["xy"], float), conf=np.array(p["conf"], float)) for p in v["people"]]) for v in rows]))


def ask(clip):
    kept = STORE / (clip + ".json")
    if kept.is_file():
        return
    views = [v for v in clips.views(clip) if v["camera"]]
    joints_of = {v["shot"]: json.loads((clips.OUT / "picture" / ("%s_%d.json" % (clip, v["shot"]))).read_text()) for v in views}
    k = lambda v: np.array([1920 / v["size"][0], 1080 / v["size"][1]])        # noqa: E731
    given = {side: [dict(shot=v["shot"], camera=v["camera"], score=v["score"], people=[dict({n: p[n] for n in ("conf", "score", "turn")}, xy=(np.array(p["xy"]) * k(v)).tolist()) for p in find(joints_of[v["shot"]])]) for v in views]
             for side, find in (("local", lambda j: j["local"]), ("hosted", lambda j: j["hosted"]["people"]))}
    out = dict(shots=[v["shot"] for v in views], local=local(given["local"]))
    rows, out["block_seconds"] = hosted.run("kick3d-body", {"views": given["local"]})
    out["block"] = rows[0]["body"]
    rows, out["whole_seconds"] = hosted.run("kick3d-views-to-body", {"image": [hosted.image(v["path"]) for v in views], "kicker_box": [v["box"] for v in views],
                                                                     "camera": [dict(shot=v["shot"], camera=v["camera"], score=v["score"], size=v["size"]) for v in views]})
    out["whole"] = rows[0]["body"]
    out["whole_again_local"] = local([dict(shot=v["shot"], camera=v["camera"], score=v["score"], people=[dict(p, xy=(np.array(p["xy"]) * k(v)).tolist()) for p in r["people"]]) for v, r in zip(views, rows)])
    kept.write_text(json.dumps(out))


def apart(a, b):
    """cm, over the 12 body joints both have"""
    if not a["joints"] or not b["joints"]:
        return None
    e = [100 * np.linalg.norm(np.array(p) - q) for p, q in zip(a["joints"][5:], b["joints"][5:]) if p and q]
    return float(np.median(e)), float(max(e))


def table():
    print("| Clip | views | local verdict | block on the same joints | block s | pictures to body, hosted: verdict | joints from local, cm (middle, worst) | same as body3d here on its own joints | s, all views |\n" + "|---" * 9 + "|")
    for clip in clips.NAME:
        d = json.loads((STORE / (clip + ".json")).read_text())
        e = apart(d["local"], d["whole"])
        print("| %s | %d | %s | %s | %.1f | %s | %s | %s | %.1f |" % (clips.NAME[clip], len(d["shots"]), d["local"]["verdict"], "identical" if d["block"] == d["local"] else "differs", d["block_seconds"], d["whole"]["verdict"],
                                                                 "%.1f, %.1f" % e if e else "-", "identical" if d["whole"] == d["whole_again_local"] else "differs", d["whole_seconds"]))
        if d["local"]["verdict"] != "good":
            print("     why:", d["local"]["why"], file=sys.stderr)


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] != ["table"]:
        for c in clips.NAME:
            try:
                ask(c)
            except (RuntimeError, OSError) as error:
                print("failed", c, str(error)[:1200], flush=True)
    table()
