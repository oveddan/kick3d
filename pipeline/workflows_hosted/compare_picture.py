"""kick3d-picture (hosted) against the local chain with --pose ours, on every stored contact picture.
    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/compare_picture.py [ask | table]"""
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import clips
import hosted
import joints

STORE = clips.OUT / "picture"


def plain(p):
    return dict(p, xy=np.round(p["xy"], 1).tolist(), conf=np.round(p["conf"], 3).tolist(), rank=None)


def ask(v):
    kept = STORE / ("%s_%d.json" % (v["clip"], v["shot"]))
    if kept.is_file():
        return
    t = time.time()
    here = joints.look(cv2.imread(str(v["path"])), v["box"], joints.ask_ours, joints.SCORE_OURS)
    local_seconds = time.time() - t
    rows, seconds = hosted.run("kick3d-picture", {"image": [hosted.image(v["path"])], "kicker_box": [v["box"]]})
    (STORE / ("%s_%d.jpg" % (v["clip"], v["shot"]))).write_bytes(base64.b64decode(rows[0].pop("picture")["value"]))
    kept.write_text(json.dumps(dict(clip=v["clip"], shot=v["shot"], frame=v["frame"], box=v["box"], size=v["size"], has_camera=v["camera"] is not None, local=[plain(p) for p in here["people"]], local_seconds=round(local_seconds, 2),
                                    hosted=rows[0], hosted_seconds=round(seconds, 2))))
    print(v["clip"], v["shot"], len(here["people"]), len(rows[0]["people"]), rows[0]["ball"].get("found_by"), round(seconds, 1), flush=True)


def apart(a, b, height):
    """Joint by joint, % of his height: the 12 body joints (no face)."""
    return 100 * np.linalg.norm(np.array(a["xy"])[5:] - np.array(b["xy"])[5:], axis=1) / height


def local_ball(clip, shot):
    """The ball the live ball step used at contact in this view, by who found it: {detector: xy, sam3: xy} in 1920x1080 pixels."""
    out = {}
    for line in (clips.ROOT / "live/out/ball-finder/results.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["clip"] == clip and x["kind"] in ("detector", "sam3", "both"):
            for v in x["event"]["views"]:
                if v["shot"] == shot and v["xy"]:
                    out.setdefault(x["kind"], v["xy"])
    return out


def table():
    rows = [json.loads(p.read_text()) for p in sorted(STORE.glob("*_*.json"))]
    every, lines = [], []
    for r in sorted(rows, key=lambda r: (list(clips.NAME).index(r["clip"]), r["shot"])):
        here, there, height = r["local"], r["hosted"]["people"], 1.8 * r["hosted"]["pixels_per_metre"]
        d = dict(clip=r["clip"], shot=r["shot"], camera=r["has_camera"], seconds=r["hosted_seconds"], local_seconds=r["local_seconds"], height=height, by=r["hosted"]["ball"].get("found_by"), asked_sam3=r["hosted"]["asked_sam3"])
        if here and there:
            e = apart(here[0], there[0], height)
            flip = lambda k: dict(here[0], xy=[here[0]["xy"][j] for j in k])      # noqa: E731
            legs = [*range(11), 12, 11, 14, 13, 16, 15]
            arms = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, *range(11, 17)]
            names = {"same": e, "legs": apart(flip(legs), there[0], height), "arms": apart(flip(arms), there[0], height), "both": apart(flip([arms[j] if j < 11 else legs[j] for j in range(17)]), there[0], height)}
            best = min(names, key=lambda n: names[n].mean() + (n != "same") * 1)
            centre = 100 * np.linalg.norm(np.median(np.array(here[0]["xy"])[5:], 0) - np.median(np.array(there[0]["xy"])[5:], 0)) / height
            d.update(same_man=bool(centre < 25), turn=(here[0]["turn"], there[0]["turn"]), pct=float(np.median(e)), worst=float(e.max()), px=float(np.median(e)) * height / 100, naming=best,
                     renamed_pct=float(np.median(names[best])), over10=int((names[best] > 10).sum()), nearest=min(float(np.median(apart(here[0], p, height))) for p in there))
        k = 1920 / r["size"][0]
        ball = local_ball(r["clip"], r["shot"])
        if ball:
            xy = ball.get("detector") or ball.get("sam3") or ball["both"]
            d.update(ball_local=xy, ball_apart=float(np.linalg.norm(np.array(r["hosted"]["ball"]["centre"]) * k - xy)) if r["hosted"]["ball"] else None, ball_cm=None)
            if d["ball_apart"] is not None:
                d["ball_cm"] = 100 * d["ball_apart"] / (r["hosted"]["pixels_per_metre"] * k)
        every.append(d)
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in d.items() if k not in ("ball_local",)})
    (clips.OUT / "picture.json").write_text(json.dumps(every))
    for clip in clips.NAME:
        m = [d for d in every if d["clip"] == clip]
        s = [d for d in m if d.get("same_man")]
        b = [d for d in m if "ball_local" in d]
        near = [d for d in b if d["ball_apart"] is not None and d["ball_cm"] < 15]
        lines.append("| %s | %d | %d | %d | %.1f px, %.1f%% | %d | %d of %d | %s | %d, %d, %d | %.1f (%.1f to %.1f) | %.1f |" % (
            clips.NAME[clip], len(m), len(s), sum(d["turn"][0] == d["turn"][1] for d in s), np.median([d["px"] for d in s]), np.median([d["pct"] for d in s]), sum(d["naming"] != "same" for d in s),
            len(near), len(b), "%.1f px, %.1f cm" % (np.median([d["ball_apart"] for d in near]), np.median([d["ball_cm"] for d in near])) if near else "-",
            sum(d["by"] == "detector" for d in m), sum(d["by"] == "sam3" for d in m), sum(d["by"] is None for d in m), np.median([d["seconds"] for d in m]), min(d["seconds"] for d in m), max(d["seconds"] for d in m), np.median([d["local_seconds"] for d in m])))
    head = "| Clip | pictures | same kicker | same turn chosen | joints apart, middle | left/right named differently | ball at the same place | ball apart, middle | ball by detector, SAM 3, none | hosted s, middle (range) | local s |"
    print(head + "\n" + "|---" * 11 + "|\n" + "\n".join(lines))


def main():
    if sys.argv[1:] == ["table"]:
        return table()
    STORE.mkdir(parents=True, exist_ok=True)
    todo = [v for c in clips.NAME for v in clips.views(c)]
    print(len(todo), "pictures")
    ask(todo[0])
    with ThreadPoolExecutor(3) as pool:
        for job in [pool.submit(ask, v) for v in todo[1:]]:
            try:
                job.result()
            except (RuntimeError, OSError, joints.PoseError) as error:
                print("failed:", str(error)[:600], flush=True)


if __name__ == "__main__":
    main()
