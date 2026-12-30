"""Which pictures to use, saved as full frames in work/frames. No network.
    pipeline/workflow/.venv/bin/python -B training/ball_detector/pick.py"""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; F = HERE / "work/frames"; F.mkdir(parents=True, exist_ok=True)
load = lambda p: json.loads((ROOT / p).read_text())
CLIPS = ("seriea", "yfb", "rnvd", "pfof", "ronaldo"); REAL = np.arange(-0.30, 0.401, 0.035); EARLY = (-1.7, -1.4, -1.2, -1.0, -0.8, -0.6, -0.5, -0.4)      # seconds from contact
S = load("training/labels/shots.json"); P = load("training/labels/pictures.json")["pictures"]; T = load("training/labels/work/tracks.json")


def held_out():
    """{video: frames that must not be used}: training/pose_finetunes/v5/build.py's list."""
    V = {k: v["video"] for k, v in S["clips"].items()}; h = {v: set() for v in V.values()}
    h[V["ronaldo"]] |= {int(f) for f in load("training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]} | {int(f) for f in load("training/dataset/ronaldo_test/marks_frame.json")["frames"]}
    for p in P:
        if p["split"] == "test": h[p["video"]].add(p["frame"])
    return h


def main():
    held, rows, slow = held_out(), [], {p["shot"]: p["slow"] for p in P}
    for s in S["shots"]:
        if s["clip"] not in CLIPS or s["id"] == "ronaldo_side_slow": continue
        c = S["clips"][s["clip"]]; z = slow.get(s["id"], 1.0) * c["fps"]; a, b = s["range"]; got = set()
        for t in list(EARLY) + list(REAL):
            f = s["contact"] + int(round(t * z))
            if a + 2 <= f <= b - 2 and f not in got and not any(abs(f - h) <= 2 for h in held[c["video"]]): got.add(f); rows.append(dict(id="%s_%05d" % (s["id"], f), clip=s["clip"], shot=s["id"], video=c["video"], frame=f, t=round((f - s["contact"]) / z, 4), contact=s["contact"], box=s["box"]))
    # pictures that may show no ball: evenly from the parts of the clips outside the kick shots
    for clip in CLIPS:
        c = S["clips"][clip]; n = int(cv2.VideoCapture(str(ROOT / c["video"])).get(7)); inside = [s["range"] for s in S["shots"] if s["clip"] == clip]
        out = [f for f in range(10, n - 10) if not any(a - 3 <= f <= b + 3 for a, b in inside) and not any(abs(f - h) <= 2 for h in held[c["video"]])]
        print(clip, n, "outside", len(out)); k = min(50, len(out) // 12)
        for f in [out[i] for i in np.linspace(0, len(out) - 1, k).astype(int)] if k else []: rows.append(dict(id="%s_out_%05d" % (clip, f), clip=clip, shot=clip + "_out", video=c["video"], frame=f, t=None))
    for v in {r["video"] for r in rows}:
        want = {r["frame"]: r for r in rows if r["video"] == v}; cap = cv2.VideoCapture(str(ROOT / v))
        for f in range(max(want) + 1):
            if not cap.grab(): break
            if f in want:
                im = cap.retrieve()[1]; want[f]["size"] = [im.shape[1], im.shape[0]]; cv2.imwrite(str(F / (want[f]["id"] + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    rows = [r for r in rows if "size" in r]; (HERE / "work/picked.json").write_text(json.dumps(rows)); return rows


if __name__ == "__main__":
    import collections
    r = main(); print(len(r), collections.Counter((x["clip"], x["t"] is None) for x in r), {tuple(x["size"]) for x in r})
