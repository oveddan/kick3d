"""uv run -q --with numpy --with opencv-python-headless python v2/make_overlay_data.py

Cuts the pictures for the page's video panel and writes their times and cameras. Needs the two videos in video/ (they are not in git).
  v2/frames/<clip>/<view>/<frame>.jpg   the video pictures, 1280 px wide; footage, stays local (*.jpg is ignored by git)
  v2/overlay.json                       per clip and view: frame numbers, times, cameras, camera verdicts; no footage
  v2/projection_fixture.json            joints projected by the project's own Python function, for v2/test.mjs
--data-only writes the two JSON files without cutting pictures.

Times. Pulisic: the camera file's real_offset, in 1/60 s from contact, because the in-goal replay is slowed and three replays repeat or skip pictures.
It is rounded to a whole frame when within 0.15 of one: the bodies were fitted with those pictures as the same moment. The unrounded time is kept in
"clock", so that the page can say how far off a picture really is. Repeated pictures are left out.
Ronaldo: seconds from contact = (frame - contact frame) * rate / 25, with each shot's contact frame and rate from ronaldo/auto/plan.json.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baseline/sam3d"))
from common import project  # noqa: E402

VIDEO = {"pulisic": "video/pulisic-bicycle-kick.mp4", "ronaldo": "video/Nt8198a0acA/source.f616.mp4"}
VIEWS = {"pulisic": ["live", "side", "front", "low", "goal"], "ronaldo": ["live", "high_wide", "behind", "side_slow", "pitch_level"]}
SIZE = (1920, 1080)   # of the video, and of the pixels the cameras are given in
WIDTH, QUALITY = 1280, 80


def load(path):
    return json.loads((ROOT / path).read_text())


def pulisic_entries(lo, hi):
    """{view: [(frame, time, camera, verdict, unrounded time)]}, only pictures inside the bodies' time range."""
    out = {}
    for view in VIEWS["pulisic"]:
        rows, last = [], -1e9
        for e in sorted(load_views("ball/cameras.json")[view].values(), key=lambda e: e["frame"]):
            t = e["real_offset"]
            t = float(round(t)) if abs(t - round(t)) <= 0.15 else t
            if e["repeat"] or t <= last or not lo <= t <= hi:
                continue
            last = t
            rows.append((e["frame"], round(t, 2), e["camera"], e["verdict"], round(e["real_offset"], 4)))
        out[view] = rows
    return out


def load_views(path):
    return load(path)["views"]


def ronaldo_entries(lo, hi):
    plan, cams, out = load("ronaldo/auto/plan.json"), load_views("ronaldo/cam2/cameras_v2.json"), {}
    planned = {(f["shot"], f["frame"]): f["t"] for f in plan["frames"]}   # leaves out the end of the slow side shot, where he drops out of the picture
    for view in VIEWS["ronaldo"]:
        clock, rows = plan["shots"][view], []
        for e in sorted(cams[view]["frames"].values(), key=lambda e: e["frame"]):
            t = (e["frame"] - clock["contact_frame"]) * clock["rate"] / 25
            if (view, e["frame"]) not in planned or not lo <= t <= hi:
                continue
            if abs(t - planned[view, e["frame"]]) >= 1e-3:
                sys.exit(f"{view} {e['frame']}: time differs from the plan")
            rows.append((e["frame"], round(t, 5), e["camera"], e["verdict"], round(t, 5)))
        out[view] = rows
    return out


def check_camera(cam, where):
    """The page knows position, rotation, focal and k1, and takes the middle of the picture as the lens axis. Stop if a camera needs more."""
    extra = set(cam) - {"position", "rotation", "focal", "k1", "k2", "kd", "size"}   # kd: k1 again, in other units
    if extra:
        sys.exit(f"{where}: the page does not know {sorted(extra)}. If this is a principal point, pack it and use it in project() in v2/motion.js.")
    if tuple(cam["size"]) != SIZE or cam.get("k2"):
        sys.exit(f"{where}: expected a {SIZE[0]} x {SIZE[1]} picture and no k2, got size {cam['size']}, k2 {cam.get('k2')}")
    axis = project(cam, np.array(cam["position"]) + np.array(cam["rotation"])[2])   # a point straight ahead
    if axis is None or np.abs(axis - np.array(SIZE) / 2).max() > 0.01:   # 0.01: the stored rotations are rounded
        sys.exit(f"{where}: the lens axis falls at {axis}, not in the middle of the picture, which v2/motion.js assumes")


def check_pictures(clip, view, rows):
    """How many of the pictures are here; each one must be WIDTH wide and have the shape overlay.json gives."""
    n = 0
    for r in rows:
        path = HERE / "frames" / clip / view / f"{r[0]}.jpg"
        if path.exists():
            im = cv2.imread(str(path))
            got = None if im is None else (im.shape[1], im.shape[0])
            if got != (WIDTH, WIDTH * SIZE[1] // SIZE[0]):
                sys.exit(f"{path}: size {got} does not match {WIDTH} x {WIDTH * SIZE[1] // SIZE[0]}. Cut the pictures again.")
            n += 1
    return n


def pack(rows, where):
    """One row of 14 numbers per camera: position (3), rotation (9), focal, k1."""
    for r in rows:
        check_camera(r[2], f"{where} frame {r[0]}")
    clock = [r[4] for r in rows]
    return {"size": list(SIZE), **({"clock": clock} if clock != [r[1] for r in rows] else {}), "frame": [r[0] for r in rows], "t": [r[1] for r in rows], "verdict": [r[3] for r in rows],
            "camera": [[round(v, 5) for v in c["position"]] + [round(v, 9) for row in c["rotation"] for v in row]
                       + [round(c["focal"], 4), round(c["k1"], 7)] for _, _, c, _, _ in rows]}


def body_at(track, t):
    x = np.array(track["xyz"])
    return np.array([[np.interp(t, track["t"], x[:, j, k]) for k in range(3)] for j in range(x.shape[1])])


def fixture(entries, tracks):
    cases = []
    for clip, views in entries.items():
        for view, rows in views.items():
            for frame, t, cam, _, _ in rows[::max(1, len(rows) // 6)]:
                for name, track in tracks[clip].items():
                    if track["t"][0] <= t <= track["t"][-1]:
                        body = body_at(track, t)
                        uv = {j: project(cam, body[j]) for j in (0, 6, 9, 15)}   # head, left wrist, right hip, right toe
                        cases.append({"clip": clip, "view": view, "frame": frame, "body": name,
                                      "uv": {j: None if p is None else [round(float(v), 4) for v in p] for j, p in uv.items()}})
    return cases


def cut(clip, views):
    want = {}
    for view, rows in views.items():
        folder = HERE / "frames" / clip / view
        shutil.rmtree(folder, ignore_errors=True)   # this script's own output, made again below
        folder.mkdir(parents=True)
        for r in rows:
            want.setdefault(r[0], []).append(folder / f"{r[0]}.jpg")
    cap, last = cv2.VideoCapture(str(ROOT / VIDEO[clip])), max(want)
    for n in range(last + 1):   # in order from the start: jumping can land on the wrong frame
        if not cap.grab():
            sys.exit(f"{VIDEO[clip]} ended at frame {n}, before {last}")
        if n in want:
            ok, im = cap.retrieve()
            if not ok or im.shape[:2] != SIZE[::-1]:
                sys.exit(f"{VIDEO[clip]} frame {n}: could not be read as a {SIZE[0]} x {SIZE[1]} picture")
            im = cv2.resize(im, (WIDTH, round(im.shape[0] * WIDTH / im.shape[1])), interpolation=cv2.INTER_AREA)
            for path in want[n]:
                written = cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
                if not written:
                    sys.exit(f"could not write {path}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-only", action="store_true")
    a = a.parse_args()
    P, R = load("v2/pulisic.json"), load("v2/ronaldo.json")
    entries = {"pulisic": pulisic_entries(P["hand"]["t"][0], P["hand"]["t"][-1]), "ronaldo": ronaldo_entries(R["auto"]["t"][0], R["auto"]["t"][-1])}
    out = {clip: {view: pack(rows, f"{clip} {view}") for view, rows in views.items()} for clip, views in entries.items()}   # checks the cameras, before anything is written
    if not a.data_only:
        for clip in entries:
            if not (ROOT / VIDEO[clip]).exists():
                sys.exit(f"{VIDEO[clip]} is not here. Nothing was written.")
        for clip, views in entries.items():
            cut(clip, views)
    here = {(clip, view): check_pictures(clip, view, rows) for clip, views in entries.items() for view, rows in views.items()}
    (HERE / "overlay.json").write_text(json.dumps(out, separators=(",", ":")))
    cases = fixture(entries, {"pulisic": {"hand": P["hand"], "auto": P["auto"]}, "ronaldo": {"auto": R["auto"]}})
    (HERE / "projection_fixture.json").write_text(json.dumps(cases, separators=(",", ":")))
    for clip, views in entries.items():
        for view, rows in views.items():
            files = list((HERE / "frames" / clip / view).glob("*.jpg"))
            v = [r[3] for r in rows]
            print(f"{clip:8} {view:12} {len(rows):4} frames ({here[clip, view]} pictures here), t {rows[0][1]} to {rows[-1][1]}, "
                  f"{sum(f.stat().st_size for f in files) / 1e6:.1f} MB, " + ", ".join(f"{v.count(k)} {k}" for k in sorted(set(v))))


if __name__ == "__main__":
    main()
