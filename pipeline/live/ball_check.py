#!/usr/bin/env python3
"""Scores pipeline/live/ball.py on clips with something to compare to, and draws what it found. Writes only to pipeline/live/out/ball-check/.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python pipeline/live/ball_check.py [yamal] [pulisic] [seriea] [--fresh]

yamal, seriea   stored runs of the chain, as they are.
pulisic         the chain never got two cameras on this clip, so the cameras are those of experiments/ball/ball_track/cameras.json and the ankles those of scene/kick.json
                (marked by hand, without the ball). This tests finding and placing the ball, not the chain. Truth: experiments/ball/ball_track/ball.json.
SAM 3's answers are kept in ball-check/cache; --fresh asks again, for the wall time."""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ball  # noqa: E402

OUT = HERE / "out" / "ball-check"
RUNS = {"yamal": "timing-1223-2058", "seriea": "seriea_seq"}
PULISIC = {"live": 273, "side": 3206, "front": 2664, "low": 3654}
SHOTS = {n: v for n, v in enumerate(PULISIC)}


def pack(c):
    return list(c["position"]) + list(np.ravel(c["rotation"])) + [c["focal"], c["k1"]]


def pulisic():
    """The same input `stored` gives, from the hand-checked cameras."""
    from finish import stored_video
    cams = json.loads((ROOT.parent / "experiments/ball/ball_track" / "cameras.json").read_text())["views"]
    maps = json.loads((ROOT.parent / "experiments/ball/ball_track" / "time_maps.json").read_text())
    frames = {f["offset"]: f["joints"] for f in json.loads((ROOT.parent / "scene" / "kick.json").read_text())["frames"]}
    offsets = list(range(-ball.BEFORE - 2, ball.AFTER + 3))
    names = ["left_ankle", "right_ankle"]       # kicking, trailing: the names do not matter here
    joints = [[(frames[k].get(j) or {}).get("xyz") for j in ("kick_ank", "trail_ank")] for k in offsets]
    rows, views = [], []
    for n, v in SHOTS.items():
        at = {t: int(k) for k, t in maps[v].items()}
        use = [at[t] if t in at and cams[v].get(str(at[t]), {}).get("ok") else None for t in offsets]
        rows.append(dict(shot=n, used=True, contact=PULISIC[v], shift=0.0, speed=1.0, repeated=1, frames=[None if k is None else PULISIC[v] + k for k in use],
                         cameras=[None if k is None else pack(cams[v][str(k)]["camera"]) for k in use]))
        if cams[v]["0"]["ok"]:
            views.append(dict(shot=n, frame=PULISIC[v], camera=cams[v]["0"]["camera"], score=0.8))
    seq = dict(names=names, times=[k / 60 for k in offsets], joints=joints, kicking_foot="left_ankle", views=rows)
    v = stored_video(ROOT.parent / "video" / "pulisic-bicycle-kick.mp4")
    return dict(grab=v.grab, contact_views=views, body=None, seq=seq, fps=60.0)


def draw(name, given, r, shots, instants=(0, 3, 6, 9)):
    """One row per view: the ball placed in 3D (yellow ring, its true size) and the flight fitted (pink dots, one per picture), on the pictures;
    green cross: what was measured in that picture."""
    looks = ball.looks(given["contact_views"], given["seq"], given["fps"])
    rows = []
    for shot in shots:
        mine = {k["n"]: k for k in looks if k["shot"] == shot}
        table = next(v for v in r["views"] if v["shot"] == shot)
        seen = {f["frame"]: f["xy"] for f in table["flight"]}
        if table["xy"]:
            seen[table["frame"]] = table["xy"]
        chosen = [mine[min(mine, key=lambda m: abs(m - n))] for n in instants]
        pictures, tiles = given["grab"]([k["frame"] for k in chosen]), []
        for k in chosen:
            im, V = cv2.resize(pictures[k["frame"]], (1920, 1080)), k["view"]
            X = np.array(r["contact"]["position"])
            V.scale(X)
            half = V.ppm * 2.6
            c = V.px(X + [0, 0, 0.6])
            grow = 480 / (2 * half)
            M = np.float32([[grow, 0, 240 - grow * c[0]], [0, grow, 240 - grow * c[1]]])
            tile = cv2.warpAffine(im, M, (480, 480), flags=cv2.INTER_CUBIC)

            def at(p):
                return tuple(int(round(8 * a)) for a in M @ [p[0], p[1], 1.0])
            fly = r["launch"]
            if fly:
                for n in range(1, ball.AFTER + 1):
                    cv2.circle(tile, at(V.px(ball.path(np.array(fly["start"]), np.array(fly["velocity"]), n / given["fps"]))), 16, (200, 60, 255), -1, cv2.LINE_AA, 3)
            here = X if k["n"] <= 0 else ball.path(np.array(fly["start"]), np.array(fly["velocity"]), k["t"]) if fly else None
            if here is not None:
                cv2.circle(tile, at(V.px(here)), int(8 * grow * ball.BALL / 2 * V.ppm), (0, 230, 255), 2, cv2.LINE_AA, 3)
            if k["frame"] in seen:
                x, y = (a // 8 for a in at(seen[k["frame"]]))
                cv2.drawMarker(tile, (x, y), (60, 255, 60), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            cv2.putText(tile, "shot %d frame %d  %+.3f s" % (shot, k["frame"], k["t"]), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(OUT / ("%s.jpg" % name)), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def say(name, r):
    print("\n%s: %s, %d calls, %.1f s %s" % (name, r["verdict"], r["calls"], r["seconds"], r.get("spent")))
    for w in r["why"]:
        print("   ", w)
    print("  contact", json.dumps(r["contact"]))
    print("  launch ", json.dumps(r["launch"]))
    for v in r["views"]:
        print("  shot %s: at contact %s, miss %s px %s cm; in flight %d pictures (%d streaks), miss %s cm" % (
            v["shot"], "found" if v["at_contact"] else "no (%s)" % v["why"], v["miss_px"], v["miss_cm"], v["pictures_in_flight"], v["streaks"], v["flight_miss_cm"]))


def main():
    """The tables of ball.md come from here."""
    fresh = "--fresh" in sys.argv
    which = [a for a in sys.argv[1:] if not a.startswith("-")] or ["yamal", "pulisic"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name in which:
        given = pulisic() if name == "pulisic" else ball.stored(HERE / "out" / RUNS[name])
        r = ball.place(**given, cache=OUT / ("cache" if not fresh else "cache_%d" % time.time()))
        (OUT / (name + ".json")).write_text(json.dumps({"step": "ball", **r}) + "\n")
        say(name, r)
        if name == "yamal":
            truth = {i: s.get("contact_frame") for i, s in enumerate(json.loads((ROOT.parent / "experiments/fresh" / "7fq5" / "truth" / "7fq5-PfVlCg.json").read_text())["shots"])}
            print("  frame used as contact, minus the hand-marked one:", {v["shot"]: v["frame"] - truth[v["shot"]] for v in r["views"]})
        if name == "pulisic" and r["contact"]:
            track = {f["offset"]: f for f in json.loads((ROOT.parent / "experiments/ball/ball_track" / "ball.json").read_text())["frames"]}
            print("  from the colour track at contact: %.1f cm" % (100 * np.linalg.norm(np.array(r["contact"]["position"]) - track[0]["xyz"])))
            v = (np.array(track[3]["xyz"]) - track[1]["xyz"]) * 30 + [0, 0, 9.81 * 2 / 60]
            print("  track's launch: %.1f m/s just after, velocity at contact %s" % (track[1]["speed"], np.round(v, 1)))
            if r["launch"]:
                w = np.array(r["launch"]["velocity"])
                print("  direction off by %.1f degrees; points off the track, cm:" % np.degrees(np.arccos(w @ v / np.linalg.norm(w) / np.linalg.norm(v))),
                      [round(100 * float(np.linalg.norm(np.array(p["position"]) - track[p["n"]]["xyz"]))) for p in r["track"]])
        if r["contact"]:
            draw(name, given, r, [v["shot"] for v in r["views"] if v["at_contact"] or v["pictures_in_flight"]])


if __name__ == "__main__":
    main()
