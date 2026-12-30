"""Choose the frames: half a second of real time either side of the ball strike, in each of the five shots with a solved camera. Offline.

    uv run -q python pipeline/ronaldo/auto/speed.py     # first, once: each shot's clock from the ball's flight -> speed.json
    uv run -q python pipeline/ronaldo/auto/plan.py      # plan.json, frames_used.json, plan_<shot>.jpg

plan.json: per shot the clock (real seconds from contact = (frame - contact_frame) * rate / 25), and per frame its time, camera verdict and
search region. The region is where the segmentation model will look, not a choice of player: a square centred on his marked hip at contact,
carried to the other frames with the camera's turn and zoom only, and big enough for him to run and fall inside it.
"""
import argparse
import json
import sys

import cv2

import lib as L

SIDE = {"live": 640, "high_wide": 640, "behind": 640, "side_slow": 1080, "pitch_level": 640}   # px; he is 140-200 px tall, about 400 in side_slow
LAST = {"side_slow": (2727, "from 2728 he is cut off by the bottom of the picture and the camera solve fails"),
        "pitch_level": (3195, "no camera was solved after 3195")}
CONF = {"live": "assumed: live play is real time (gravity cannot confirm it: it trades off with the ball's swerve)"}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--half", type=float, default=0.5, help="seconds of real time before and after contact")
    a.add_argument("--max", type=int, default=220, help="most pictures in all; the slow shots are thinned evenly to meet it")
    a = a.parse_args()
    speed, cams, marks = L.load(L.HERE / "speed.json"), L.cameras(), L.marks()
    clock, free = speed["adopted"], speed["free_fit"]
    checks = {k: v for k, v in speed["checks"].items() if k not in ("live_rate_free", "no_swerve")}
    frames = {}
    for s in L.SHOTS:
        t = lambda f: (f - clock["contact_frame"][s]) * clock["rate"][s] / 25   # noqa: E731,B023
        frames[s] = [f for f in range(marks[s][0] - 200, marks[s][0] + 200) if abs(t(f)) <= a.half and f <= LAST.get(s, (9e9,))[0]]
    slow = [s for s in L.SHOTS if clock["rate"][s] < 0.9]
    room = a.max - sum(len(frames[s]) for s in L.SHOTS if s not in slow)
    total = sum(len(frames[s]) for s in slow)
    if total > room:      # thin evenly, always keeping the contact frame (it holds the seed)
        for s in slow:
            n, c = int(len(frames[s]) * room / total), marks[s][0]
            i0, step = frames[s].index(c), len(frames[s]) / n
            keep = {i0 + round(k * step) for k in range(-n, n + 1)}
            frames[s] = [f for i, f in enumerate(frames[s]) if i in keep]
    out = {"note": __doc__.split("\n")[0], "video": str(L.VIDEO.relative_to(L.ROOT.parent)), "half_window_s": a.half, "shots": {}, "frames": []}
    vid = L.Video()
    for s in L.SHOTS:
        c, hip = marks[s]; rate, cf = clock["rate"][s], clock["contact_frame"][s]
        alt = {k: round(v["contact_frame"][s], 2) for k, v in checks.items() if s in v["contact_frame"]}
        rates = [v["rate"][s] for v in checks.values() if s in v["rate"]]
        verdicts = {}
        side, tiles = SIDE[s], []
        for f in frames[s]:
            e = cams[s].get(f, {}); v = e.get("verdict", "none"); verdicts[v] = verdicts.get(v, 0) + 1
            p = L.carry(cams[s][c]["camera"], e.get("camera"), hip)[0]
            box = L.square(*p, side)
            out["frames"].append({"id": f"{s}_{f}", "shot": s, "frame": f, "offset": f - c, "t": round((f - cf) * rate / 25, 4), "camera_verdict": v, "region": box})
            im = vid.get(f)[box[1]:box[3], box[0]:box[2]]
            im = cv2.resize(im, (240, 240), interpolation=cv2.INTER_AREA)
            if f == c:
                q = ((hip - box[:2]) * 240 / side).astype(int); cv2.circle(im, tuple(int(x) for x in q), 5, (0, 0, 255), 2)
            L.label(im, f"{f}  {out['frames'][-1]['t']:+.3f}s"); L.label(im, v, 232, (255, 255, 255)); tiles.append(im)
        L.sheet(tiles, L.HERE / f"plan_{s}.jpg", 9)
        out["shots"][s] = {"contact_frame_by_eye": c, "seed_px": hip.tolist(), "contact_frame": cf, "contact_frame_sd": clock["contact_sd"][s],
                           "contact_frame_in_other_fits": alt, "rate": round(rate, 4), "rate_free_fit": free["rate"][s], "rate_free_fit_sd": free["rate_sd"].get(s),
                           "rate_range_in_other_fits": [min(rates), max(rates)], "confidence": CONF.get(s, "high: measured from the ball against live"),
                           "ball_error_px": clock["median_px"][s], "region_side": side, "n": len(frames[s]), "first": frames[s][0], "last": frames[s][-1],
                           "camera_verdicts": verdicts, **({"cut_short": LAST[s][1]} if s in LAST else {})}
        d = out["shots"][s]
        print(f"{s:12s} {d['first']}-{d['last']}  n={d['n']:3d}  rate {rate:.3f} (free fit {d['rate_free_fit']}, others {min(rates)}-{max(rates)})  contact {cf} sd {d['contact_frame_sd']} "
              f"(others {min(alt.values())}-{max(alt.values())})  t {out['frames'][-len(tiles)]['t']:+.2f}..{out['frames'][-1]['t']:+.2f}  cameras {verdicts}")
    n = len(out["frames"])
    # overlap with the held-out test set: only its picture list (shot and frame) is read, never its joints
    name = {"live": "live", "high_wide": "highwide", "behind": "behind", "side_slow": "side", "pitch_level": "pitch"}
    test = {(i["shot"], i["video_frame"]) for i in L.load(L.ROOT.parent / "training/dataset/ronaldo_test/test/_annotations.coco.json")["images"]}
    both = [e["id"] for e in out["frames"] if (name[e["shot"]], e["frame"]) in test]
    (L.HERE / "plan.json").write_text(json.dumps(out, indent=1))
    (L.HERE / "frames_used.json").write_text(json.dumps({"n": n, "frames": {s: frames[s] for s in L.SHOTS}, "test_set_pictures": len(test),
                                                         "overlap_count": len(both), "overlap": both, "test_labels_used": False}, indent=1))
    print(f"{n} pictures; body model at $0.02 each: ${n * 0.02:.2f}; {len(both)} of the {len(test)} test-set pictures are among them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
