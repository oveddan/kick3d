"""Score both methods against the hand frames; write results.json and figs/<shot>.jpg where an answer is off by 1-3 frames.

    uv run python experiments/contact/contact_frame/score.py
"""
import json
import sys

sys.dont_write_bytecode = True
import cv2
import numpy as np

from common import FIGS, FINE_HALF, HERE, WORK, read_frames, shots, slug

FPS = {"pulisic-bicycle-kick": 60.0, "Nt8198a0acA": 25.0}


def status(version, shot, r):
    """A run with no answer from the model (call failed or refused) is not a miss by it. method_a.py records the status;
    outputs saved before it did are judged by whether the fine step left a cached answer."""
    failed = r.get("status") == "failed" if "status" in r else not list(
        (WORK / "answers").glob("%s_%s_fine_*_run%d.json" % (version, slug(shot), r["run"])))
    return ("not run (call failed or refused)" if failed
            else "answered" if r["frame"] is not None else "model said no contact")


def breakdown(runs, hand_key="window_has_contact"):
    """Which step failed, over the runs that were made."""
    def count(has, said):
        return [x for x in runs if x[hand_key] is has and (x["frame"] is not None) is said]
    return {"runs": len(runs),
            "coarse_wrong_window_misses_contact": {"total": len(count(False, True)) + len(count(False, False)),
                                                   "fine_said_no_contact": len(count(False, False)),
                                                   "fine_gave_a_frame": len(count(False, True))},
            "window_had_contact_fine_said_no_contact": len(count(True, False)),
            "window_had_contact_fine_answered": {"total": len(count(True, True)),
                                                 "within_target": sum(x["within_target"] for x in count(True, True))}}


def main():
    data = {v: json.loads((WORK / ("method_a_%s.json" % v)).read_text()) for v in ("v1", "v2")}
    b = json.loads((WORK / "method_b.json").read_text())
    rows = []
    for s in shots():
        hand, fps = s["hand"], FPS[s["video"]]
        target = 2 if s["realtime"] is False else 1
        row = {"shot": s["name"], "video": s["video"], "range": [s["start"], s["end"]], "hand": hand,
               "speed": {True: "real time", False: "slow", None: "unknown"}[s["realtime"]], "target_frames": target}

        def score(frame):
            if frame is None:
                return {"frame": None, "error_frames": None, "error_ms": None}
            e = frame - hand
            return {"frame": frame, "error_frames": e,
                    "error_ms": round(1000 * e / fps) if s["realtime"] else None, "within_target": abs(e) <= target}

        for v, d in data.items():
            runs = []
            for r in d["shots"][s["name"]]:
                run = dict(score(r["frame"]), run=r["run"], cost=r.get("cost", 0),
                           coarse_error_frames=r["coarse_frame"] - hand if r.get("coarse_frame") is not None else None)
                run["status"] = status(v, s["name"], r)
                e = run["coarse_error_frames"]   # the hand frame is inside the shot, so clipping the window cannot drop it
                run["window_has_contact"] = None if e is None else abs(e) <= FINE_HALF
                runs.append(run)
            row["A_" + v] = {"runs": runs, "cost": round(sum(x["cost"] for x in runs), 4)}
        if s["name"] in b:
            row["B"] = dict(score(b[s["name"]]["frame"]), candidates_per_frame=b[s["name"]]["candidates_per_frame"],
                            candidates_max=b[s["name"]]["candidates_max"])
        else:
            row["B"] = "not tried (white ball among white kits and lines)"
        rows.append(row)

        near = sorted({x["error_frames"] for v in data for x in row["A_" + v]["runs"]
                       if x["error_frames"] is not None and 1 <= abs(x["error_frames"]) <= 3})
        if near:
            strip(s, data, near)

    made = {v: [x for r in rows for x in r["A_" + v]["runs"] if not x["status"].startswith("not run")] for v in data}
    spent = sum(json.loads(x)["cost"] for x in (WORK / "cost.jsonl").read_text().splitlines())
    (HERE / "results.json").write_text(json.dumps(
        {"note": "The same 11 shots were used to develop and to test; v2 was made after seeing v1's results. Frames are 0-based "
                 "decode order. cost_total_usd includes retries.", "model": data["v1"]["model"], "temperature": 0,
         "prompts": data["v2"]["prompts"], "cost_total_usd": round(spent, 4),
         "breakdown": {v: breakdown(x) for v, x in made.items()}, "shots": rows}, indent=1) + "\n")
    for v in ("v1", "v2"):
        runs = [(r, x) for r in rows for x in r["A_" + v]["runs"] if not x["status"].startswith("not run")]
        got = [x for _, x in runs if x["frame"] is not None]
        print(v, "runs", len(runs), "answered", len(got), "within target", sum(x["within_target"] for x in got),
              "cost", round(sum(r["A_" + v]["cost"] for r in rows), 3))
        print(v, breakdown(made[v]))
    print("total", round(spent, 3))


def strip(s, data, near):
    """Frames hand-3 .. hand+3, cropped as the model's crop, hand and model answers marked."""
    crop = None
    for v in ("v2", "v1"):
        for r in data[v]["shots"][s["name"]]:
            if crop is None and r["frame"] is not None and abs(r["frame"] - s["hand"]) <= 3:
                crop = r["crop"]
    left, top, w, h = crop
    frames = list(range(s["hand"] - 3, s["hand"] + 4))
    pictures = read_frames(s["video"], set(frames))
    tiles = []
    for f in frames:
        t = cv2.resize(pictures[f][top:top + h, left:left + w], (480, 270), interpolation=cv2.INTER_AREA)
        label = "%d%s%s" % (f, "  HAND" if f == s["hand"] else "", "  MODEL" if f - s["hand"] in near else "")
        cv2.rectangle(t, (0, 242), (190, 270), (0, 0, 0), -1)
        cv2.putText(t, label, (5, 263), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    tiles.append(np.zeros_like(tiles[0]))
    FIGS.mkdir(exist_ok=True)
    cv2.imwrite(str(FIGS / (slug(s["name"]) + ".jpg")), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
