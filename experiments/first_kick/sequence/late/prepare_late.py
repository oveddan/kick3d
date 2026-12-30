"""Late batch (preparation only; nothing here is run against a model): the picture of each view nearest to each wanted moment after +12, its frame image, and its camera.
Wanted moments: every 3 frames from +15 to +39, then every 6 from +45 to +93 (net at +73). The clock is the live clock: experiments/ball/ball_track/cameras.json gives each view frame's
`real_offset`; the view frame whose real_offset is nearest the wanted moment (and that is not a repeated picture and whose camera passed the paint check) is used.
Writes experiments/first_kick/sequence/late/moments.json, late/cameras_late.json and late/frames/<view>_<moment>.png. Reads experiments/ball/ball_track/cameras.json, video; touches nothing else.
  uv run -q python experiments/first_kick/sequence/late/prepare_late.py"""
import json, sys
from pathlib import Path
import cv2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from seqcommon import CONTACT, VIDEO
WANTED = tuple(list(range(15, 40, 3)) + list(range(45, 94, 6))); VIEWS4 = ("live", "side", "front", "low")


def main():
    cams = json.load(open(HERE.parents[3] / "experiments/ball/ball_track/cameras.json"))["views"]; mom = {}; out = {"note": "late cameras, copied from experiments/ball/ball_track/cameras.json (same method as experiments/first_kick/sequence/cameras.py); keys are the wanted moments", "views": {}}
    for v in VIEWS4:
        rows = {int(k): r for k, r in cams[v].items()}; mom[v] = {}; out["views"][v] = {}
        for w in WANTED:
            cand = [(abs(r["real_offset"] - w), k) for k, r in rows.items() if r["ok"] and not r.get("repeat") and r.get("real_offset") is not None and k > 8]
            d, k = min(cand); r = rows[k]
            if d > 1.0: continue
            mom[v][w] = dict(view_frame_offset=k, video_frame=CONTACT[v] + k, real_offset=r["real_offset"], flag=r.get("flag", ""))
            out["views"][v][str(w)] = dict(offset=w, real_offset=r["real_offset"], frame=CONTACT[v] + k, camera=r["camera"], registration_rms_px=r["reg_rms"], n_matches=r["n"],
                                           check=dict(line_rms_px=r["line_rms"], n_lines=r["n_lines"], ok=r["ok"], flag=r.get("flag", "")))
    want = {m["video_frame"]: (v, w) for v, d in mom.items() for w, m in d.items()}; cap = cv2.VideoCapture(str(VIDEO))
    for n in range(max(want) + 1):
        ok, f = cap.read(); assert ok
        if n in want: cv2.imwrite(str(HERE / "frames" / f"{want[n][0]}_{want[n][1]:+d}.png"), f)
    (HERE / "moments.json").write_text(json.dumps(mom, indent=1)); (HERE / "cameras_late.json").write_text(json.dumps(out, indent=1))
    for v in VIEWS4: print(v, len(mom[v]), "moments;", "flags:", {w: m["flag"] for w, m in mom[v].items() if m["flag"]}, "| real-offset gap max", round(max(abs(m["real_offset"] - w) for w, m in mom[v].items()), 2))


if __name__ == "__main__":
    main()
