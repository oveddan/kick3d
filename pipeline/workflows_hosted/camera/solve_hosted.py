"""The camera solver hosted, on stored PnLCalib keypoints (pipeline/autocam/work/learned.json, "MV") and stored pictures. Compared with the same code on
the laptop, and with the live chain's stored camera where the frame is the same.
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/solve_hosted.py [table]"""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import solver_block
from send import HERE, ROOT, post, spec

sys.path[:0] = [str(ROOT), str(ROOT / "ronaldo")]
from common import cam_of  # noqa: E402

OUT = HERE / "out/solve_hosted.json"
FRAMES = ["ronaldo_431", "ronaldo_1176", "ronaldo_1458", "ronaldo_2704", "ronaldo_3160", "pulisic_273", "pulisic_2664", "pulisic_3206", "pulisic_3654", "pulisic_3912"]     # the ten contact frames
MARKS = json.loads((ROOT / "autocam/work/learned.json").read_text())["MV"]


def stored():
    out = {}
    for clip in ("ronaldo", "pulisic"):
        for line in (ROOT / ("live/out/cam-diagnosis/new/%s/events.jsonl" % clip)).read_text().splitlines():
            e = json.loads(line)
            if e["step"] == "camera" and e.get("camera"):
                out["%s_%d" % (clip, e["frame"])] = e["camera"]
    return out


def apart(a, b):
    """Two cameras: middle distance in px between where they put the ground seen in the picture, and metres between their places."""
    a, b = cam_of(a), cam_of(b)
    g = np.array([[x, y, 0] for x in np.arange(0, 53, 2.) for y in np.arange(-34, 35, 2.)], float)
    p, q = a.project(g), b.project(g)
    front = ((g - a.position) @ a.rotation.T)[:, 2] > 0.5
    ok = front & np.isfinite(p).all(1) & np.isfinite(q).all(1) & (p > 0).all(1) & (p[:, 0] < 1920) & (p[:, 1] < 1080)
    return dict(px=round(float(np.median(np.linalg.norm(p - q, axis=1)[ok])), 3) if ok.any() else None, m=round(float(np.linalg.norm(a.position - b.position)), 3))


def main():
    code, _ = solver_block.code()
    here = {}
    exec(code, here)        # the block itself, on the laptop, one process
    rows = {}
    for n in FRAMES:
        png = (ROOT / ("autocam/work/frames/%s.png" % n)).read_bytes()
        ok, jpg = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(png, np.uint8), 1), [cv2.IMWRITE_JPEG_QUALITY, 95])
        text = base64.b64encode(png).decode()
        r = {"laptop": here["run_text"](None, text, MARKS[n])["camera"]}
        s, a, t = post("solver text " + n, spec(code, ["picture", "marks"], ["camera"], "run_text"), {"picture": text, "marks": MARKS[n]})
        r["hosted, the file as text"] = dict(a["camera"], request_s=t) if s == 200 else {"error": [s, a]}
        s, a, t = post("solver image " + n, spec(code, ["marks"], ["camera"], "run_image", image=True), {"image": {"type": "base64", "value": base64.b64encode(jpg.tobytes()).decode()}, "marks": MARKS[n]})
        r["hosted, picture input"] = dict(a["camera"], request_s=t) if s == 200 else {"error": [s, a]}
        rows[n] = r
        OUT.write_text(json.dumps(rows, indent=1))
        print(n, {k: (v.get("accepted"), v.get("solve_s"), v.get("request_s"), v.get("error"), (v.get("why") or [""])[0][:300]) for k, v in r.items()}, flush=True)


def table():
    rows, live = json.loads(OUT.read_text()), stored()
    for n, r in rows.items():
        lap = r["laptop"]
        line = [n, "laptop %s %.1fs" % (lap["accepted"], lap.get("solve_s", -1))]
        for k in ("hosted, the file as text", "hosted, picture input"):
            h = r[k]
            line.append("%s: %s, solve %s, request %s, from laptop %s" % (k, h.get("accepted"), h.get("solve_s"), h.get("request_s"), apart(lap["found"], h["found"]) if lap.get("found") and h.get("found") else None))
        if n in live and lap.get("camera"):
            line.append("laptop from live run %s" % apart(live[n], lap["camera"]))
        h = r["hosted, the file as text"]
        if n in live and h.get("camera"):
            line.append("hosted from live run %s" % apart(live[n], h["camera"]))
        print("\n   ".join(line))


table() if sys.argv[1:] == ["table"] else main()
