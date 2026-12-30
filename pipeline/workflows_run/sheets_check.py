"""The hosted sheets against those last night's runner drew on the laptop, all shots of the seven clips, and the rough contact asked on both. Writes sheets_check.json.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/sheets_check.py"""
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "workflows_local"), str(ROOT / "workflows_hosted")]
import engine  # noqa: E402
import cv2  # noqa: E402
import hosted  # noqa: E402
import kit  # noqa: E402
import numpy as np  # noqa: E402
import run  # noqa: E402
from score import FILM, lines  # noqa: E402

if __name__ == "__main__":
    kit.paths()
    spec = json.loads((HERE / "local/sheet-frames.json").read_text())
    there = lambda name, **x: hosted.run("../" + run.STEPS[name][1][:-5], x)[0][0]      # noqa: E731

    def one(job):
        clip, n, shot, old = job
        f = engine.plain(engine.run(spec, dict(path=str(ROOT.parent / "video" / FILM[clip]), n=n, shot=shot))[0])[0]
        r = there("kick3d-sheets", pictures=f["pictures"], row=f["row"])
        row = dict(clip=clip, shot=n, sent_mb=round(run.text_mb(f["pictures"]), 1))
        for name, key in (("shot", "sheet"), ("coarse", "coarse")):
            a, b = cv2.imread(str(old / ("%s_%d.jpg" % (name, n)))), cv2.imdecode(np.frombuffer(base64.b64decode(r[key]), np.uint8), 1)
            row[key + "_differs"] = round(float(np.abs(a.astype(int) - b).mean()), 3)
        ask = lambda data: there("kick3d-contact", sheet=[hosted.image(data)], frames=[f["row"]["frames"]])["frame"]      # noqa: E731
        row.update(rough_old_sheet=ask((old / ("coarse_%d.jpg" % n)).read_bytes()), rough_new_sheet=ask(base64.b64decode(r["coarse"])))
        return row
    jobs = []
    for clip in FILM:
        d = ROOT / "workflows_hosted/e2e/out/run1" / clip
        jobs += [(clip, n, s, d / "sheets") for n, s in enumerate(next(e for e in lines(d / "events.jsonl") if e["step"] == "cuts")["shots"])]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, jobs))
    (HERE / "sheets_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("shots", len(rows), "| most sent, MB of text", max(r["sent_mb"] for r in rows), "| sheets differ at most", max(r["sheet_differs"] for r in rows), max(r["coarse_differs"] for r in rows),
          "| same rough answer", sum(r["rough_old_sheet"] == r["rough_new_sheet"] for r in rows))
    print([r for r in rows if r["rough_old_sheet"] != r["rough_new_sheet"]])
