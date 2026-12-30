"""contact-to-camera on the very frames last night's hosted runner had: is the camera the same? No hosted request. Writes camera_check.json.
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/camera_check.py"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "workflows_local")]
import kit  # noqa: E402
from score import FILM, lines  # noqa: E402

if __name__ == "__main__":
    kit.start()
    import engine
    import numpy as np
    kit.paths()
    spec, rows, out = json.loads((HERE / "local/contact-to-camera.json").read_text()), [], HERE / "out/camera_check"
    out.mkdir(parents=True, exist_ok=True)
    for clip, film in FILM.items():
        d = ROOT / "workflows_hosted/e2e/out/run1" / clip
        ev = lines(d / "events.jsonl")
        shots = next(e for e in ev if e["step"] == "cuts")["shots"]
        for e in sorted((e for e in ev if e["step"] == "camera" and e["frame"] is not None), key=lambda e: e["shot"]):
            n = e["shot"]
            box = json.loads((d / ("trace_%d.json" % n)).read_text())["box"][0]
            f = engine.plain(engine.run(spec, dict(path=str(ROOT.parent / "video" / film), n=n, shot=shots[n], frame=e["frame"], kicker_box=box, drawing=str(out / ("%s_%d_%%s.jpg" % (clip, n)))))[0])[0]["found"]
            r = dict(clip=clip, shot=n, frame=e["frame"], before=e.get("method"), now=f.get("method"), score_before=e["score"], score=f["score"], same=e["accepted"] == f["accepted"] and e.get("method") == f.get("method"))
            if e["accepted"] and f["accepted"]:
                r["moved_m"] = round(float(np.linalg.norm(np.subtract(e["camera"]["position"], f["camera"]["position"]))), 3)
            rows.append(r)
            print(json.dumps(r), flush=True)
    (HERE / "camera_check.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("same answer", sum(r["same"] for r in rows), "of", len(rows), "| accepted before", sum(bool(r["before"]) for r in rows), "now", sum(bool(r["now"]) for r in rows), "| moved most", max(r.get("moved_m", 0) for r in rows), flush=True)
    kit.stop()
    os._exit(0)
