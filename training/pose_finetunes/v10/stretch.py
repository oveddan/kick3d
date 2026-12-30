"""Ask a model every scoring picture stretched to 576 x 576 (as the dataset version does to training pictures) and store the answers in the picture's own shape, as a model named RUN_s, which r2_score.py then reads.
    export KICK3D_KEYHELPER=http://127.0.0.1:8796 ; training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/stretch.py RUN ..."""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; runs = sys.argv[1:]; g = dict(__file__=str(HERE / "r2_score.py"), __name__="part"); exec(compile((HERE / "r2_score.py").read_text(), "r2_score.py", "exec"), g)
ev, ch = g["module"]("evaluate.py", ["score"]), g["module"]("checked.py", ["score", "his", "d"]); E = ev["E"]; plain = E.asker()


def ask(model, jpg, out):
    if out.exists(): return 0
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1); h, w = im.shape[:2]; raw = out.with_suffix(".raw"); n = plain(model, E.enc(cv2.resize(im, (576, 576), interpolation=cv2.INTER_AREA if w > 576 else cv2.INTER_LINEAR)), raw); a = json.loads(raw.read_text())
    for p in a["predictions"]:
        for q in (p, *p["keypoints"]): q["x"] *= w / 576; q["y"] *= h / 576
        p["width"] *= w / 576; p["height"] *= h / 576
    E.dump(out, a); return n


for r in runs:
    m = r + "_s"; E.asker = ch["E"].asker = lambda: ask; E.dump(HERE / ("epochs_%s.json" % m), E.load(HERE / ("epochs_%s.json" % r))); E.ANS[m], ev["YA"][m], E.HEAD[m], E.EPOCHS[m] = HERE / "work" / m / "answers", HERE / "work" / m / "yamal", "nose", "epochs_%s.json" % m; ev["ask"](m); ch["ask"](m); (HERE / ("epochs_%s.json" % m)).unlink()
