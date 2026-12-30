"""Roboflow gives no labels to a file whose bytes are already labelled in another project of the workspace. The final set shares 1,939 files with the two folds, so they are saved
again at another JPEG quality and marked as not uploaded.   pipeline/workflow/.venv/bin/python -B training/ball_detector/resave.py     (once, before the second `rf.py upload all`)"""
import collections, hashlib, json
import cv2
from build import D, HERE
h = lambda p: hashlib.md5(p.read_bytes()).hexdigest(); old = {h(p) for f in ("f1", "f2") for p in (D / f).glob("*/*.jpg")}; same = [p for p in sorted((D / "all").glob("*/*.jpg")) if h(p) in old]
print("already there:", collections.Counter(p.parent.name for p in (D / "all").glob("*/*.jpg") if p not in set(same)), "to send again:", collections.Counter(p.parent.name for p in same))
for p in same: cv2.imwrite(str(p), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])
assert not {h(p) for p in same} & old
S = json.loads((HERE / "run.json").read_text()); f = S["folds"]["all"]; again = {p.name for p in same}; f["uploaded"] = [n for n in f["uploaded"] if n not in again]; S["requests"].append(dict(what="note", answer="first upload of the final set: %d files had the same bytes as files in the fold projects and got no labels; saved again and sent again" % len(same))); (HERE / "run.json").write_text(json.dumps(S, indent=1))
