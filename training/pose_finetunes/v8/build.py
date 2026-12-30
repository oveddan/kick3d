"""Run B's labels (training/pose_finetunes/v6b) cut to 15 joints, on the same 321 pictures. No network.   training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v8/build.py"""
import hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; B = ROOT / "training/pose_finetunes/v6b"
NAMES = ["nose"] + [s + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left_", "right_")] + ["left_toe", "right_toe"]
EDGES = [("nose", "left_shoulder"), ("nose", "right_shoulder"), ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")] + [(s + a, s + b) for s in ("left_", "right_") for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "toe"))]
if __name__ == "__main__":
    import cv2
    load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest(); m = load(B / "manifest.json")
    out = dict(run="F", project="kick-pose-v8", joints=NAMES, flip_pairs=[[i, i + 1] for i in range(1, 15, 2)], pictures="the same 321 as kick-pose-v5, cut from the same crops, JPEG quality 94", held_out_check=m["held_out_check"], sides_exchanged=m["sides_exchanged"], files={}, totals={}, annotations_sha256={}, flags={}); new = set()
    for s in ("train", "valid", "test"):
        f = B / "work/data" / s / "_annotations.coco.json"; assert sha(f) == m["annotations_sha256"][s]; d = load(f); old = d["categories"][0]["keypoints"]; D = HERE / "work/data" / s; D.mkdir(parents=True, exist_ok=True)
        for a in d["annotations"]: a["keypoints"] = [v for n in NAMES for v in a["keypoints"][3 * old.index(n):3 * old.index(n) + 3]]; a["num_keypoints"] = sum(v > 0 for v in a["keypoints"][2::3])
        d["categories"][0].update(keypoints=NAMES, skeleton=[[NAMES.index(a) + 1, NAMES.index(b) + 1] for a, b in EDGES])
        for i in d["images"]: g = D / i["file_name"]; cv2.imwrite(str(g), cv2.imread(str(ROOT / "training/labels/crops" / (g.stem.removeprefix("copy_") + ".png"))), [cv2.IMWRITE_JPEG_QUALITY, 86 if s == "test" else 94]); new.add(px(g))
        g = D / "_annotations.coco.json"; g.write_text(json.dumps(d, indent=1)); out["files"][s] = sorted(p.name for p in D.glob("*.jpg")); assert out["files"][s] == m["files"][s]
        out["totals"][s] = len(out["files"][s]); out["annotations_sha256"][s] = sha(g); out["flags"][s] = {str(v): sum(a["keypoints"][2::3].count(v) for a in d["annotations"]) for v in (0, 1, 2)}
    theirs = {px(f) for w in ("training/exp_unlabelled/data", *("training/pose_finetunes/v%s/work/data" % v for v in ("1", "2", "4", "5", "6", "6b", "7"))) for f in (ROOT / w).rglob("*.jpg") if "check" not in f.name}
    assert len(new) == 323 and not new & theirs; (HERE / "manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(out["totals"], out["flags"], out["flip_pairs"])
