"""v2's 246 pictures again (same frames and crops, JPEG quality 97) with v2's labels cut to COCO's 17 joints. No network.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v4/build.py"""
import importlib.util as U, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; V2 = ROOT / "training/pose_finetunes/v2"; DATA = HERE / "work/data"; SPLITS = ("train", "valid", "test")
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]      # COCO's own
if __name__ == "__main__":
    sys.path[:0] = [str(V2), str(ROOT / "training/exp_unlabelled")]
    spec = U.spec_from_file_location("v2_build", V2 / "build.py"); B = U.module_from_spec(spec); spec.loader.exec_module(B)
    from shared import dump, load, sha
    import cv2, hashlib
    B.DATA, B.QUALITY, B.HERE = DATA, 97, HERE; B.pictures(); shutil.rmtree(DATA / "front")      # its copy of the held-out pictures is not wanted here
    px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest(); m = load(V2 / "manifest.json")
    assert not {px(f) for f in DATA.rglob("*.jpg")} & {px(f) for f in (V2 / "work/data").rglob("*.jpg")}, "same pixels as v2"
    out = dict(joints=NAMES, nose_slot_holds=m["nose_slot_holds"], jpeg_quality=97, files={}, totals={}, annotations_sha256={})
    for s in SPLITS:
        f = V2 / "work/data" / s / "_annotations.coco.json"; assert sha(f) == m["annotations_sha256"][s]; d = load(f); assert d["categories"][0]["keypoints"][:17] == NAMES
        for a in d["annotations"]: a["keypoints"] = a["keypoints"][:51]; a["num_keypoints"] = sum(v > 0 for v in a["keypoints"][2::3])
        d["categories"][0].update(keypoints=NAMES, skeleton=SKELETON); g = DATA / s / "_annotations.coco.json"; dump(g, d)
        out["files"][s] = sorted(p.name for p in (DATA / s).glob("*.jpg")); assert out["files"][s] == m["files"][s]; out["totals"][s] = len(out["files"][s]); out["annotations_sha256"][s] = sha(g)
    dump(HERE / "manifest.json", out); print(out["totals"], {s: min(a["num_keypoints"] for a in load(DATA / s / "_annotations.coco.json")["annotations"]) for s in SPLITS})
