"""Three label sets on the same 321 pictures as kick-pose-v5 (same split by clip). No network.  training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v6/build.py
  A training/pose_finetunes/v6    v5's labels, eyes and ears by v3's rule
  B training/pose_finetunes/v6b   A + the 6 swaps of training/pose_finetunes/v5/sides_fix.json
  C training/pose_finetunes/v7    B cut to COCO's 17 joints
v3's rule (training/pose_finetunes/v2/build.py): an eye or ear slot holds the STOCK model's own point if that point scores >= 0.5 and lies within 20 % of his height of the head centre; otherwise it is
unlabelled (v = 0). These labels have no head centre, so the middle of ViTPose's two ears stands in for it. The nose is left as v5 had it."""
import collections, hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; V5 = ROOT / "training/pose_finetunes/v5"; SPLITS = ("train", "valid", "test"); FACE = ["left_eye", "right_eye", "left_ear", "right_ear"]; JOINT, NEAR = .5, .2
RUNS = dict(A=("training/pose_finetunes/v6", "kick-pose-v6", 96, 89), B=("training/pose_finetunes/v6b", "kick-pose-v6b", 97, 88), C=("training/pose_finetunes/v7", "kick-pose-v7", 98, 87))      # folder, project, JPEG quality (Roboflow shares one label between identical pictures, so each project needs its own), the same for the two test copies
N17 = ["nose", *FACE] + [s + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left_", "right_")]; N20 = N17 + ["neck", "left_toe", "right_toe"]
SKELETON17 = [[16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7], [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]
other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right")

if __name__ == "__main__":
    import cv2, numpy as np
    load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest()
    argv, sys.argv = sys.argv, ["evaluate.py", "none"]; g = dict(__file__=str(V5 / "evaluate.py"), __name__="v5"); exec(compile((V5 / "evaluate.py").read_text().split("if __name__ ==")[0], "evaluate.py", "exec"), g); pick = g["E"].pick
    P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; M = load(V5 / "manifest.json"); FIX = {f["id"]: f["swap"] for f in load(V5 / "sides_fix.json")["pictures"]}; assert len(FIX) == 6
    old = {px(f) for w in ("training/exp_unlabelled/data", "training/pose_finetunes/v1/work/data", "training/pose_finetunes/v2/work/data", "training/pose_finetunes/v4/work/data", "training/pose_finetunes/v5/work/data") for f in (ROOT / w).rglob("*.jpg") if "check" not in f.name}
    for run, (folder, project, q1, q2) in RUNS.items():
        out = dict(run=run, project=project, joints=N17 if run == "C" else N20, pictures="the same 321 as kick-pose-v5, cut from the same crops, JPEG quality %d" % q1, held_out_check=M["held_out_check"], face_rule=dict(source="stock model", point_at_least=JOINT, within_heights_of_the_middle_of_the_ears=NEAR), files={}, totals={}, annotations_sha256={}, face_filled={}, flags={}, sides_exchanged=[])
        for s in SPLITS:
            src = V5 / "work/data" / s / "_annotations.coco.json"; assert sha(src) == M["annotations_sha256"][s]; d = load(src); ims = {i["id"]: i for i in d["images"]}; D = ROOT / folder / "work/data" / s; D.mkdir(parents=True, exist_ok=True); [f.unlink() for f in D.glob("*")]; n = collections.Counter(); assert d["categories"][0]["keypoints"] == N20
            for a in d["annotations"]:
                name = ims[a["image_id"]]["file_name"]; i = name[:-4].removeprefix("copy_"); x, y, w, h = a["bbox"]; k = {j: a["keypoints"][3 * t:3 * t + 3] for t, j in enumerate(N20)}; was = dict(k); H = Q[i]["tall"] * P[i]["scale"]
                c = (np.array(k["left_ear"][:2]) + k["right_ear"][:2]) / 2; got = pick(load(V5 / "work/stock_train" / (i + ".json")), [x, y, x + w, y + h], scores=True); W, T = ims[a["image_id"]]["width"], ims[a["image_id"]]["height"]
                for f in FACE:
                    ok = got and got[2][f] >= JOINT and np.linalg.norm(got[1][f] - c) <= NEAR * H and 0 <= got[1][f][0] < W and 0 <= got[1][f][1] < T
                    k[f] = [round(float(got[1][f][0]), 2), round(float(got[1][f][1]), 2), 2] if ok else [0, 0, 0]; n[f] += bool(ok)
                assert all(k[j] == was[j] for j in N20 if j not in FACE)
                if run != "A" and i in FIX:
                    b = dict(k); js = [j for j in N20 if j.startswith(("left", "right")) and (FIX[i] == "all" or j.split("_")[1] in ("knee", "ankle", "toe"))]
                    for j in js: k[j] = b[other(j)]
                    out["sides_exchanged"].append([i, FIX[i], s])
                a["keypoints"] = [v for j in out["joints"] for v in k[j]]; a["num_keypoints"] = sum(v > 0 for v in a["keypoints"][2::3])
                im = cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))); assert im.shape[:2] == (T, W); cv2.imwrite(str(D / name), im, [cv2.IMWRITE_JPEG_QUALITY, q2 if s == "test" else q1])
            d["categories"][0]["keypoints"] = out["joints"]
            if run == "C": d["categories"][0]["skeleton"] = SKELETON17
            f = D / "_annotations.coco.json"; f.write_text(json.dumps(d, indent=1)); out["files"][s] = sorted(p.name for p in D.glob("*.jpg")); assert out["files"][s] == M["files"][s]
            out["totals"][s] = len(out["files"][s]); out["annotations_sha256"][s] = sha(f); out["face_filled"][s] = dict(n); out["flags"][s] = {str(v): sum(a["keypoints"][2::3].count(v) for a in d["annotations"]) for v in (0, 1, 2)}
        new = {px(f) for f in (ROOT / folder / "work/data").rglob("*.jpg")}; assert len(new) == 323 and not new & old, "same pixels twice or as an earlier upload"; old |= new
        (ROOT / folder / "manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(run, out["totals"], out["face_filled"], out["flags"], out["sides_exchanged"])
