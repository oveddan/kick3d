"""The same sets as last night's, picture for picture, with the redrawn boxes: labels_v2.json -> work/data_v2 and manifest_v2.json, crops included. No network.
    pipeline/workflow/.venv/bin/python -B training/ball_detector/build_v2.py      (after redraw.py)
Same folds, same validation shots, same seeds. JPEG quality differs from last night's and between the sets, because Roboflow gives no labels to bytes it has already labelled in
another project of the workspace (resave.py)."""
import collections, hashlib, json, random, shutil
import cv2, numpy as np
import build, crops, pick
from build import FOLDS, HERE, VAL, W, load
D = W / "data_v2"; WHOLE, CROP = dict(f1=94, f2=94, all=91), dict(f1=94, f2=94, all=91)


def main():
    rows = load(W / "labels_v2.json"); held = pick.held_out(); test = {p["id"] for p in pick.P if p["split"] != "train"}; old = load(HERE / "manifest.json"); shutil.rmtree(D, ignore_errors=True)
    for r in rows:
        assert r["clip"] in (*pick.CLIPS, "pulisic") and r["id"] not in test and "yamal" not in r["id"] and "front" not in r["id"] and "7fq5" not in r["video"], r["id"]
        assert not any(abs(r["frame"] - h) <= 2 for h in held.get(r["video"], ())), r["id"]
    M = dict(rule=old["rule"] + ". Boxes redrawn round the whole ball (redraw.py)", folds={})
    for fold, clips in FOLDS.items():
        mine = [r for r in rows if r["clip"] in clips]; none = [r for r in mine if not r["boxes"]]; rest = random.Random(1).sample(none, len(none) // 8); val = [r for r in mine if r["shot"] in VAL or r in rest]; two = [r for r in val if r["boxes"]][3:20:8][:2]
        sets, m = dict(train=[r for r in mine if r not in val], valid=val, test=[dict(r, copy=True) for r in two]), dict(clips=clips, files={}, totals={}, by_clip={}, sha256={})
        for s, g in sets.items():
            (D / fold / s).mkdir(parents=True); ims, an = [], []
            for n, r in enumerate(g):
                f = ("copy_" if r.get("copy") else "") + r["id"] + ".jpg"; im = cv2.imread(str(W / "frames" / (r["id"] + ".jpg"))); cv2.imwrite(str(D / fold / s / f), im, [cv2.IMWRITE_JPEG_QUALITY, 87 - (fold == "all") if r.get("copy") else WHOLE[fold]]); ims.append(dict(id=n, file_name=f, width=1920, height=1080))
                for b, kind in r["boxes"]: x0, y0, x1, y1 = np.clip(b, 0, [1920, 1080, 1920, 1080]); an.append(dict(id=len(an), image_id=n, category_id=0, bbox=[round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)], area=float((x1 - x0) * (y1 - y0)), iscrowd=0, kind=kind))
            p = D / fold / s / "_annotations.coco.json"; p.write_text(json.dumps(dict(images=ims, annotations=an, categories=[dict(id=0, name="ball", supercategory="none")]))); m["files"][s] = sorted(i["file_name"] for i in ims); m["sha256"][s] = hashlib.sha256(p.read_bytes()).hexdigest()
            m["totals"][s] = dict(pictures=len(g), with_ball=sum(bool(r["boxes"]) for r in g), without=sum(not r["boxes"] for r in g), spare_ball_boxes=sum(k == "spare" for r in g for _, k in r["boxes"])); m["by_clip"][s] = {c: sum(r["clip"] == c for r in g) for c in clips}
        M["folds"][fold] = m
    (HERE / "manifest_v2.json").write_text(json.dumps(M, indent=1)); crops.main(D, W / "labels_v2.json", HERE / "manifest_v2.json", W / "crops_v2.jpg", CROP.get); M = load(HERE / "manifest_v2.json")
    for fold in FOLDS:
        for s in ("train", "valid", "test"): a, b = set(old["folds"][fold]["files"][s]), set(M["folds"][fold]["files"][s]); print(fold, s, "last night", len(a), "now", len(b), "only then", sorted(a - b)[:6], "only now", sorted(b - a)[:12])
    h = lambda p: hashlib.md5(p.read_bytes()).hexdigest(); seen = collections.Counter(h(p) for p in [*(W / "data").glob("*/*/*.jpg")]); new = [h(p) for p in D.glob("*/*/*.jpg")]; print("same bytes as last night's:", sum(x in seen for x in new), "same bytes twice in the new sets:", len(new) - len(set(new)))


if __name__ == "__main__": main()
