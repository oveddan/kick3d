"""Build the Ronaldo 2D-pose test set from the by-eye marks.

  uv run -q python training/dataset/ronaldo_test/build.py           # crops, COCO file, marks_by_eye.json, check sheets, checks.json

Input:  training/dataset/ronaldo_test/marks_frame.json   (joints placed by eye, full-frame pixels, per-joint confidence)
Output: training/dataset/ronaldo_test/test/*.jpg + test/_annotations.coco.json   (Roboflow COCO keypoint import layout)
        training/dataset/ronaldo_test/marks_by_eye.json   (same joints in crop pixels, with the per-joint confidence)
        training/dataset/ronaldo_test/checks/check_NN.jpg (labels drawn: his left red, his right blue, head/neck white)
        training/dataset/ronaldo_test/checks.json         (the two automatic checks)
Crops imitate a player detector: box = labelled-joint box padded 25% each side, shifted by up to 8% of its size and scaled
0.9-1.15 (random, seeded by the video frame so reruns match), moved (not shrunk) to stay inside the frame. Native resolution, JPEG 92.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VIDEO = ROOT / "video/Nt8198a0acA/source.f616.mp4"
W, H = 1920, 1080
J = ["head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
     "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]
IDX = {n: i for i, n in enumerate(J)}
# skeleton, 1-based indices as COCO wants: neck-head, neck-shoulders, shoulder-elbow-wrist, shoulder-hip, hip-hip, hip-knee-ankle-toe
EDGES = [("neck", "head"), ("neck", "left_shoulder"), ("neck", "right_shoulder"),
         ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"), ("left_ankle", "left_toe"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("right_ankle", "right_toe")]
SKELETON = [[IDX[a] + 1, IDX[b] + 1] for a, b in EDGES]
SHOT_ORDER = ["live", "highwide", "tight", "side", "low", "pitch", "celebration"]


def player_height(pts):
    """Pose-robust size in px: the larger of (a) the joint box's long side and (b) head-neck + neck-midhip + mean thigh + mean shin."""
    vis = {n: np.array(p[:2]) for n, p in pts.items() if p[2] > 0}
    xy = np.array(list(vis.values()))
    box = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
    d = lambda a, b: float(np.linalg.norm(vis[a] - vis[b])) if a in vis and b in vis else None
    chain = 0.0
    if d("head", "neck"): chain += d("head", "neck")
    if "neck" in vis and "left_hip" in vis and "right_hip" in vis:
        chain += float(np.linalg.norm(vis["neck"] - (vis["left_hip"] + vis["right_hip"]) / 2))
    for seg in (("hip", "knee"), ("knee", "ankle")):
        ls = [x for x in (d("left_" + seg[0], "left_" + seg[1]), d("right_" + seg[0], "right_" + seg[1])) if x]
        if ls: chain += sum(ls) / len(ls)
    return round(max(box, chain), 1)


def crop_box(pts, frame):
    xy = np.array([p[:2] for p in pts.values() if p[2] > 0])
    x0, y0 = xy.min(0); x1, y1 = xy.max(0)
    w, h = x1 - x0, y1 - y0
    rnd = random.Random(int(frame))
    s = rnd.uniform(0.9, 1.15)
    cw, ch = w * 1.5 * s, h * 1.5 * s
    side = max(cw, ch) * 0.25  # keep very thin poses (lying, upright) from giving slivers: at least 25% of the long side each way
    cw, ch = max(cw, side * 2 + w), max(ch, side * 2 + h)
    cx = (x0 + x1) / 2 + rnd.uniform(-0.08, 0.08) * cw
    cy = (y0 + y1) / 2 + rnd.uniform(-0.08, 0.08) * ch
    cw, ch = min(cw, W), min(ch, H)
    bx0 = int(round(min(max(cx - cw / 2, 0), W - cw))); by0 = int(round(min(max(cy - ch / 2, 0), H - ch)))
    return [bx0, by0, int(round(bx0 + cw)), int(round(by0 + ch))]


def read_frames(numbers):
    cap = cv2.VideoCapture(str(VIDEO)); out = {}
    for f in sorted(numbers):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        assert ok, f; out[f] = im
    return out


def draw(img, kps, scale=1.0, hollow=False):
    """kps: list of 16 [x, y, v]. Left joints red, right blue, head/neck white (BGR)."""
    col = lambda n: (0, 0, 255) if n.startswith("left") else (255, 120, 0) if n.startswith("right") else (255, 255, 255)
    r = max(2, int(round(3 * scale)))
    for a, b in EDGES:
        pa, pb = kps[IDX[a]], kps[IDX[b]]
        if pa[2] > 0 and pb[2] > 0:
            c = col(a) if a.split("_")[0] == b.split("_")[0] else (200, 200, 200)
            cv2.line(img, (int(pa[0] * scale), int(pa[1] * scale)), (int(pb[0] * scale), int(pb[1] * scale)), c, 1, cv2.LINE_AA)
    for n, p in zip(J, kps):
        if p[2] > 0:
            cv2.circle(img, (int(p[0] * scale), int(p[1] * scale)), r, col(n), 1 if (hollow or p[2] == 1) else -1, cv2.LINE_AA)
    return img


def sheets(entries, out_dir, prefix="check", per=24, cell=300, cols=6, label=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in range(0, len(entries), per):
        tiles = []
        for e in entries[s:s + per]:
            im = cv2.imread(str(e["path"])); h, w = im.shape[:2]; sc = cell / max(h, w)
            im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            for kps, hollow in e["sets"]:
                draw(im, kps, sc, hollow)
            t = np.zeros((cell, cell, 3), np.uint8); t[:im.shape[0], :im.shape[1]] = im
            cv2.putText(t, e["title"], (3, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % cols: tiles.append(np.zeros((cell, cell, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        p = out_dir / f"{prefix}_{s // per + 1:02d}.jpg"; cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 85]); paths.append(p)
    return paths


def checks(images, anns):
    """(1) side consistency: does left-hip->right-hip point the same way as left-shoulder->right-shoulder, and does the torso's
    facing sign (cross of hip vector with mid-hip->neck) flip between neighbouring pictures of a shot;
    (2) limb length ratios (as a fraction of player height) that jump by more than 1.6x between neighbouring pictures of a shot."""
    by_id = {a["image_id"]: a for a in anns}
    rows = []
    for im in images:
        k = np.array(by_id[im["id"]]["keypoints"], float).reshape(-1, 3)
        rows.append((im, k))
    hipsho, facing_flips, ratio_jumps = [], [], []
    limbs = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
             ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
    ok = lambda k, *ns: all(k[IDX[n], 2] > 0 for n in ns)
    prev = {}
    for im, k in sorted(rows, key=lambda r: (SHOT_ORDER.index(r[0]["shot"]), r[0]["video_frame"])):
        shot, f = im["shot"], im["video_frame"]
        P = lambda n: k[IDX[n], :2]
        if ok(k, "left_hip", "right_hip", "left_shoulder", "right_shoulder"):
            hv, sv = P("right_hip") - P("left_hip"), P("right_shoulder") - P("left_shoulder")
            cos = float(hv @ sv / (np.linalg.norm(hv) * np.linalg.norm(sv) + 1e-9))
            if cos < 0: hipsho.append({"file": im["file_name"], "shot": shot, "frame": f, "cos": round(cos, 2)})
        face = None
        if ok(k, "left_hip", "right_hip", "neck"):
            hv = P("right_hip") - P("left_hip"); up = P("neck") - (P("left_hip") + P("right_hip")) / 2
            cr = float(hv[0] * up[1] - hv[1] * up[0]) / (np.linalg.norm(hv) * np.linalg.norm(up) + 1e-9)
            face = 0 if abs(cr) < 0.25 else int(np.sign(cr))   # sideways-on bodies give ~0: no call
        ratios = {f"{a}-{b}": float(np.linalg.norm(P(a) - P(b)) / im["player_height_px"]) for a, b in limbs if ok(k, a, b)}
        if shot in prev:
            pf, pface, pratios = prev[shot]
            if face and pface and face != pface:
                facing_flips.append({"shot": shot, "frames": [pf, f], "files": [f"{shot}_{pf:04d}.jpg", im["file_name"]]})
            for n, r in ratios.items():
                if n in pratios and min(r, pratios[n]) >= 0.08:   # shorter than 8% of his height: pixel error dominates
                    q = max(r, pratios[n]) / min(r, pratios[n])
                    if q > 1.6: ratio_jumps.append({"shot": shot, "frames": [pf, f], "limb": n, "ratio_change": round(q, 2)})
        prev[shot] = (f, face, ratios)
    return {"hips_vs_shoulders_opposite": hipsho, "facing_sign_flips_between_neighbours": facing_flips,
            "limb_ratio_jumps_over_1.6x (limbs >= 8% of height)": ratio_jumps}


def main():
    src = json.load(open(HERE / "marks_frame.json"))
    frames = {int(f): d for f, d in src["frames"].items()}
    imgs = read_frames(frames)
    tdir = HERE / "test"; tdir.mkdir(exist_ok=True)
    for old in tdir.glob("*.jpg"): old.unlink()
    images, anns, eye = [], [], {}
    for n, f in enumerate(sorted(frames, key=lambda f: (SHOT_ORDER.index(frames[f]["shot"]), f)), 1):
        d = frames[f]; pts = {j: (d["joints"][j]["x"], d["joints"][j]["y"], d["joints"][j]["v"]) for j in J}
        b = crop_box(pts, f); crop = imgs[f][b[1]:b[3], b[0]:b[2]]
        name = f"{d['shot']}_{f:04d}.jpg"; cv2.imwrite(str(tdir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        kp, ce = [], {}
        for j in J:
            x, y, v = pts[j]
            if v > 0:
                cx, cy = round(x - b[0], 1), round(y - b[1], 1)
                assert 0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0], (f, j)
                kp += [cx, cy, v]
            else:
                kp += [0, 0, 0]
            ce[j] = {"x": kp[-3], "y": kp[-2], "v": v, "conf_px": d["joints"][j]["conf_px"]}
        k = np.array(kp, float).reshape(-1, 3); vis = k[k[:, 2] > 0, :2]
        bx0, by0 = vis.min(0); bx1, by1 = vis.max(0); px, py = 0.15 * (bx1 - bx0), 0.15 * (by1 - by0)
        bx0, by0 = max(0.0, bx0 - px), max(0.0, by0 - py); bx1, by1 = min(crop.shape[1], bx1 + px), min(crop.shape[0], by1 + py)
        ph = player_height(pts)
        images.append({"id": n, "file_name": name, "width": crop.shape[1], "height": crop.shape[0],
                       "shot": d["shot"], "video_frame": f, "crop_box": b, "player_height_px": ph})
        anns.append({"id": n, "image_id": n, "category_id": 1, "iscrowd": 0, "keypoints": kp, "num_keypoints": int((k[:, 2] > 0).sum()),
                     "bbox": [round(bx0, 1), round(by0, 1), round(bx1 - bx0, 1), round(by1 - by0, 1)], "area": round((bx1 - bx0) * (by1 - by0), 1)})
        eye[name] = {"shot": d["shot"], "video_frame": f, "crop_box": b, "player_height_px": ph, "joints": ce}
    coco = {"info": {"description": "Cristiano Ronaldo overhead kick (Juventus v Real Madrid, 2018), 2D pose test set; joints placed by eye by an AI agent",
                     "version": "1"},
            "licenses": [], "categories": [{"id": 1, "name": "player", "supercategory": "person", "keypoints": J, "skeleton": SKELETON}],
            "images": images, "annotations": anns}
    json.dump(coco, open(tdir / "_annotations.coco.json", "w"), indent=1)
    json.dump({"note": src["note"].replace("Coordinates are full-frame pixels (1920x1080) of video/Nt8198a0acA/source.f616.mp4.",
                                            "Coordinates here are crop pixels of the matching test/ image (crop_box is where the crop sits in the 1920x1080 frame)."),
               "keypoints": J, "images": eye}, open(HERE / "marks_by_eye.json", "w"), indent=1)
    entries = [{"path": tdir / im["file_name"], "title": f"{im['shot']} {im['video_frame']}",
                "sets": [(np.array(a["keypoints"]).reshape(-1, 3).tolist(), False)]} for im, a in zip(images, anns)]
    for old in (HERE / "checks").glob("check_*.jpg"): old.unlink()
    paths = sheets(entries, HERE / "checks")
    res = checks(images, anns)
    json.dump(res, open(HERE / "checks.json", "w"), indent=1)
    counts = {}
    for im in images: counts[im["shot"]] = counts.get(im["shot"], 0) + 1
    v = np.array([a["keypoints"] for a in anns]).reshape(-1, 3)[:, 2]
    print(f"{len(images)} images {counts}; joints v2={int((v == 2).sum())} v1={int((v == 1).sum())} v0={int((v == 0).sum())}")
    print("sheets:", ", ".join(p.name for p in paths))
    print({k: len(x) for k, x in res.items()})


if __name__ == "__main__":
    main()
