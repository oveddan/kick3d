"""Turned and mirrored copies of c's training pictures, names exchanged by us when mirrored. Reads work/c/data and training/labels/. No network -> work/rm/{r,m,rm}/train, manifest_rm.json, rm_look.jpg
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/build_rm.py"""
import collections, hashlib, json, shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; C = HERE / "work/c/data"; W = HERE / "work/rm"; load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda im: hashlib.sha256(im.tobytes()).hexdigest()
MC = load(HERE / "manifest_c.json"); P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; PROP = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; N = MC["joints"]; other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right"); SWAP = [N.index(other(n)) for n in N]; assert sum(k != s for k, s in enumerate(SWAP)) == 16
d = load(C / "train/_annotations.coco.json"); assert sha(C / "train/_annotations.coco.json") == MC["annotations_sha256"]["train"]; an = {a["image_id"]: a for a in d["annotations"]}; ims = sorted(d["images"], key=lambda i: i["file_name"]); assert len(ims) == 253
# never train on these: the check of build_d.py again, over every picture a copy is made from
V = {p["clip"]: p["video"] for p in P.values()}; held = {(V["pulisic"], f["frame"]) for f in load(ROOT / "handmarks/frames.json")["frames"]} | {(V["pulisic"], i["video_frame"]) for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]} | {(V["ronaldo"], int(f)) for f in load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]} | {(p["video"], p["frame"]) for p in P.values() if p["split"] == "test"}
for s in ("train", "valid", "test"):
    for f in MC["files"][s]:
        p = P[f[:-4].removeprefix("copy_")]; assert p["split"] == "train" and p["clip"] != "yamal" and p["video"] != V["yamal"] and p["shot"] != "pulisic_front" and (p["video"], p["frame"]) not in held, f
assert {i["file_name"] for i in ims} == set(MC["files"]["train"]) and not set(MC["files"]["train"]) & set(MC["files"]["valid"])


def turn(im, k, hull, box, deg):
    """The picture turned about the body, on a canvas with the original margins round the turned body. k: 17 x 3."""
    a = np.radians(deg); R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); m = .07 * box[3]; q = hull @ R.T; lo, hi = q.min(0) - m, q.max(0) + m; h, w = im.shape[:2]; size = (hi - lo) * [max(w / box[2], 1.1), max(h / box[3], 1.1)]; W2, H2 = (int(round(v)) for v in size); t = np.array([W2, H2]) / 2 - (lo + hi) / 2
    out = cv2.warpAffine(im, np.hstack([R, (R @ [.5, .5] + t - .5)[:, None]]), (W2, H2), flags=cv2.INTER_CUBIC); k = k.copy(); v = k[:, 2] > 0; k[v, :2] = k[v, :2] @ R.T + t; b = np.array([*(lo + t), *(hi - lo)])      # labels count from the picture's edge, pixels from their centres
    assert (k[v, :2] >= 0).all() and (k[v, :2] <= [W2, H2]).all() and (b[:2] >= 0).all() and (b[:2] + b[2:] <= [W2 + .01, H2 + .01]).all(); return out, k, b


def mirror(im, k, b): w = im.shape[1]; k = k[SWAP].copy(); v = k[:, 2] > 0; k[v, 0] = w - k[v, 0]; return cv2.flip(im, 1), k, np.array([w - b[0] - b[2], b[1], b[2], b[3]])


shutil.rmtree(W, ignore_errors=True); sets = {s: dict(images=[], annotations=[]) for s in ("r", "m", "rm")}; angles = collections.Counter(); seen = {px(cv2.imread(str(f))) for f in C.rglob("*.jpg")}; look = []; aid = 100000
def put(s, name, im, k, b, src, deg):
    global aid; aid += 1; f = W / s / "train" / (name + ".jpg"); f.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, 96]); h = px(cv2.imread(str(f))); assert h not in seen, name; seen.add(h); vis = k[:, 2] > 0; assert vis.sum() == (np.array(an[src["id"]]["keypoints"][2::3]) > 0).sum()
    sets[s]["images"].append(dict(id=aid, file_name=name + ".jpg", width=im.shape[1], height=im.shape[0], extra=dict(src["extra"], made_from=src["file_name"], turned=deg, mirrored="m" in s))); kk = [float(x) for row in k for x in ([round(row[0], 2), round(row[1], 2), int(row[2])] if row[2] else [0, 0, 0])]; kk[2::3] = [int(x) for x in kk[2::3]]
    sets[s]["annotations"].append(dict(an[src["id"]], id=aid, image_id=aid, keypoints=kk, num_keypoints=int(vis.sum()), bbox=[round(float(x), 2) for x in b], area=round(float(b[2] * b[3]), 1)))


for n, i in enumerate(ims):
    s = i["file_name"][:-4]; p = P[s]; im = cv2.imread(str(C / "train" / i["file_name"])); a = an[i["id"]]; k = np.array(a["keypoints"], float).reshape(-1, 3); b = np.array(a["bbox"], float); assert im.shape[:2] == (i["height"], i["width"]) and (p["crop"][2] - p["crop"][0]) * p["scale"] - i["width"] < 2
    hull = np.vstack([k[k[:, 2] > 0, :2], [(np.array(j["xy"]) - p["crop"][:2] + .5) * p["scale"] for j in PROP[s]["joints"].values()]]); put("m", "mir_" + s, *mirror(im, k, b), i, 0)
    for deg in ((30, -30)[n % 2], (60, -60)[n // 2 % 2], (90, 180, 270)[n % 3]):
        t = turn(im, k, hull, b, deg); angles[deg] += 1; tag = "rot%s_" % str(deg).replace("-", "m"); put("r", tag + s, *t, i, deg); put("rm", "mir_" + tag + s, *mirror(*t), i, deg)
    if n in (5, 60, 110, 150, 200, 240): look.append([(im, k, b), *[turn(im, k, hull, b, g) for g in (30, -60, 180)], mirror(im, k, b), mirror(*turn(im, k, hull, b, 90))])
for s, v in sets.items(): (W / s / "train/_annotations.coco.json").write_text(json.dumps(dict(v, categories=d["categories"])))
# drawn to be looked at: his left side red, his right side green
E = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")]; sheet = []
for row in look:
    cells = []
    for im, k, b in row:
        z = 300 / max(im.shape[:2]); q = cv2.resize(im, None, fx=z, fy=z); at = dict(zip(N, k)); cv2.rectangle(q, tuple(int(x * z) for x in b[:2]), tuple(int(x * z) for x in b[:2] + b[2:]), (255, 200, 0), 1)
        for side, col in (("left_", (60, 60, 255)), ("right_", (80, 220, 80))):
            for u, v in E:
                if at[side + u][2] and at[side + v][2]: cv2.line(q, *(tuple(int(x * z) for x in at[side + j][:2]) for j in (u, v)), col, 2, cv2.LINE_AA)
        c = np.zeros((300, 300, 3), np.uint8); c[:q.shape[0], :q.shape[1]] = q[:300, :300]; cells.append(c)
    sheet.append(np.hstack(cells))
cv2.imwrite(str(HERE / "rm_look.jpg"), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 85])
out = dict(base="c, unchanged", angles={str(a): c for a, c in sorted(angles.items())}, added={s: len(v["images"]) for s, v in sets.items()}, training_totals=dict(R=253 + 759, M=506, RM=253 * 8), annotations_sha256={s: sha(W / s / "train/_annotations.coco.json") for s in sets}, held_out_check=dict(held_out_frames=len(held), sources_checked=sum(MC["totals"].values()), shared=0), open_question=["seriea_6_02803", "seriea_3_01797"]); (HERE / "manifest_rm.json").write_text(json.dumps(out, indent=1)); print(out)
