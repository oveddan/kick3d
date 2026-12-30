"""c's set plus the pictures of training/labels/multiview_labels, without Serie A instants 25 to 36. Reads training/labels/ only. No network -> work/d/{new,data}, manifest_d.json
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/build_d.py"""
import collections, hashlib, json, math, shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; MV = ROOT / "training/labels/multiview_labels"; W = HERE / "work/d"; C = HERE / "work/c/data"; SPLITS = ("train", "valid", "test"); NEAR = 2
load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest(); other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right")
P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; V = {p["clip"]: p["video"] for p in P.values()}; MC = load(HERE / "manifest_c.json"); m = load(MV / "work/data/train/_annotations.coco.json"); assert sha(MV / "work/data/train/_annotations.coco.json") == load(MV / "manifest.json")["annotations_sha256"], "the extra set is not the one its manifest describes"
N = MC["joints"]; assert m["categories"][0]["keypoints"] == N; an = {a["image_id"]: a for a in m["annotations"]}; drop = [i for i in m["images"] if i["extra"]["clip"] == "seriea" and 25 <= i["extra"]["instant"] <= 36]; new = [i for i in m["images"] if i not in drop]
# never train on these: checked here again, over the JOINED set
held = collections.defaultdict(dict)
for f in load(ROOT / "handmarks/frames.json")["frames"]: held[V["pulisic"]][f["frame"]] = "hand-marked " + f["id"]
for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]: held[V["pulisic"]].setdefault(i["video_frame"], "Pulisic front")
for f in load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]: held[V["ronaldo"]][int(f)] = "Ronaldo test"
for p in P.values():
    if p["split"] == "test": held[p["video"]].setdefault(p["frame"], "test " + p["id"])
joined = [(f[:-4], P[f[:-4].removeprefix("copy_")]["video"], P[f[:-4].removeprefix("copy_")]["frame"], P[f[:-4].removeprefix("copy_")]["clip"], P[f[:-4].removeprefix("copy_")]["shot"], False) for s in SPLITS for f in MC["files"][s]] + [(i["file_name"][:-4], V[i["extra"]["clip"]], i["extra"]["frame"], i["extra"]["clip"], i["extra"]["shot"], True) for i in new]
near = [(n, held[v][g], g - f, is_new) for n, v, f, _, _, is_new in joined for g in held[v] if abs(g - f) <= NEAR]; assert not [x for x in near if x[2] == 0 or x[3]], near
assert not [n for n, v, _, c, s, _ in joined if c == "yamal" or v == V["yamal"] or s == "pulisic_front" or "yamal" in n]; closest = min(((min(abs(g - f) for g in held[v]), n) for n, v, f, _, _, q in joined if q and held[v]), default=None)
# by content: every new picture against every held-out picture (16 x 16 difference hash), and the Pulisic one's whole video frame against the hand-marked and front crops
def dh(im): g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int); return (g[:, 1:] > g[:, :-1]).ravel()
T = [(i, dh(cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))))) for i, p in P.items() if p["split"] == "test"] + [("hand " + f.stem, dh(cv2.imread(str(f)))) for f in (ROOT / "handmarks/crops").glob("*.png")] + [("front " + f.stem, dh(cv2.imread(str(f)))) for f in (ROOT / "training/pose_finetunes/v1/work/data/front").glob("*.jpg")] + [("fresh " + f.stem, dh(cv2.imread(str(f)))) for f in (ROOT / "training/pose_finetunes/v1/work/fresh").glob("*.jpg")]
IM = {i["file_name"]: cv2.imread(str(MV / "work/data/train" / i["file_name"])) for i in new}; look = sorted((int((dh(im) != t).sum()), n, k) for n, im in IM.items() for k, t in T)[:5]; assert look[0][0] > 25, look
small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(float); same = []
refs = [(f["id"], ROOT / "handmarks/crops" / (f["id"] + ".png"), f["crop"]) for f in load(ROOT / "handmarks/frames.json")["frames"]] + [(i["file_name"], ROOT / "training/pose_finetunes/v1/work/data/front" / i["file_name"], i["crop_box"]) for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]]
for i in new:
    if i["extra"]["clip"] != "pulisic": continue
    cap = cv2.VideoCapture(str(ROOT / V["pulisic"])); [cap.grab() for _ in range(i["extra"]["frame"])]; im = cap.read()[1]
    for n, f, b in refs:
        b = [int(round(x)) for x in b]; q = im[max(b[1], 0):b[3], max(b[0], 0):b[2]]
        if q.size: same.append((round(float(np.abs(small(q) - small(cv2.imread(str(f)))).mean()), 1), i["file_name"], n))
same.sort(); assert not same or same[0][0] > 2, same[:3]
# the new pictures alone (what is uploaded), then the joined set (what the version must hold)
shutil.rmtree(W / "new", ignore_errors=True); shutil.rmtree(W / "data", ignore_errors=True); (W / "new/train").mkdir(parents=True); [shutil.copytree(C / s, W / "data" / s) for s in SPLITS]; d = load(C / "train/_annotations.coco.json"); a0, i0 = max(a["id"] for a in d["annotations"]) + 1, max(i["id"] for i in d["images"]) + 1; assert not {i["file_name"] for i in d["images"]} & set(IM)
I = [dict(i, id=i0 + k) for k, i in enumerate(new)]; A = [dict(an[i["id"]], id=a0 + k, image_id=i0 + k, category_id=d["categories"][0]["id"]) for k, i in enumerate(new)]
(W / "new/train/_annotations.coco.json").write_text(json.dumps(dict(images=I, annotations=A, categories=d["categories"]), indent=1)); (W / "data/train/_annotations.coco.json").write_text(json.dumps(dict(images=d["images"] + I, annotations=d["annotations"] + A, categories=d["categories"]), indent=1))
for i in new: [shutil.copy(MV / "work/data/train" / i["file_name"], W / s) for s in ("new/train", "data/train")]
old = {px(f) for g in [*ROOT.glob("training/**/work/data"), C] for f in g.rglob("*.jpg")}; fresh = {px(W / "new/train" / n) for n in IM}; assert len(fresh) == len(new) and not fresh & old, "same pixels twice or as an earlier upload"
# do the leg names agree with c's own pictures of nearly the same moment? seriea_6 replays seriea_3 (+1002), seriea_8 replays seriea_2 (+2105): the maker's finding
COPY = {"seriea_6": ("seriea_3", 1002), "seriea_8": ("seriea_2", 2105)}; J = [s + j for j in ("knee", "ankle") for s in ("left_", "right_")]
def shape(a):
    k = {n: np.array(a["keypoints"][3 * t:3 * t + 2], float) for t, n in enumerate(N) if a["keypoints"][3 * t + 2]}; hips = [k[n] for n in ("left_hip", "right_hip") if n in k]; return {n: (k[n] - np.mean(hips, 0)) / a["bbox"][3] for n in J if n in k} if hips else {}
def names(a, b): a, b = shape(a), shape(b); js = [n for n in J if n in a and n in b and other(n) in a and other(n) in b]; u, v = sum(np.linalg.norm(a[n] - b[n]) for n in js), sum(np.linalg.norm(a[n] - b[other(n)]) for n in js); return None if not js else "same" if u < .8 * v else "opposite" if v < .8 * u else "too close to say"
ca = {a["image_id"]: a for a in d["annotations"]}; agree = []
for i in d["images"]:
    p = P[i["file_name"][:-4]]; shot, f = (COPY[p["shot"]][0], p["frame"] - COPY[p["shot"]][1]) if p["shot"] in COPY else (p["shot"], p["frame"])
    for k in m["images"]:
        if k["extra"]["shot"] == shot and abs(k["extra"]["frame"] - f) <= 4: agree.append([p["id"], k["file_name"][:-4], k["extra"]["frame"] - f, names(ca[i["id"]], an[k["id"]]), "left out" if k in drop else "in d"])
lab = lambda aa: {n: sum(a["keypoints"][3 * t + 2] > 0 for a in aa) for t, n in enumerate(N)}; cl = collections.Counter(i["extra"]["clip"] for i in new); tot = len(d["images"]) + len(new)
out = dict(joints=N, base="c, unchanged", added=len(new), added_clips=dict(cl), left_out_serie_a_instants_25_to_36=len(drop), leaning_over_40={c: sum(abs(i["extra"]["lean"]) > 40 for i in new if i["extra"]["clip"] == c) for c in cl}, leaning_positive_only=sum(i["extra"]["lean"] > 40 for i in new), totals=dict(train=tot, valid=MC["totals"]["valid"], test=MC["totals"]["test"]), share_of_training=round(len(new) / tot, 3), pictures_with_joint=dict(c=lab(d["annotations"]), new=lab(A)), flags_new={str(v): sum(a["keypoints"][2::3].count(v) for a in A) for v in (0, 1, 2)},
           files={s: sorted(f.name for f in (W / "data" / s).glob("*.jpg")) for s in SPLITS}, annotations_sha256={s: sha(W / "data" / s / "_annotations.coco.json") for s in SPLITS}, new_sha256=sha(W / "new/train/_annotations.coco.json"), held_out_check=dict(held_out_frames=sum(map(len, held.values())), shared=0, within_2_frames=near, nearest_new_picture_frames_away=closest, closest_by_hash_bits_of_256=look, pulisic_picture_against_held_out_crops_mean_grey_difference=same[:3]),
           leg_names_against_c=dict(count=dict(collections.Counter("%s, %s" % (x[3], x[4]) for x in agree)), opposite=[x for x in agree if x[3] == "opposite"]))
(HERE / "manifest_d.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps({k: v for k, v in out.items() if k not in ("files", "joints")}, indent=None))
