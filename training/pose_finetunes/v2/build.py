"""Build the kick-pose-v2 pictures and labels: v1's pictures, split and labels, with the joints in COCO-17 order first. No network.

    python -B training/pose_finetunes/v2/build.py pictures     cut v1's 246 crops from the videos again -> work/data/{train,valid,test}/*.jpg; copy v1's held-out front pictures
    python -B training/pose_finetunes/v2/evaluate.py faces     the stock model's answers on those 246 pictures (network), for the four eye and ear slots only
    python -B training/pose_finetunes/v2/build.py labels       v1's labels in the new order + eyes and ears -> annotations, manifest.json, work/check.jpg

Run with training/exp_unlabelled/.venv/bin/python (the OpenCV v1 used; another build gives slightly different colours).
The labels are read from v1's own annotation files, whose hashes must match v1's manifest, so nothing is fitted again.
"""
import collections, json, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; V1 = ROOT / "training/pose_finetunes/v1"; EXP = ROOT / "training/exp_unlabelled"; DATA = HERE / "work/data"
sys.path[:0] = [str(HERE), str(EXP)]
import cv2, numpy as np                              # noqa: E402
import evaluate as V                                 # noqa: E402  (this folder's, before the experiment's file of the same name)
from shared import NAMES as OLD, SPLITS, dump, load, sha      # noqa: E402
QUALITY = 96                     # not v1's 95: Roboflow shares one annotation between pictures with the same pixels, and v1's project must not change
FACE = ["left_eye", "right_eye", "left_ear", "right_ear"]
COCO = ["nose", *FACE, "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
NAMES = COCO + ["neck", "left_toe", "right_toe"]     # 20 joints
FROM = {n: "head" if n == "nose" else n for n in NAMES if n not in FACE}      # new slot -> v1's label. The "nose" slot holds the HEAD CENTRE.
EDGES = [("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"), ("neck", "nose"), ("neck", "left_shoulder"), ("neck", "right_shoulder"),
         ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
         ("left_hip", "right_hip"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"), ("left_ankle", "left_toe"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("right_ankle", "right_toe")]
FLIP = [(NAMES.index(n), NAMES.index(n.replace("left_", "right_"))) for n in NAMES if n.startswith("left_")]
JOINT, NEAR = .5, .2             # a stock face point is used if the point itself scores >= .5 and lies within 20 % of his height of our head centre; otherwise the slot is unlabelled in that picture

def v1(split):
    f = V1 / "work/data" / split / "_annotations.coco.json"; assert sha(f) == load(V1 / "manifest.json")["annotations_sha256"][split], split
    d = load(f); assert d["categories"][0]["keypoints"] == OLD; return d

def pictures():
    import importlib.util as U                       # the experiment's build.py (crop_of, pictures), as v1 used it; loaded by path because this file has the same name
    spec = U.spec_from_file_location("exp_build", EXP / "build.py"); B = U.module_from_spec(spec); spec.loader.exec_module(B)
    P = {f"{p['clip']}_{p['id'].replace('+', 'p').replace('-', 'm')}.jpg": p for p in B.pictures()}
    shutil.rmtree(DATA, ignore_errors=True); shutil.copytree(V1 / "work/data/front", DATA / "front"); diff, seen = [], set()
    todo = sorted((P[i["file_name"]]["clip"], P[i["file_name"]]["frame"], i["file_name"], s, tuple(i["crop_box"])) for s in SPLITS for i in v1(s)["images"]); assert len(todo) == 246
    caps = {k: (cv2.VideoCapture(str(v)), [-1]) for k, v in B.VIDEO.items()}
    for clip, frame, name, s, c in todo:
        cap, pos = caps[clip]
        if pos[0] != frame: cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, im = cap.read(); assert ok, name; pos[0] = frame + 1; assert tuple(B.crop_of(P[name])) == c, name
        (DATA / s).mkdir(exist_ok=True); f = DATA / s / name; assert cv2.imwrite(str(f), im[c[1]:c[3], c[0]:c[2]], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        new, h = B.pixels(f); old, h1 = B.pixels(V1 / "work/data" / s / name); assert new.shape == old.shape and h != h1; seen.add(h); diff.append(float(np.abs(new.astype(int) - old).mean()))
    theirs = {B.pixels(f)[1] for w in (EXP / "data", V1 / "work/data") for f in w.rglob("*.jpg") if "check" not in f.name}
    assert len(seen) == 246 and not seen & theirs
    dump(HERE / "work/pictures.json", dict(pictures=246, worst_mean_difference_from_v1_grey_levels=round(max(diff), 2), same_pixels_as_an_earlier_upload=0)); print(max(diff))

def faces(split, im, an, head):
    """-> {eye or ear: [x, y, 2]} from the stock model; the detection is the best-scoring one whose box overlaps his by 0.3."""
    x, y, w, h = an["bbox"]; got = V.pick(load(HERE / "work/answers/faces" / split / (Path(im["file_name"]).stem + ".json")), [x, y, x + w, y + h], scores=True)
    if not got or not head[2]: return {}
    return {n: [round(float(got[1][n][0]), 2), round(float(got[1][n][1]), 2), 2] for n in FACE if got[2][n] >= JOINT and np.linalg.norm(got[1][n] - head[:2]) <= NEAR * im["player_height_px"]
            and 0 <= got[1][n][0] < im["width"] and 0 <= got[1][n][1] < im["height"]}

def labels():
    m = load(V1 / "manifest.json"); test = {int(f) for f in load(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"]}; out, face_n = {}, {}
    for s in SPLITS:
        d = v1(s); n = collections.Counter()
        assert sorted(p.name for p in (DATA / s).glob("*.jpg")) == m["files"][s] == sorted(i["file_name"] for i in d["images"])
        assert not [i for i in d["images"] if (i["clip"] == "ronaldo" and i["video_frame"] in test) or (i["clip"] == "pulisic" and i["shot"] == "front")]
        for im, an in zip(d["images"], d["annotations"]):
            assert im["id"] == an["image_id"]; k = {q: an["keypoints"][3 * j:3 * j + 3] for j, q in enumerate(OLD)}; f = faces(s, im, an, k["head"]); n.update(f.keys())
            an["keypoints"] = [v for q in NAMES for v in (f.get(q, [0, 0, 0]) if q in FACE else k[FROM[q]])]; an["num_keypoints"] = sum(v > 0 for v in an["keypoints"][2::3])
        d["categories"][0].update(keypoints=NAMES, skeleton=[[NAMES.index(a) + 1, NAMES.index(b) + 1] for a, b in EDGES]); dump(DATA / s / "_annotations.coco.json", d); out[s] = d; face_n[s] = {q: n[q] for q in FACE}
    # every body label must still be v1's, joint by joint, and the boxes too
    for s in SPLITS:
        for a, b in zip(v1(s)["annotations"], out[s]["annotations"]):
            assert a["bbox"] == b["bbox"] and all(b["keypoints"][3 * NAMES.index(q):][:3] == a["keypoints"][3 * OLD.index(FROM[q]):][:3] for q in FROM)
    r = dict(joints=NAMES, nose_slot_holds="v1's head centre, not the nose", flip_pairs_not_carried_by_the_import=FLIP, face_slots=dict(source="stock model", detection="v1's box rule", point_at_least=JOINT, within_heights_of_head_centre=NEAR, filled=face_n),
             quality=QUALITY, pictures=load(HERE / "work/pictures.json"), body_labels_that_differ_from_v1=0, totals={s: len(out[s]["images"]) for s in SPLITS}, counts={s: m["counts"][s] for s in SPLITS}, held_out_never_uploaded=dict(pulisic_front=31, ronaldo_test_frames=m["ronaldo_test_frames_held_out"]),
             flags={s: {str(v): sum(a["keypoints"][2::3].count(v) for a in out[s]["annotations"]) for v in (0, 1, 2)} for s in SPLITS}, files={s: m["files"][s] for s in SPLITS}, annotations_sha256={s: sha(DATA / s / "_annotations.coco.json") for s in SPLITS})
    dump(HERE / "manifest.json", r); print(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=1)); sheet(out["train"])

def sheet(d):
    """work/check.jpg: 2 training pictures for each of 4 angles, drawn from the file to be uploaded. Left red, right blue, middle green; every joint named by its slot number."""
    tiles, S = [], 620; by = collections.defaultdict(list)
    for im, an in zip(d["images"], d["annotations"]): by[im["clip"], im["shot"]].append((an["num_keypoints"], im["file_name"], im, an))
    for key in (("pulisic", "live"), ("pulisic", "side"), ("ronaldo", "side_slow"), ("ronaldo", "pitch_level"), ("ronaldo", "live"), ("ronaldo", "high_wide"), ("ronaldo", "behind")):
        L = sorted(by[key], key=lambda q: q[:2]); tiles += [L[-1], L[len(L) // 2]]
    pics = []
    for _, name, im, an in tiles:
        p = cv2.imread(str(DATA / "train" / name)); z = S / max(p.shape[:2]); p = cv2.resize(p, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); names = d["categories"][0]["keypoints"]; k = {n: an["keypoints"][3 * j:3 * j + 3] for j, n in enumerate(names)}
        col = lambda n: (60, 60, 255) if n.startswith("left") else (255, 140, 0) if n.startswith("right") else (0, 230, 0)
        for a, b in d["categories"][0]["skeleton"]:
            a, b = names[a - 1], names[b - 1]
            if k[a][2] and k[b][2]: cv2.line(p, tuple(int(v * z) for v in k[a][:2]), tuple(int(v * z) for v in k[b][:2]), col(b) if b not in ("nose", "neck") else col(a), 1, cv2.LINE_AA)
        for j, n in enumerate(names):
            if k[n][2]: q = tuple(int(v * z) for v in k[n][:2]); cv2.circle(p, q, 3, col(n), -1, cv2.LINE_AA); cv2.putText(p, str(j), (q[0] + 4, q[1] - 3), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(p, str(j), (q[0] + 4, q[1] - 3), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
        t = np.zeros((S + 24, S, 3), np.uint8); t[:p.shape[0], :p.shape[1]] = p[:S, :S]; cv2.putText(t, name[:-4], (4, S + 17), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); pics.append(t)
    for i, part in enumerate((pics[:8], pics[8:])):
        while len(part) % 4: part.append(np.zeros_like(pics[0]))
        cv2.imwrite(str(HERE / f"work/check{i + 1}.jpg"), np.vstack([np.hstack(part[j:j + 4]) for j in range(0, len(part), 4)]))

if __name__ == "__main__": dict(pictures=pictures, labels=labels)[sys.argv[1]]()
