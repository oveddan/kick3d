"""The training pictures of training/labels/ in v2's 20 joints, split by clip, checked against every held-out picture. No network.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v5/build.py     (after training/labels/export.py wrote work/export; see README.md)"""
import collections, hashlib, json, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; DATA = HERE / "work/data"; SPLITS = ("train", "valid", "test"); VALID = "pfof"; COPIES = ("pfof_0_00330.jpg", "pfof_7_03088.jpg")      # Roboflow wants 2 test pictures: these two validation ones, saved again. Not used for anything
COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
NAMES = COCO + ["neck", "left_toe", "right_toe"]; ORDER = COCO + ["neck", "left_big_toe", "right_big_toe"]      # the order export.py is asked for
KICKER = dict(seriea="Serie A", yfb="Bellingham", rnvd="De Bruyne", pfof="Vinícius", pulisic="Pulisic", ronaldo="Ronaldo")

if __name__ == "__main__":
    import cv2, numpy as np
    load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest()
    P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; d = load(HERE / "work/export/train/_annotations.coco.json"); assert d["categories"][0]["keypoints"] == ORDER
    V = {p["clip"]: p["video"] for p in P.values()}; mine = [P[i["file_name"][:-4]] for i in d["images"]]
    # 1. the same source frame: (video, frame)
    held = collections.defaultdict(set)
    for f in load(ROOT / "handmarks/frames.json")["frames"]: held["36 hand-marked", V["pulisic"]].add(f["frame"])
    for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]: held["31 Pulisic front", V["pulisic"]].add(i["video_frame"])
    for f in load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]: held["25 Ronaldo test", V["ronaldo"]].add(int(f))
    for f in load(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"]: held["all by-eye marked Ronaldo", V["ronaldo"]].add(int(f))
    for p in P.values():
        if p["split"] == "test": held["91 test pictures", p["video"]].add(p["frame"])
    bad = {p["id"]: [k[0] for k, fr in held.items() if k[1] == p["video"] and p["frame"] in fr] + ["Yamal clip"] * (p["video"] == V["yamal"]) for p in mine}; bad = {k: v for k, v in bad.items() if v}
    near = sorted((p["id"], k[0], f) for p in mine for k, fr in held.items() if k[1] == p["video"] for f in fr if 0 < abs(f - p["frame"]) <= 2)
    # 2. the same picture content: each held-out picture is looked for inside the whole video frame of every candidate of that video (frame numbers are not trusted)
    refs = [(V["pulisic"], "31 Pulisic front", ROOT / "training/pose_finetunes/v1/work/data/front" / i["file_name"], i["crop_box"]) for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]]
    refs += [(V["pulisic"], "36 hand-marked", ROOT / "handmarks/crops" / (f["id"] + ".png"), f["crop"]) for f in load(ROOT / "handmarks/frames.json")["frames"]]
    ro = load(ROOT / "training/dataset/ronaldo_test/test/_annotations.coco.json")["images"]; print({k: v for k, v in ro[0].items()})
    ck = next(k for k, v in list(ro[0].items()) + list((ro[0].get("extra") or {}).items()) if "crop" in k)
    refs += [(V["ronaldo"], "all by-eye marked Ronaldo", ROOT / "training/dataset/ronaldo_test/test" / i["file_name"], i.get(ck) or i["extra"][ck]) for i in ro]
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(float); R = [(v, n, f.name, b, small(cv2.imread(str(f)))) for v, n, f, b in refs]; close = []
    for v in {r[0] for r in R}:
        want = {p["frame"]: p["id"] for p in mine if p["video"] == v}; cap = cv2.VideoCapture(str(ROOT / v)); allh = {i for r in R if r[0] == v for i in [r[2]]}; best = {}
        for f in range(max(want) + 1):
            assert cap.grab()
            if f not in want: continue
            im = cap.retrieve()[1]
            for vv, n, name, b, s in R:
                if vv != v: continue
                b = [int(round(x)) for x in b]; c = im[max(b[1], 0):b[3], max(b[0], 0):b[2]]
                if c.size: e = float(np.abs(small(c) - s).mean()); close.append((round(e, 2), want[f], name))
        assert all(r[2] in {c[2] for c in close} for r in R if r[0] == v)
    close.sort(); same = [c for c in close if c[0] < 2.0]
    # 3. any candidate that looks like a Yamal or other test picture, whatever its video says: 16 x 16 difference hash of the crops
    def dh(im): g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int); return (g[:, 1:] > g[:, :-1]).ravel()
    test = [(p["id"], dh(cv2.imread(str(ROOT / "training/labels/crops" / (p["id"] + ".png"))))) for p in P.values() if p["split"] == "test"] + [(f.name, dh(cv2.imread(str(f)))) for f in (ROOT / "training/pose_finetunes/v1/work/fresh").glob("*.jpg")]
    H = {p["id"]: dh(cv2.imread(str(ROOT / "training/labels/crops" / (p["id"] + ".png")))) for p in mine}; look = sorted((int((h != t).sum()), i, n) for i, h in H.items() for n, t in test)[:8]
    cross = sorted((int((H[a["id"]] != H[b["id"]]).sum()), a["id"], b["id"]) for a in mine for b in mine if a["clip"] == VALID and b["clip"] != VALID)[:5]
    drop = set(bad) | {c[1] for c in same}; print("same frame:", bad, "\nsame picture:", same, "\nclosest by picture:", close[:8], "\nwithin 2 frames:", near, "\nclosest test pictures (bits of 256):", look, "\nclosest across the split:", cross)
    # 4. write the two splits
    shutil.rmtree(DATA, ignore_errors=True); an = {a["image_id"]: a for a in d["annotations"]}; cat = dict(d["categories"][0], name="player", keypoints=NAMES); cat["skeleton"] = load(ROOT / "training/pose_finetunes/v2/work/data/train/_annotations.coco.json")["categories"][0]["skeleton"]
    Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; out = dict(joints=NAMES, nose_slot_holds="the real nose (v2 and v3: the head centre)", split_rule="by clip: Vinícius is validation, every other clip is training. The two test pictures are copies of validation ones, only because Roboflow asks for two", validation_clip=VALID, files={}, totals={}, clips={}, flags={}, annotations_sha256={})
    for s in SPLITS:
        ims = [i for i in d["images"] if (i["file_name"] in COPIES if s == "test" else (i["extra"]["clip"] == VALID) == (s == "valid")) and i["file_name"][:-4] not in drop]; (DATA / s).mkdir(parents=True)
        A = [an[i["id"]] for i in ims]
        if s == "test": ims = [dict(i, file_name="copy_" + i["file_name"]) for i in ims]
        for i in ims:
            f = HERE / "work/export/train" / i["file_name"].removeprefix("copy_")
            if s == "test": cv2.imwrite(str(DATA / s / i["file_name"]), cv2.imread(str(f)), [cv2.IMWRITE_JPEG_QUALITY, 90])
            else: shutil.copy(f, DATA / s)
        g = DATA / s / "_annotations.coco.json"; g.write_text(json.dumps(dict(images=ims, annotations=A, categories=[cat]), indent=1))
        out["files"][s] = sorted(i["file_name"] for i in ims); out["totals"][s] = len(ims); out["annotations_sha256"][s] = sha(g); out["clips"][s] = dict(collections.Counter(KICKER[i["extra"]["clip"]] for i in ims)); out["flags"][s] = {str(v): sum(a["keypoints"][2::3].count(v) for a in A) for v in (0, 1, 2)}
    assert {i.removeprefix("copy_") for f in out["files"].values() for i in f} <= {i + ".jpg" for i in P if P[i]["split"] == "train"}
    old = {px(f) for w in ("training/exp_unlabelled/data", "training/pose_finetunes/v1/work/data", "training/pose_finetunes/v2/work/data", "training/pose_finetunes/v4/work/data") for f in (ROOT / w).rglob("*.jpg") if "check" not in f.name}; new = {px(f) for f in DATA.rglob("*.jpg")}
    assert len(new) == sum(out["totals"].values()) and not new & old, "same pixels twice or as an earlier upload"
    kept = [Q[p["id"]] for p in mine if p["id"] not in drop]
    out["label_check"] = dict(looked_at_by_a_person=sum(i["extra"]["looked_at"] for i in d["images"]), pictures_with_a_flag=sum(q["queue"] == "flagged" for q in kept), joints_flagged=sum(bool(j["flags"]) for q in kept for n, j in q["joints"].items() if n in ORDER))
    out["held_out_check"] = dict(candidates=len(mine), dropped=sorted(drop), same_source_frame=bad, same_picture=same, closest_by_picture=close[:5], within_2_frames_of_a_held_out_one=near, closest_test_pictures_bits_of_256=look[:5], closest_across_the_split_bits_of_256=cross)
    (HERE / "manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print({k: v for k, v in out.items() if k in ("totals", "clips", "flags", "label_check")})
    # 5. a sheet to look at: one picture per shot, joints drawn
    tiles, seen = [], set()
    for i in sorted(d["images"], key=lambda i: (i["extra"]["shot"], abs(P[i["file_name"][:-4]]["offset"]))):
        if i["extra"]["shot"] in seen: continue
        seen.add(i["extra"]["shot"]); p = cv2.imread(str(HERE / "work/export/train" / i["file_name"])); z = 300 / max(p.shape[:2]); p = cv2.resize(p, None, fx=z, fy=z); k = np.array(an[i["id"]]["keypoints"], float).reshape(-1, 3)
        for a, b in cat["skeleton"]:
            if k[a - 1][2] and k[b - 1][2]: cv2.line(p, tuple((k[a - 1][:2] * z).astype(int)), tuple((k[b - 1][:2] * z).astype(int)), (60, 60, 255) if NAMES[b - 1].startswith("left") else (255, 140, 0), 1, cv2.LINE_AA)
        t = np.zeros((320, 300, 3), np.uint8); t[:p.shape[0], :p.shape[1]] = p[:300, :300]; cv2.putText(t, i["file_name"][:-4], (3, 315), 0, .45, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
    while len(tiles) % 8: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(HERE / "work/check.jpg"), np.vstack([np.hstack(tiles[j:j + 8]) for j in range(0, len(tiles), 8)]))
