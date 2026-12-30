"""Run C's training set with the labels a person checked. No network.
    pipeline/workflow/.venv/bin/python -B training/labels/export.py --unseen-flagged --sides-checked --order <training/pose_finetunes/v5/build.py's ORDER> --out training/pose_finetunes/v10/work/export
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/build.py      -> work/data, manifest.json (what differs from run C): the set of trainings a and b
    The same two with the frozen copy of his final labels (export.py --corrections training/pose_finetunes/v10/work/c/corrections --out training/pose_finetunes/v10/work/c/export), then build.py c -> work/c/data, manifest_c.json"""
import collections, copy, hashlib, json, shutil, sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; C = ROOT / "training/pose_finetunes/v7"; FINAL = sys.argv[1:] == ["c"]; W = HERE / ("work/c" if FINAL else "work"); DATA = W / "data"; SPLITS = ("train", "valid", "test"); Q1, Q2 = (100, 83) if FINAL else (99, 92)
WRONG = {"pulisic_closeup_04367", "yfb_6_02100", "pulisic_low_03642", "yfb_2_00927", "pfof_5_02600"}      # a joint is known to be misplaced and not fixed
load = lambda p: json.loads(Path(p).read_text()); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); px = lambda f: hashlib.sha256(cv2.imread(str(f)).tobytes()).hexdigest()
FACE = ("left_eye", "right_eye", "left_ear", "right_ear")

if __name__ == "__main__":
    P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; COR = {f.stem: load(f) for f in ((W if FINAL else ROOT / "training/labels") / "corrections").glob("*.json")}; MC = load(C / "manifest.json"); PROP = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}
    e = load(W / "export/train/_annotations.coco.json"); names = [n.replace("big_", "") for n in e["categories"][0]["keypoints"]]; ims = {i["id"]: i for i in e["images"]}; EX = {ims[a["image_id"]]["file_name"][:-4]: {n: a["keypoints"][3 * t:3 * t + 3] for t, n in enumerate(names)} for a in e["annotations"]}
    tag = {i for i, c in COR.items() if any("wrong place" in a["what"] for a in c["actions"])}; assert tag == WRONG - {"pfof_5_02600"}, tag; WRONG = {i for i in tag if COR[i]["status"] != "done"} if FINAL else WRONG      # pfof_5_02600: its wrist was fixed since, and it never had that mark
    diff, n, out = collections.defaultdict(dict), collections.Counter(), dict(project="kick-pose-v10c" if FINAL else "kick-pose-v10", joints=MC["joints"], files={}, totals={}, clips={}, flags={}, annotations_sha256={}); shutil.rmtree(DATA, ignore_errors=True)
    for s in SPLITS:
        d = load(C / "work/data" / s / "_annotations.coco.json"); assert sha(C / "work/data" / s / "_annotations.coco.json") == MC["annotations_sha256"][s]; N = d["categories"][0]["keypoints"]; (DATA / s).mkdir(parents=True); keep, notes = [], []; an = {a["image_id"]: a for a in d["annotations"]}
        for im in d["images"]:
            i = im["file_name"][:-4].removeprefix("copy_"); a = copy.deepcopy(an[im["id"]]); c = COR.get(i) or {}; done = c.get("status") == "done"; sides = (c.get("sides") or {}).get("status")
            why = "known misplaced joint" if i in WRONG else "dropped by him" if c.get("status") == "dropped" else "cannot tell the sides" if sides == "dropped" and not done else None
            if why:
                if s == "test": raise SystemExit("a test copy would be left out: " + i)
                diff["left_out"].setdefault(why, []).append(i); continue
            assert i in EX, i; was = {j: a["keypoints"][3 * t:3 * t + 3] for t, j in enumerate(N)}; new = {}
            for j in N:
                q = (c.get("joints") or {}).get(j); his = done and q["by"] == "moved"
                new[j] = was[j] if j in FACE and not his else EX[i][j]
                if j not in FACE and not (done or sides): assert max(abs(x - y) for x, y in zip(new[j], was[j])) < .02 or i in {k for k, _, _ in MC["sides_exchanged"]}, (i, j)
            changed = [j for j in N if new[j][2] != was[j][2] or max(abs(new[j][0] - was[j][0]), abs(new[j][1] - was[j][1])) > .02 * bool(new[j][2] and was[j][2]) and new[j][2] and was[j][2]]
            if s != "test":
                n["joints_compared"] += 17; kind = "corrected" if done else "sides"
                for j in changed:
                    v = "%s: %s" % (kind, "now not labelled" if not new[j][2] else "now hidden" if new[j][2] == 1 else "moved or renamed" if was[j][2] else "newly labelled"); n[v] += 1; diff["joints_changed"].setdefault(i, []).append([j, v])
                if done: diff["corrected"].setdefault(P[i]["clip"], []).append(i)
                if sides == "done" and any(c["sides"]["swapped"].values()): diff["swapped_by_him"][i] = c["sides"]["swapped"]
            a["keypoints"] = [v for j in N for v in new[j]]; a["num_keypoints"] = sum(v > 0 for v in a["keypoints"][2::3])
            if done or FINAL and changed:      # make the box larger only for a joint he moved
                x, y, w, h = a["bbox"]; b = [x, y, x + w, y + h]; o = list(b)
                for j in N:
                    if new[j][2] and j in changed and new[j][:2] != was[j][:2]: b = [min(b[0], new[j][0]), min(b[1], new[j][1]), max(b[2], new[j][0]), max(b[3], new[j][1])]
                if b != o: diff["box_made_larger"][i] = [round(v, 1) for v in o + b]; a["bbox"] = [round(v, 2) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1])]; a["area"] = round((b[2] - b[0]) * (b[3] - b[1]), 1)
            keep.append(im); notes.append(a); p = cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))); assert p.shape[:2] == (im["height"], im["width"]); cv2.imwrite(str(DATA / s / im["file_name"]), p, [cv2.IMWRITE_JPEG_QUALITY, Q2 if s == "test" else Q1])
        f = DATA / s / "_annotations.coco.json"; f.write_text(json.dumps(dict(images=keep, annotations=notes, categories=d["categories"]), indent=1)); out["files"][s] = sorted(q["file_name"] for q in keep); out["totals"][s] = len(keep); out["annotations_sha256"][s] = sha(f)
        out["clips"][s] = dict(collections.Counter(P[q["file_name"][:-4].removeprefix("copy_")]["clip"] for q in keep)); out["flags"][s] = {str(v): sum(a["keypoints"][2::3].count(v) for a in notes) for v in (0, 1, 2)}
    # run C's six 3D side fixes: what became of each
    diff["run_C_3d_side_fixes"] = {i: "left out" if any(i in v for v in diff["left_out"].values()) else "he swapped the same joints" if i not in diff["joints_changed"] else "he swapped more: %s" % sorted(j for j, _ in diff["joints_changed"][i]) for i, _, _ in MC["sides_exchanged"]}
    # nothing held out may be here: by name, by split, by (video, frame), by pixels
    mine = {f[:-4].removeprefix("copy_") for s in SPLITS for f in out["files"][s]}; assert mine <= {f[:-4].removeprefix("copy_") for s in SPLITS for f in MC["files"][s]}; assert all(P[i]["split"] == "train" and P[i]["clip"] != "yamal" and not i.startswith("pulisic_front") for i in mine)
    V = {p["clip"]: p["video"] for p in P.values()}; held = {(V["pulisic"], f["frame"]) for f in load(ROOT / "handmarks/frames.json")["frames"]} | {(V["pulisic"], i["video_frame"]) for i in load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]} | {(V["ronaldo"], int(f)) for f in load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]} | {(p["video"], p["frame"]) for p in P.values() if p["split"] == "test"}
    assert not {(P[i]["video"], P[i]["frame"]) for i in mine} & held; out["held_out_check"] = dict(held_out_frames=len(held), shared=0, all_among_run_Cs_checked_pictures=True, note="run C's 321 were also compared by picture content (training/pose_finetunes/v5/manifest.json)")
    old = {px(f) for g in [*ROOT.glob("training/**/work/data"), HERE / "work/c/data"] if g != DATA for f in g.rglob("*.jpg")} | {px(f) for f in (ROOT / "training/exp_unlabelled/data").rglob("*.jpg")}; fresh = {px(f) for f in DATA.rglob("*.jpg")}; assert len(fresh) == sum(out["totals"].values()) and not fresh & old, "same pixels twice or as an earlier upload"
    out["difference_from_run_C"] = dict(counts=dict(n), **diff); (HERE / ("manifest_c.json" if FINAL else "manifest.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps({k: v for k, v in out.items() if k not in ("files", "joints", "difference_from_run_C")}, indent=1)); print({k: v for k, v in diff.items() if k != "joints_changed"}, n, {k: len(v) for k, v in diff["joints_changed"].items()})
