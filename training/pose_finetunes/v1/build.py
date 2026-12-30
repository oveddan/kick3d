"""Build the kick-pose-v1 pictures and labels. No network. Crops, labels, boxes and COCO layout are the experiment's own functions (training/exp_unlabelled/build.py).

    PYTHONDONTWRITEBYTECODE=1 uv run -q --no-project --with numpy --with scipy --with matplotlib --with opencv-python-headless python training/pose_finetunes/v1/build.py

Writes work/data/{train,valid,test} (to be uploaded), work/data/front (held out, never uploaded) and manifest.json.
"""
import collections, csv, json, random, shutil, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; EXP = ROOT / "training/exp_unlabelled"; DATA = HERE / "work/data"
sys.path.insert(0, str(EXP))
import cv2, numpy as np          # noqa: E402
import build as B                # noqa: E402
from shared import NAMES, sha    # noqa: E402
QUALITY = 95                     # not 91-94: Roboflow shares one annotation between pictures with the same pixels, and the experiment used those
VALID, GAP = B.VALID, B.GAP

def main():
    P = B.pictures(); test_all = {int(f) for f in json.loads((ROOT / "training/dataset/ronaldo_test/marks_frame.json").read_text())["frames"]}
    front = [p for p in P if p["clip"] == "pulisic" and p["shot"] == "front"]; use = [p for p in P if p not in front]
    dropped = {int(r["video_frame"]) for r in csv.DictReader(open(ROOT / "training/exclusions.csv")) if "test_set_frame" in r["reason"]}
    assert len(dropped) == 25 and dropped <= test_all and len(front) == 31      # the hand-marked test set has more frames; 25 of them were in the label fit
    assert not [p for p in use if p["clip"] == "ronaldo" and p["frame"] in test_all]
    assert collections.Counter(p["clip"] for p in use) == {"ronaldo": 184, "pulisic": 62}
    assert not {p["frame"] for p in front} & {p["frame"] for p in use if p["clip"] == "pulisic"}
    where = lambda p: "front" if p["shot"] == "front" and p["clip"] == "pulisic" else "valid" if VALID[0] <= p["t"] <= VALID[1] else "test" if VALID[0] - GAP <= p["t"] <= VALID[1] + GAP else "train"
    caps = {k: (cv2.VideoCapture(str(v)), [-1]) for k, v in B.VIDEO.items()}; sets, agree, order = collections.defaultdict(list), [], sorted(P, key=lambda p: (p["clip"], p["frame"]))
    for p in order:
        cap, pos = caps[p["clip"]]
        if pos[0] != p["frame"]: cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
        ok, im = cap.read(); assert ok, p["id"]; pos[0] = p["frame"] + 1
        c = p["src"]["crop"]; old = cv2.imread(str(p["mask"]).replace("_mask.png", ".jpg")); new = cv2.resize(im[c[1]:c[3], c[0]:c[2]], old.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        agree.append(float(np.abs(old.astype(float) - new).mean()))      # the crop the body fit used must be this same video frame
        crop = B.crop_of(p); k, box = B.label(p, crop); name = f"{p['clip']}_{p['id'].replace('+', 'p').replace('-', 'm')}.jpg"
        sets[where(p)].append(dict(p=p, name=name, crop=crop, im=im[crop[1]:crop[3], crop[0]:crop[2]].copy(), a=k, box=box, q=dict(v1=QUALITY)))
    assert max(agree) < 6
    shutil.rmtree(DATA, ignore_errors=True)
    for s in ("train", "valid", "test", "front"): B.write_set(DATA / s, sets[s], "v1")
    up = [f for s in ("train", "valid", "test") for f in (DATA / s).glob("*.jpg")]
    mine = [B.pixels(f)[1] for f in up]; theirs = {B.pixels(f)[1] for w in "abc" for f in (EXP / "data" / w).rglob("*.jpg")}
    assert len(set(mine)) == len(mine) == 246 and not set(mine) & theirs
    # labels must be the ones the experiment sent, wherever both have the picture
    def ann(f): d = json.loads(f.read_text()); n = {i["id"]: i["file_name"] for i in d["images"]}; return {n[a["image_id"]]: (a["keypoints"], a["bbox"]) for a in d["annotations"]}
    ours = {k: v for s in ("train", "valid", "test", "front") for k, v in ann(DATA / s / "_annotations.coco.json").items()}
    exp = {k: v for f in ("a/train", "a/valid", "a/test", "eval") for k, v in ann(EXP / "data" / f / "_annotations.coco.json").items() }
    differ = [k for k in exp if np.abs(np.array(exp[k][0]) - ours[k][0]).max() > .11 or np.abs(np.array(exp[k][1]) - ours[k][1]).max() > .11]
    lab = lambda s, j: sum(i["a"][j][2] > 0 for i in sets[s])
    m = dict(quality=QUALITY, counts={s: dict(collections.Counter(f"{i['p']['clip']} {i['p']['shot']}" for i in sets[s])) for s in sets}, totals={s: len(sets[s]) for s in sets},
             ronaldo_test_frames_held_out=sorted(dropped), ronaldo_test_set_size=len(test_all), ronaldo_test_frames_in_upload=0, feet_labelled={s: {n: lab(s, j) for j, n in enumerate(NAMES) if j >= 12} for s in sets},
             flags={s: {str(v): sum(q[2] == v for i in sets[s] for q in i["a"]) for v in (0, 1, 2)} for s in sets},
             checked_against_experiment=dict(pictures_in_both=len(exp), labels_that_differ=differ), video_check_worst_mean_diff=round(max(agree), 2),
             files={s: sorted(i["name"] for i in sets[s]) for s in sets}, annotations_sha256={s: sha(DATA / s / "_annotations.coco.json") for s in sets})
    (HERE / "manifest.json").write_text(json.dumps(m, indent=1)); print(json.dumps({k: v for k, v in m.items() if k != "files"}, indent=1))
    tiles = []
    for it in random.Random(3).sample(sets["train"], 12) + random.Random(3).sample(sets["front"], 6):
        s = 300 / max(it["im"].shape[:2]); im = cv2.resize(it["im"], None, fx=s, fy=s)
        for a, b in B.EDGES:
            u, v = it["a"][NAMES.index(a)], it["a"][NAMES.index(b)]
            if u[2] and v[2]: cv2.line(im, tuple(int(z * s) for z in u[:2]), tuple(int(z * s) for z in v[:2]), (0, 0, 255) if "left" in a + b else (255, 120, 0), 1, cv2.LINE_AA)
        t = np.zeros((300, 300, 3), np.uint8); im = im[:300, :300]; t[:im.shape[0], :im.shape[1]] = im; cv2.putText(t, it["name"][:-4], (3, 294), 0, .42, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
    cv2.imwrite(str(HERE / "work/check.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in (0, 6, 12)]))

if __name__ == "__main__": main()
