"""Build the two training sets and the evaluation set for the "is an unlabelled joint skipped?" experiment. No network.

    cd training/exp_unlabelled && uv run --with matplotlib python build.py

Labels follow training/recipe.md (its rules are run by training/inventory.py, imported, nothing in training/ is written). Writes data/ (git-ignored):
  data/{a,b}/{train,valid,test}   COCO keypoints, one _annotations.coco.json per folder; same file names in A and B
  data/eval                                    never sent to a project: Pulisic, and the Ronaldo training pictures whose HEAD is unlabelled in B
and manifest.json, counts.json here (tracked; no footage in them). data/c is A without the pictures whose head is unlabelled in B.
"""
import collections, hashlib, json, random, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent))
import cv2                      # noqa: E402
import numpy as np              # noqa: E402
import inventory as I           # noqa: E402  (also puts pipeline/ronaldo/auto and experiments/body/baseline/sam3d on the path)
from shared import EDGES, NAMES, dump, sha   # noqa: E402

assert NAMES == I.NAMES
JOINT = "head"                  # the joint under test, see plan.md
SEED = 20261222
MAX_LEFT_OUT = 2                # recipe section 5, option C: only pictures with at most 2 joints left out
VALID, GAP = (0.18, 0.26), 0.041   # seconds from contact: one block of moments, every shot of them; pictures within GAP of it are not trained on: they are the test split Roboflow asks for
PAD, SHIFT, SCALE, BOX_PAD = 0.25, 0.08, (0.9, 1.2), 0.15     # tight crop and label box, recipe section 2 and training/dataset/build_pulisic.py
QUALITY, QUALITY_C = (92, 93), (91, 94)      # JPEG qualities; see qualities()
W, H = 1920, 1080
VIDEO = {"ronaldo": ROOT / "video/Nt8198a0acA/source.f616.mp4", "pulisic": ROOT / "video/pulisic-bicycle-kick.mp4"}


def pictures():
    """-> [{clip, id, shot, frame, t, height, joints: {name: (x, y, v)}, all: every fitted joint, outline: box in frame pixels, block}]"""
    rows, pics = [], []
    I.ronaldo(rows, pics); I.pulisic(rows, pics)
    height, entry, mask = {}, {}, {}
    for p in I.TF.load()[0]:
        k = "ronaldo", p["e"]["id"]; entry[k] = p["e"]; height[k] = float(p["H"]); mask[k] = I.TF.root(p["e"]["shot"]) / "crops" / f"{k[1]}_mask.png"
    D = I.FK.load()
    for i, o in enumerate(D["offs"]):
        for v, view in enumerate(I.FK.VIEWS):
            e = D["ents"][view, o]; k = "pulisic", e["id"]; entry[k] = dict(e, t=o / 60); height[k] = float(D["H"][i, v]); mask[k] = ROOT / "experiments/body/baseline/sam3d/out_kick/crops" / f"{e['id']}_mask.png"
    by = collections.defaultdict(list)
    for r in rows: by[r["clip"], r["id"]].append(r)
    out = []
    for p in pics:
        k = p["clip"], p["id"]
        if p.get("drop"): continue
        js = {r["joint"]: (0.0, 0.0, 0) if r["reasons"] else (r["x"], r["y"], 1 if r["occluded"] else 2) for r in by[k]}
        e = entry[k]; s = e.get("zoom") or 1.0
        ys, xs = np.nonzero(cv2.imread(str(mask[k]), 0) > 127)
        outline = [xs.min() / s + e["crop"][0], ys.min() / s + e["crop"][1], (xs.max() + 1) / s + e["crop"][0], (ys.max() + 1) / s + e["crop"][1]]
        out.append(dict(clip=k[0], id=k[1], shot=p["shot"], frame=p["frame"], t=round(float(e["t"]), 4), height=round(height[k], 1), joints=js,
                        all=[(r["x"], r["y"]) for r in by[k]], outline=outline, left_out=sum(v[2] == 0 for v in js.values()), src=e, mask=mask[k]))
    return out


def crop_of(p):
    """Tight crop around the fitted body and the outline, shifted and scaled a little (seeded by the picture), clipped to the frame."""
    pts = np.array([q for q in p["all"] if 0 <= q[0] < W and 0 <= q[1] < H] + [p["outline"][:2], p["outline"][2:]])
    lo, hi = pts.min(0), pts.max(0); w, h = hi - lo; r = random.Random(f"{SEED}/{p['clip']}/{p['id']}")
    cw, ch = w * (1 + 2 * PAD), h * (1 + 2 * PAD); cx, cy = (lo + hi) / 2 + [r.uniform(-SHIFT, SHIFT) * cw, r.uniform(-SHIFT, SHIFT) * ch]
    s = r.uniform(*SCALE); cw, ch = cw * s, ch * s
    return [int(max(0, np.floor(cx - cw / 2))), int(max(0, np.floor(cy - ch / 2))), int(min(W, np.ceil(cx + cw / 2))), int(min(H, np.ceil(cy + ch / 2)))]


def label(p, c):
    """-> (16 [x, y, v] in crop pixels, box). The box is the outline and the labelled joints padded 15 %; it is made before any joint is dropped for B."""
    k = []
    for n in NAMES:
        x, y, v = p["joints"][n]; x, y = round(x - c[0], 2), round(y - c[1], 2)
        k.append([x, y, v] if v and 0 <= x < c[2] - c[0] and 0 <= y < c[3] - c[1] else [0, 0, 0])
    pts = np.array([q[:2] for q in k if q[2]] + [[p["outline"][0] - c[0], p["outline"][1] - c[1]], [p["outline"][2] - c[0], p["outline"][3] - c[1]]])
    lo, hi = pts.min(0), pts.max(0); d = BOX_PAD * (hi - lo); lo = np.maximum(lo - d, 0); hi = np.minimum(hi + d, [c[2] - c[0], c[3] - c[1]])
    return k, [round(float(v), 2) for v in (*lo, *(hi - lo))]


def qualities(name):
    """JPEG qualities for the picture's A and B file. Which of the two gets 92 is drawn per picture, so neither set is systematically sharper."""
    q = list(QUALITY); random.Random(f"{SEED}/quality/{name}").shuffle(q)
    return dict(a=q[0], b=q[1], c=random.Random(f"{SEED}/quality c/{name}").choice(QUALITY_C))


def pixels(path):
    im = cv2.imread(str(path)); return im, hashlib.sha256(im.tobytes() + str(im.shape).encode()).hexdigest()


def write_set(folder, items, which):
    folder.mkdir(parents=True); images, anns = [], []
    for i, it in enumerate(items, 1):
        k = it["b"] if which == "b" else it["a"]; w, h = it["im"].shape[1], it["im"].shape[0]
        assert cv2.imwrite(str(folder / it["name"]), it["im"], [cv2.IMWRITE_JPEG_QUALITY, it["q"].get(which, 92)])
        p = it["p"]
        images.append(dict(id=i, file_name=it["name"], width=w, height=h, clip=p["clip"], shot=p["shot"], video_frame=p["frame"], t=p["t"], player_height_px=p["height"], crop_box=it["crop"]))
        anns.append(dict(id=i, image_id=i, category_id=1, iscrowd=0, keypoints=[v for q in k for v in q], num_keypoints=sum(q[2] > 0 for q in k), bbox=it["box"], area=round(it["box"][2] * it["box"][3], 1)))
    cat = dict(id=1, name="player", supercategory="person", keypoints=NAMES, skeleton=[[NAMES.index(a) + 1, NAMES.index(b) + 1] for a, b in EDGES])
    dump(folder / "_annotations.coco.json", dict(images=images, annotations=anns, categories=[cat]))


def main():
    P = pictures(); test = {int(f) for f in I.json.loads((ROOT / "training/dataset/ronaldo_test/marks_frame.json").read_text())["frames"]}
    ron = [p for p in P if p["clip"] == "ronaldo" and p["left_out"] <= MAX_LEFT_OUT]; pul = [p for p in P if p["clip"] == "pulisic"]
    assert not any(p["frame"] in test for p in ron)
    split = {}
    for p in ron:
        split[p["id"]] = "valid" if VALID[0] <= p["t"] <= VALID[1] else "test" if VALID[0] - GAP <= p["t"] <= VALID[1] + GAP else "train"
    caps = {k: (cv2.VideoCapture(str(v)), [-1]) for k, v in VIDEO.items()}; items, agree = [], []
    for p in sorted([p for p in ron ] + pul, key=lambda p: (p["clip"], p["frame"])):
        cap, pos = caps[p["clip"]]
        if pos[0] != p["frame"]: cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
        ok, im = cap.read(); assert ok, p["id"]; pos[0] = p["frame"] + 1
        c = p["src"]["crop"]; old = cv2.imread(str(p["mask"]).replace("_mask.png", ".jpg")); new = cv2.resize(im[c[1]:c[3], c[0]:c[2]], old.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        agree.append((float(np.abs(old.astype(float) - new).mean()), p["id"]))          # the crop the body fit used must be this same video frame
        crop = crop_of(p); k, box = label(p, crop); name = f"{p['clip']}_{p['id'].replace('+', 'p').replace('-', 'm')}.jpg"
        items.append(dict(p=p, name=name, crop=crop, im=im[crop[1]:crop[3], crop[0]:crop[2]].copy(), a=k, b=k, box=box, q=qualities(name), cut=sum(v[2] > 0 for v in p["joints"].values()) - sum(q[2] > 0 for q in k)))
    assert max(agree)[0] < 6, max(agree)
    j = NAMES.index(JOINT); train = [it for it in items if split.get(it["p"]["id"]) == "train"]; valid, tests = ([it for it in items if split.get(it["p"]["id"]) == s] for s in ("valid", "test"))
    assert all(it["a"][j][2] for it in train); hidden, r = set(), random.Random(SEED)
    for s in I.TF.FIVE:             # half of each shot, so that no camera ends up mostly labelled or mostly not (an odd shot is rounded up or down)
        can = sorted(it["name"] for it in train if it["p"]["shot"] == s); hidden |= set(r.sample(can, (len(can) + len(hidden) % 2) // 2))
    for it in train:
        if it["name"] in hidden: it["b"] = [[0, 0, 0] if i == j else q for i, q in enumerate(it["a"])]
    shutil.rmtree(DATA, ignore_errors=True)
    for w in "ab": write_set(DATA / w / "train", train, w); write_set(DATA / w / "valid", valid, w); write_set(DATA / w / "test", tests, w)
    for s, its in (("train", [it for it in train if it["name"] not in hidden]), ("valid", valid), ("test", tests)): write_set(DATA / "c" / s, its, "c")
    evals = [it for it in items if it["p"]["clip"] == "pulisic"] + [it for it in train if it["name"] in hidden]
    write_set(DATA / "eval", evals, "eval")

    # the pictures of A and B must differ once decoded, and by nothing that matters
    diff, seen = [], collections.Counter()
    for s, its in (("train", train), ("valid", valid), ("test", tests)):
        for it in its:
            (x, hx), (y, hy) = pixels(DATA / "a" / s / it["name"]), pixels(DATA / "b" / s / it["name"]); seen[hx] += 1; seen[hy] += 1
            if (DATA / "c" / s / it["name"]).exists(): seen[pixels(DATA / "c" / s / it["name"])[1]] += 1
            d = np.abs(x.astype(int) - y); diff.append((float(d.mean()), int(d.max())))
    assert max(seen.values()) == 1, "two uploaded pictures have the same pixels"
    lab = lambda its, w: sum(q[2] > 0 for it in its for q in it[w])
    counts = dict(joint=JOINT, seed=SEED, ronaldo_usable=sum(p["clip"] == "ronaldo" for p in P), at_most_two_left_out=len(ron), train=len(train), valid=len(valid), c_train=len(train) - len(hidden), test=len(tests),
                  labelled_joints=dict(a_train=lab(train, "a"), b_train=lab(train, "b"), valid=lab(valid, "a"), test=lab(tests, "a")), joint_labelled_in_train=dict(a=sum(it["a"][j][2] > 0 for it in train), b=sum(it["b"][j][2] > 0 for it in train)),
                  joint_set_to_v0_in_b=len(hidden), joint_flag_2_in_a_train=sum(it["a"][j][2] == 2 for it in train), other_v0_joints_in_both_train=sum(q[2] == 0 for it in train for q in it["a"]),
                  labels_cut_by_the_crop=sum(it["cut"] for it in items), eval=dict(collections.Counter(it["p"]["clip"] for it in evals)), eval_joint_labelled=sum(it["a"][j][2] > 0 for it in evals),
                  a_b_pixels=dict(mean_abs_grey_levels=round(float(np.mean([d[0] for d in diff])), 3), worst_picture_mean=round(max(d[0] for d in diff), 3), largest_single_pixel=max(d[1] for d in diff), a_at_92=sum(it["q"]["a"] == 92 for it in train + valid + tests)),
                  shots={s: sum(it["p"]["shot"] == s for it in train) for s in I.TF.FIVE}, hidden_by_shot={s: sum(it["p"]["shot"] == s and it["name"] in hidden for it in train) for s in I.TF.FIVE},
                  crop_sides_px=[int(np.percentile([max(it["im"].shape[:2]) for it in train], q)) for q in (0, 50, 100)], video_check_worst_mean_diff=round(max(agree)[0], 2))
    dump(HERE / "counts.json", counts)
    dump(HERE / "manifest.json", dict(joint=JOINT, seed=SEED, hidden_in_b=sorted(hidden), train=sorted(it["name"] for it in train), valid=sorted(it["name"] for it in valid), test=sorted(it["name"] for it in tests), eval=sorted(it["name"] for it in evals),
                                      annotations_sha256={str(p.relative_to(DATA)): sha(p) for p in sorted(DATA.rglob("*.json"))}))
    sheet(train, hidden, evals); print(json.dumps(counts, indent=1))


def sheet(train, hidden, evals):
    """data/check.jpg: labels drawn on 24 pictures (green ring = the tested joint)."""
    tiles = []
    for it in random.Random(1).sample(train, 12) + random.Random(2).sample([e for e in evals if e["p"]["clip"] == "pulisic"], 12):
        s = 300 / max(it["im"].shape[:2]); im = cv2.resize(it["im"], None, fx=s, fy=s)
        for a, b in EDGES:
            u, v = it["a"][NAMES.index(a)], it["a"][NAMES.index(b)]
            if u[2] and v[2]: cv2.line(im, tuple(int(z * s) for z in u[:2]), tuple(int(z * s) for z in v[:2]), (0, 0, 255) if "left" in a + b else (255, 120, 0), 1, cv2.LINE_AA)
        q = it["a"][NAMES.index(JOINT)]
        if q[2]: cv2.circle(im, (int(q[0] * s), int(q[1] * s)), 6, (0, 255, 0), 2)
        x, y, w, h = (int(z * s) for z in it["box"]); cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 1)
        t = np.zeros((300, 300, 3), np.uint8); im = im[:300, :300]; t[:im.shape[0], :im.shape[1]] = im
        cv2.putText(t, it["name"][:-4] + (" B:v0" if it["name"] in hidden else ""), (3, 294), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(t)
    cv2.imwrite(str(DATA / "check.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 24, 6)]))


if __name__ == "__main__":
    main()
