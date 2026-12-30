"""Write the training pictures as a COCO keypoint dataset. Nothing is uploaded. From the project folder:

    pipeline/workflow/.venv/bin/python -B training/labels/export.py [--out DIR] [--order name,name,...] [--neck] [--unseen-flagged | --only-checked] [--sides-checked]

Only split "train". Left out: dropped pictures and, unless --unseen-flagged, flagged pictures he has not accepted.
--only-checked: only pictures a person confirmed or corrected; also prints how many there are per clip and split (test pictures are counted, never written).
--sides-checked: use the left/right answers of the sides check on top of the proposals, and leave out pictures where he could not tell.
A flagged picture still needs --unseen-flagged: the sides check says nothing about positions.
Flags: 2 seen, 1 hidden but placed, 0 not labelled (not in the picture). --neck adds the middle of the shoulders at the end.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # select.py would hide Python's own "select"
import argparse  # noqa: E402
import json  # noqa: E402

import cv2  # noqa: E402

SMALL = ("left_small_toe", "right_small_toe")               # as the model gave them, never corrected: only if named in --order
BONES = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")] + [(s + "_" + a, s + "_" + b) for s in ("left", "right") for a, b in (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("ankle", "big_toe"))]


def main():
    prop = json.loads((HERE / "proposals.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "work/export")
    ap.add_argument("--order", default=",".join(prop["names"]))
    ap.add_argument("--neck", action="store_true")
    ap.add_argument("--unseen-flagged", action="store_true")
    ap.add_argument("--only-checked", action="store_true")
    ap.add_argument("--sides-checked", action="store_true")
    ap.add_argument("--corrections", type=Path, default=HERE / "corrections")
    a = ap.parse_args()
    order = a.order.split(",") + ["neck"] * (a.neck and "neck" not in a.order.split(","))
    if set(order) - set(prop["names"]) - {"neck", *SMALL} or len(set(order)) != len(order):
        ap.error("--order takes each of these at most once: %s, neck, %s" % (", ".join(prop["names"]), ", ".join(SMALL)))
    pics = {p["id"]: p for p in json.loads((HERE / "pictures.json").read_text())["pictures"]}
    (a.out / "train").mkdir(parents=True, exist_ok=True)
    for old in (a.out / "train").glob("*"):
        old.unlink()
    images, notes, count, checked, sided = [], [], {}, {}, {}
    for q in prop["pictures"]:
        p, n = pics[q["id"]], count.setdefault(q["clip"], dict(written=0, looked_at=0, dropped=0, flagged_not_looked_at=0, test=0))
        f = a.corrections / (q["id"] + ".json")
        c = json.loads(f.read_text()) if f.exists() else None
        done = bool(c and c["status"] == "done")
        checked[q["clip"], p["split"]] = checked.get((q["clip"], p["split"]), 0) + done
        if p["split"] != "train":
            n["test"] += 1
            continue
        if c and c["status"] == "dropped":
            n["dropped"] += 1
            continue
        s = (c or {}).get("sides") if a.sides_checked and not done else None
        side = bool(s and s["status"] == "done")
        if s and s["status"] != "open":
            t = sided.setdefault(q["clip"], dict(checked=0, swapped=0, cannot_tell=0, written=0))
            t["checked" if side else "cannot_tell"] += 1
            t["swapped"] += side and any(s["swapped"].values())
            if not side:
                continue
        if a.only_checked and not done:
            continue
        if q["queue"] == "flagged" and not done and not a.unseen_flagged:
            n["flagged_not_looked_at"] += 1
            continue
        joints = {k: (j["xy"], {"seen": 2, "hidden": 1, "absent": 0, "unsure": 0}[j["state"]]) for k, j in c["joints"].items()} if done or side else {k: (j["xy"], 2) for k, j in q["joints"].items()}
        if "left_shoulder" in joints and "right_shoulder" in joints:
            (l, u), (r, w) = joints["left_shoulder"], joints["right_shoulder"]
            joints["neck"] = ([(l[0] + r[0]) / 2, (l[1] + r[1]) / 2], min(u, w))
        for name, j in q.get("extra", {}).items():
            if (done or side) and ((c.get("sides") or {}).get("swapped") or {}).get("legs"):      # its names were exchanged in the sides check
                name = name.replace("left", "@").replace("right", "left").replace("@", "right")
            foot = [name.split("_")[0] + x for x in ("_ankle", "_big_toe", "_heel")]
            if not done or all(c["joints"].get(x, {}).get("by") == "confirmed" for x in foot):      # he moved this foot: the model's small toe no longer fits
                joints[name] = (j["xy"], 2)
        W, H = p["sent"]
        at = lambda v: ((v[0] - p["crop"][0] + 0.5) * p["scale"], (v[1] - p["crop"][1] + 0.5) * p["scale"])      # noqa: E731  pixel edges: 0 is the left edge
        k = []
        for name in order:
            xy, v = joints.get(name, ((0, 0), 0))
            x, y = at(xy)
            k += [round(x, 2), round(y, 2), v] if v and 0 <= x <= W and 0 <= y <= H else [0, 0, 0]
        # his box: around the stored box and every labelled joint, with a little room
        (x0, y0), (x1, y1) = at(p["box"][:2]), at(p["box"][2:])
        if done:
            X, Y = [k[i] for i in range(0, len(k), 3) if k[i + 2]], [k[i + 1] for i in range(0, len(k), 3) if k[i + 2]]
            if X:
                m = 0.06 * max(max(X) - min(X), max(Y) - min(Y))
                x0, y0, x1, y1 = min(X) - m, min(Y) - m, max(X) + m, max(Y) + m
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        name = q["id"] + ".jpg"
        cv2.imwrite(str(a.out / "train" / name), cv2.imread(str(HERE / "crops" / (q["id"] + ".png"))), [cv2.IMWRITE_JPEG_QUALITY, 95])
        images.append(dict(id=len(images), file_name=name, width=W, height=H, extra=dict(clip=q["clip"], shot=p["shot"], frame=p["frame"], looked_at=done, sides_checked=side)))
        notes.append(dict(id=len(notes), image_id=images[-1]["id"], category_id=1, bbox=[round(v, 2) for v in (x0, y0, x1 - x0, y1 - y0)], area=round((x1 - x0) * (y1 - y0), 1),
                          iscrowd=0, keypoints=k, num_keypoints=sum(v > 0 for v in k[2::3])))
        n["written"] += 1
        n["looked_at"] += done
        if side:
            sided[q["clip"]]["written"] += 1
    cat = dict(id=1, name="kicker", supercategory="person", keypoints=order, skeleton=[[order.index(x) + 1, order.index(y) + 1] for x, y in BONES if x in order and y in order])
    (a.out / "train/_annotations.coco.json").write_text(json.dumps(dict(info=dict(description="kicker joints, proposed by models and corrected by hand"), licenses=[], images=images, annotations=notes, categories=[cat])))
    for clip, n in count.items():
        print(clip, n)
    if a.sides_checked:
        for clip, t in sorted(sided.items()):
            print("only the sides checked by hand: %s %s" % (clip, t))
    if a.only_checked or a.sides_checked:
        for (clip, split), k in sorted(checked.items()):
            print("fully checked by hand: %s %s %d" % (clip, split, k))
    print("%d pictures, %d joints each" % (len(images), len(order)))


if __name__ == "__main__":
    main()
