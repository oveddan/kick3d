"""Compare the by-eye marks with the vision model's marks (run after mark_model.py).

  uv run -q python training/dataset/ronaldo_test/compare.py [--model-file model_marks/model_marks.json] [--out compare]

Per joint: distance between the two marks in crop pixels and as % of his height (player_height_px in the COCO image entry).
A joint is "agreed" when both placed it (v > 0), the distance is under 4% of his height, and the sides match: for a left/right joint
the model's point is nearer to the by-eye point of the same side than to the by-eye point of the opposite side.
Writes (under training/dataset/ronaldo_test/compare/):
  agreed.coco.json     the test set with only agreed joints kept (position = mean of the two marks, v = by-eye v); the others 0,0,0
  disagreements.json   every joint that is not agreed, with the reason
  summary.json         per joint and per shot: how many agreed, median distance in % of height
  review10.jpg         10 pictures for a person to glance at: the 5 with most disagreement, then 5 random (seeded).
                       By-eye marks filled dots with skeleton (his left red, his right blue), model marks hollow rings, yellow line between them.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import EDGES, IDX, J, draw  # noqa: E402

AGREE = 0.04
OPP = {n: n.replace("left", "right") if n.startswith("left") else n.replace("right", "left") for n in J if n.startswith(("left", "right"))}


def compare(coco, model):
    rows, dis = [], []
    anns = {a["image_id"]: a for a in coco["annotations"]}
    for im in coco["images"]:
        eye = np.array(anns[im["id"]]["keypoints"], float).reshape(-1, 3)
        mj = model.get(im["file_name"], {}).get("joints")
        ph = im["player_height_px"]
        for n in J:
            e = eye[IDX[n]]
            m = mj.get(n) if mj else None
            r = {"file": im["file_name"], "shot": im["shot"], "frame": im["video_frame"], "joint": n, "eye_v": int(e[2]),
                 "model_v": int(m["v"]) if m else None, "dist_px": None, "dist_pct": None, "same_side": None, "agreed": False}
            if not mj: r["reason"] = "model gave no answer for this picture"
            elif e[2] == 0 and m["v"] == 0: r["reason"] = "neither placed it"
            elif e[2] == 0 or m["v"] == 0: r["reason"] = "only one placed it"
            else:
                mp = np.array([m["x"], m["y"]]); d = float(np.linalg.norm(mp - e[:2]))
                r["dist_px"], r["dist_pct"] = round(d, 1), round(100 * d / ph, 2)
                same = True
                if n in OPP and eye[IDX[OPP[n]], 2] > 0:
                    same = d <= float(np.linalg.norm(mp - eye[IDX[OPP[n]], :2]))
                r["same_side"] = same
                r["agreed"] = bool(same and d < AGREE * ph)
                if not r["agreed"]: r["reason"] = "left/right swapped" if not same else f"{r['dist_pct']}% of height apart"
            rows.append(r)
            if not r["agreed"] and r.get("reason") != "neither placed it": dis.append(r)
    return rows, dis


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default=str(HERE / "test/_annotations.coco.json"))
    ap.add_argument("--model-file", default=str(HERE / "model_marks/model_marks.json"))
    ap.add_argument("--images", default=str(HERE / "test"))
    ap.add_argument("--out", default=str(HERE / "compare"))
    a = ap.parse_args(argv)
    coco = json.load(open(a.coco)); model = json.load(open(a.model_file))["images"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, dis = compare(coco, model)

    # agreed-label COCO
    agreed = json.loads(json.dumps(coco)); key = {(r["file"], r["joint"]): r for r in rows}
    files = {im["id"]: im["file_name"] for im in agreed["images"]}
    for an in agreed["annotations"]:
        k = np.array(an["keypoints"], float).reshape(-1, 3); fn = files[an["image_id"]]; mj = model.get(fn, {}).get("joints", {})
        for n in J:
            if key[(fn, n)]["agreed"]:
                k[IDX[n], :2] = np.round((k[IDX[n], :2] + [mj[n]["x"], mj[n]["y"]]) / 2, 1)
            else:
                k[IDX[n]] = 0
        an["keypoints"] = [float(x) if i % 3 < 2 else int(x) for i, x in enumerate(k.reshape(-1))]
        an["num_keypoints"] = int((k[:, 2] > 0).sum())
    agreed["info"]["description"] += "; only joints where the by-eye mark and the vision model agree (under 4% of his height, same side)"
    json.dump(agreed, open(out / "agreed.coco.json", "w"), indent=1)
    json.dump(dis, open(out / "disagreements.json", "w"), indent=1)

    # summary
    both = [r for r in rows if r["dist_pct"] is not None]
    summ = {"pictures": len(coco["images"]), "pictures_with_model_answer": len([1 for im in coco["images"] if im["file_name"] in model]),
            "joints_agreed": sum(r["agreed"] for r in rows), "joints_marked_by_both": len(both),
            "left_right_swaps": sum(r["same_side"] is False for r in rows), "per_joint": {}, "per_shot": {}}
    for n in J:
        rr = [r for r in both if r["joint"] == n]
        summ["per_joint"][n] = {"both": len(rr), "agreed": sum(r["agreed"] for r in rr),
                                "median_pct": round(float(np.median([r["dist_pct"] for r in rr])), 2) if rr else None}
    for s in sorted({r["shot"] for r in rows}):
        rr = [r for r in both if r["shot"] == s]
        summ["per_shot"][s] = {"both": len(rr), "agreed": sum(r["agreed"] for r in rr),
                               "median_pct": round(float(np.median([r["dist_pct"] for r in rr])), 2) if rr else None}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)

    # review sheet: 5 most disagreement (count of non-agreed placed joints, then mean distance), 5 random from the rest
    score = {}
    for im in coco["images"]:
        rr = [r for r in rows if r["file"] == im["file_name"] and r.get("reason") != "neither placed it"]
        score[im["file_name"]] = (sum(not r["agreed"] for r in rr), np.mean([r["dist_pct"] or 0 for r in rr]))
    worst = sorted(score, key=lambda f: score[f], reverse=True)[:5]
    rest = [f for f in sorted(score) if f not in worst]
    pick = worst + random.Random(10).sample(rest, min(5, len(rest)))
    anns = {an["image_id"]: an for an in coco["annotations"]}; byname = {im["file_name"]: im for im in coco["images"]}
    tiles, cell = [], 360
    for i, fn in enumerate(pick):
        im = cv2.imread(str(Path(a.images) / fn)); h, w = im.shape[:2]; sc = cell / max(h, w)
        im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        eye = np.array(anns[byname[fn]["id"]]["keypoints"], float).reshape(-1, 3)
        mk = [[model[fn]["joints"][n]["x"] or 0, model[fn]["joints"][n]["y"] or 0, model[fn]["joints"][n]["v"]] for n in J] if fn in model else [[0, 0, 0]] * 16
        for n in J:
            e, m = eye[IDX[n]], mk[IDX[n]]
            if e[2] > 0 and m[2] > 0 and not [r for r in rows if r["file"] == fn and r["joint"] == n][0]["agreed"]:
                cv2.line(im, (int(e[0] * sc), int(e[1] * sc)), (int(m[0] * sc), int(m[1] * sc)), (0, 255, 255), 1, cv2.LINE_AA)
        draw(im, eye.tolist(), sc)
        col = lambda n: (0, 0, 255) if n.startswith("left") else (255, 120, 0) if n.startswith("right") else (255, 255, 255)
        for n, m in zip(J, mk):
            if m[2] > 0: cv2.circle(im, (int(m[0] * sc), int(m[1] * sc)), 6, col(n), 1, cv2.LINE_AA)
        t = np.zeros((cell + 22, cell, 3), np.uint8); t[:im.shape[0], :im.shape[1]] = im
        tag = "most disagreement" if i < 5 else "random"
        cv2.putText(t, f"{fn} ({tag}, {score[fn][0]} off)", (3, cell + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, 10, 5)])
    cv2.imwrite(str(out / "review10.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"agreed {summ['joints_agreed']} of {summ['joints_marked_by_both']} joints marked by both; "
          f"left/right swaps {summ['left_right_swaps']}; disagreements listed: {len(dis)}; review sheet: {out / 'review10.jpg'}")


if __name__ == "__main__":
    main()
