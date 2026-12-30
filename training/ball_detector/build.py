"""Labels -> COCO in folds by clip, with checks. No network.  pipeline/workflow/.venv/bin/python -B training/ball_detector/build.py
Fold f1 never sees Serie A, Bellingham or Pulisic; f2 never sees Vinicius, De Bruyne or Ronaldo; "all" has all six. Lamine Yamal is in none.
Validation is one whole kick shot of each training clip, so that no left-out clip helps to pick the best epoch.
DROP, MATCH, SPARE and NOBALL are what an AI saw on the sheets (every label was looked at once, small; doubtful ones enlarged). No person has checked them."""
import collections, hashlib, json, random, shutil, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; W = HERE / "work"; D = W / "data"; sys.path.insert(0, str(HERE)); import pick, sheet     # noqa: E402
load = lambda p: json.loads(Path(p).read_text()); FOLDS = dict(f1=("rnvd", "ronaldo", "pfof"), f2=("seriea", "yfb", "pulisic"), all=("seriea", "yfb", "pulisic", "rnvd", "ronaldo", "pfof")); VAL = {"rnvd_7", "ronaldo_pitch_level", "pfof_5", "seriea_9", "yfb_9", "pulisic_goal"}
DROP = set("""pfof_3_01935 pfof_3_01945 pfof_3_02016 pfof_3_02026 pfof_5_02508 pfof_7_03118 pfof_7_03122 pfof_7_03125 pfof_7_03129 rnvd_0_00122 rnvd_4_00618 ronaldo_high_wide_01220 ronaldo_low_02916 ronaldo_low_02917
 seriea_3_01792 seriea_9_04240 seriea_9_04260 yfb_1_00647 yfb_1_00656 yfb_2_00956 yfb_2_00963 yfb_3_01298 yfb_4_01409 yfb_5_01906 yfb_6_02175 yfb_6_02185 yfb_6_02195 yfb_6_02205 yfb_7_02239 yfb_7_02263 yfb_7_02287 yfb_7_02289
 yfb_7_02306 yfb_7_02308 yfb_8_02617 yfb_9_02862 yfb_9_02877 yfb_10_03500 pfof_0_00334 pfof_0_00366 pfof_1_01525 seriea_8_03542 seriea_8_03517 seriea_9_04225 seriea_9_04250 yfb_1_00679 yfb_5_01810""".split())
PLAY_DROP = set("pfof_play_01856 ronaldo_play_01566 ronaldo_play_01662 ronaldo_play_02088 ronaldo_play_02112 ronaldo_play_02202".split()); PLAY_RNVD = "rnvd_play_00750 rnvd_play_00755 rnvd_play_00800 rnvd_play_00805 rnvd_play_00810".split(); PLAY_NOT = {"pfof_play_00753": 3, "pfof_play_01393": 2, "pfof_play_01792": 1, "pfof_play_02803": 1, "pfof_play_02851": 1, "rnvd_play_00755": 1}      # boxes from this number on are not balls
MATCH = "ronaldo_low_02865 yfb_10_03389 yfb_9_02771".split()                                             # the ball itself, missed by label.py's chain
RESTING = ("seriea_9_04225", "seriea_8_03517")      # the same, where label.py took it for the match ball
SPARE = "seriea_2_01427 seriea_2_01515 seriea_4_02072 seriea_4_02077 seriea_4_02087 seriea_8_03618 seriea_8_03622".split()      # a second, resting ball by the boards
NOBALL = [("seriea", 530, 6770), ("rnvd", 160, 295), ("ronaldo", 500, 550), ("ronaldo", 700, 915), ("ronaldo", 1775, 1925), ("ronaldo", 2230, 3690), ("pfof", 3290, 3680)]; CARDS = "seriea_out_06840 seriea_out_07233 yfb_out_00085 yfb_out_04386".split()


def follow(L):
    """A resting ball seen in one picture, looked for in the others of its shot: the camera's turn from matched features, then the ball's own look."""
    grey = lambda i: cv2.cvtColor(cv2.imread(str(W / "frames" / (i + ".jpg"))), cv2.COLOR_BGR2GRAY); sift = cv2.SIFT_create(3000); out = collections.defaultdict(list); K = {}
    def feats(i):
        if i not in K: g = grey(i); K[i] = (g, *sift.detectAndCompute(g, None))
        return K[i]
    for i in [*SPARE, *RESTING]:
        b = np.array((L[i]["ball"] if i in RESTING else max(L[i]["others"], key=lambda o: o["conf"]))["box"]); out[i].append(b.round(1).tolist()); g, kp, de = feats(i); m = 6; t = g[int(b[1]) - m:int(b[3]) + m, int(b[0]) - m:int(b[2]) + m]
        for j in [j for j in L if L[j]["shot"] == L[i]["shot"] and j not in SPARE and j not in RESTING]:
            h, kq, dq = feats(j); good = [p for p, q in cv2.BFMatcher().knnMatch(de, dq, k=2) if p.distance < .75 * q.distance]
            if len(good) < 25: continue
            H, ok = cv2.findHomography(np.float32([kp[p.queryIdx].pt for p in good]), np.float32([kq[p.trainIdx].pt for p in good]), cv2.RANSAC, 3)
            if H is None or ok.sum() < 20: continue
            q = cv2.perspectiveTransform(np.float32([[b[:2]], [b[2:]]]), H)[:, 0]; c = q.mean(0); z = np.linalg.norm(q[1] - q[0]) / np.linalg.norm(b[2:] - b[:2])
            if not .5 < z < 2 or not (25 < c[0] < 1895 and 25 < c[1] < 1055): continue
            u = cv2.resize(t, None, fx=z, fy=z); r = 12; hh, ww = u.shape; x, y = int(c[0] - ww / 2 - r), int(c[1] - hh / 2 - r); area = h[max(y, 0):y + hh + 2 * r, max(x, 0):x + ww + 2 * r]
            if area.shape[0] <= hh or area.shape[1] <= ww: continue
            _, s, _, at = cv2.minMaxLoc(cv2.matchTemplate(area, u, cv2.TM_CCOEFF_NORMED))
            if s > .75:
                c = np.array([max(x, 0) + at[0] + ww / 2, max(y, 0) + at[1] + hh / 2]); e = (b[2:] - b[:2]) * z / 2; n = [*(c - e), *(c + e)]
                if all(np.hypot(c[0] - (o[0] + o[2]) / 2, c[1] - (o[1] + o[3]) / 2) > 15 for o in out[j]): out[j].append([round(float(v), 1) for v in n])
    return out


def main():
    L = load(W / "auto.json"); R = {r["id"]: r for r in load(W / "picked.json")}; held = pick.held_out(); spare = follow(L); rows = []
    for i, v in L.items():
        boxes = [(v["ball"]["box"], "match")] if v["ball"] and i not in DROP else [(max(v["others"], key=lambda o: o["conf"])["box"], "match")] if i in MATCH and v["others"] else []
        if boxes: rows.append(dict(R[i], boxes=boxes + [(b, "spare") for b in spare.get(i, []) if np.hypot(*(np.array(b[:2]) - boxes[0][0][:2])) > 15]))
    rows += [dict(r, boxes=[]) for r in R.values() if r["t"] is None and (r["id"] in CARDS or any(r["clip"] == c and a <= r["frame"] <= b for c, a, b in NOBALL))]
    test = {p["id"] for p in pick.P if p["split"] == "test"}
    for r in rows: assert r["clip"] in pick.CLIPS and r["id"] not in test and not any(abs(r["frame"] - h) <= 2 for h in held[r["video"]]), r["id"]
    for r in load(W / "play.json"):
        b = r["balls"][:PLAY_NOT.get(r["id"], 9)]
        if b and r["id"] not in PLAY_DROP and (r["clip"] != "rnvd" or r["id"] in PLAY_RNVD): rows.append(dict({k: v for k, v in r.items() if k not in ("balls", "crop")}, boxes=[(o["box"], "play") for o in b]))
    rows += load(W / "pulisic.json"); assert not [r for r in rows if "yamal" in r["id"] or "front" in r["id"]]; (W / "labels.json").write_text(json.dumps(rows)); shutil.rmtree(D, ignore_errors=True)
    M = dict(rule="folds by clip; validation is one whole kick shot of each training clip. The two test pictures are copies of validation ones, only because Roboflow asks for a test set", folds={})
    for fold, clips in FOLDS.items():
        mine = [r for r in rows if r["clip"] in clips]; rest = random.Random(1).sample([r for r in mine if not r["boxes"]], sum(not r["boxes"] for r in mine) // 8); val = [r for r in mine if r["shot"] in VAL or r in rest]; two = [r for r in val if r["boxes"]][3:20:8][:2]
        sets, m = dict(train=[r for r in mine if r not in val], valid=val, test=[dict(r, copy=True) for r in two]), dict(clips=clips, files={}, totals={}, by_clip={}, sha256={})
        for s, g in sets.items():
            (D / fold / s).mkdir(parents=True); ims, an = [], []
            for n, r in enumerate(g):
                f = ("copy_" if r.get("copy") else "") + r["id"] + ".jpg"; im = cv2.imread(str(W / "frames" / (r["id"] + ".jpg"))); cv2.imwrite(str(D / fold / s / f), im, [cv2.IMWRITE_JPEG_QUALITY, 88 if r.get("copy") else 92]); ims.append(dict(id=n, file_name=f, width=1920, height=1080))
                for b, kind in r["boxes"]: x0, y0, x1, y1 = np.clip(b, 0, [1920, 1080, 1920, 1080]); an.append(dict(id=len(an), image_id=n, category_id=0, bbox=[round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)], area=float((x1 - x0) * (y1 - y0)), iscrowd=0, kind=kind))
            p = D / fold / s / "_annotations.coco.json"; p.write_text(json.dumps(dict(images=ims, annotations=an, categories=[dict(id=0, name="ball", supercategory="none")]))); m["files"][s] = sorted(i["file_name"] for i in ims); m["sha256"][s] = hashlib.sha256(p.read_bytes()).hexdigest()
            m["totals"][s] = dict(pictures=len(g), with_ball=sum(bool(r["boxes"]) for r in g), without=sum(not r["boxes"] for r in g), spare_ball_boxes=sum(k == "spare" for r in g for _, k in r["boxes"])); m["by_clip"][s] = {c: sum(r["clip"] == c for r in g) for c in clips}
        M["folds"][fold] = m; print(fold, m["totals"], m["by_clip"])
    # measured check of 40 labels: size against a ball at the kicker's distance, and how far each sits from the line between its neighbours in time
    looks = {r["id"]: r for r in load(W / "looks.json")}; ball = [r for r in rows if r["boxes"] and r["clip"] != "pulisic" and not r["shot"].endswith("_play")]; by = collections.defaultdict(list)
    for r in ball: by[r["shot"]].append(r)
    mid = lambda r: np.array([(r["boxes"][0][0][k] + r["boxes"][0][0][k + 2]) / 2 for k in (0, 1)]); C = []
    for r in random.Random(0).sample(ball, 40):
        g = sorted(by[r["shot"]], key=lambda q: q["t"]); k = g.index(r); d = .22 * looks[r["id"]]["ppm"]; b = r["boxes"][0][0]; e = None
        if 0 < k < len(g) - 1 and g[k + 1]["t"] - g[k - 1]["t"] < .15: a, c = g[k - 1], g[k + 1]; w = (r["t"] - a["t"]) / (c["t"] - a["t"]); e = round(float(np.linalg.norm(mid(r) - (1 - w) * mid(a) - w * mid(c)) / d), 2)
        C.append(dict(id=r["id"], size_in_balls=round(min(b[2] - b[0], b[3] - b[1]) / d, 2), off_path_in_balls=e))
    M["check_40"] = dict(rows=C, size_off=[c["id"] for c in C if not .6 <= c["size_in_balls"] <= 1.6], off_path=[c["id"] for c in C if c["off_path_in_balls"] is not None and c["off_path_in_balls"] > 1.5], no_neighbours=sum(c["off_path_in_balls"] is None for c in C))
    H = [q["boxes"][0][0] for q in rows if q["boxes"]]; M["ball_height_px"] = {str(p): round(float(np.percentile([b[3] - b[1] for b in H], p)), 1) for p in (5, 25, 50, 75, 95)}
    tiles, Z = [], {r["id"]: r for r in ball}
    for c in C: b = Z[c["id"]]["boxes"]; q = b[0][0]; s = max(90, 5 * max(q[2] - q[0], q[3] - q[1])); tiles.append((c["id"], [(q[0] + q[2] - s) / 2, (q[1] + q[3] - s) / 2, s], [(x, (0, 255, 0), "%.1f %s" % (c["size_in_balls"], c["off_path_in_balls"])) for x, _ in b]))
    sheet.tiles(tiles, "check40.jpg", 8, 240); sp = [(r["id"], [(b[0] + b[2]) / 2 - 60, (b[1] + b[3]) / 2 - 60, 120], [(b, (255, 0, 255), "spare")]) for r in ball for b, k in r["boxes"] if k == "spare"]; sheet.tiles(sp, "spare.jpg", 12, 160)
    (HERE / "manifest.json").write_text(json.dumps(M, indent=1)); print(json.dumps({k: v for k, v in M.items() if k == "ball_height_px"}))


if __name__ == "__main__": main()
