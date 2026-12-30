"""Second data set: adds to build.py's pictures, in place, square crops round the ball (12 to 60 balls wide, the ball anywhere inside), some with the ball recoloured, and crops with no ball.
    pipeline/workflow/.venv/bin/python -B training/ball_detector/crops.py      (after build.py; the whole pictures stay as they are)"""
import hashlib, json, math, random
import cv2, numpy as np
import sheet
from build import D, HERE, W

def recolour(im, box, g):
    """The ball in another colour: a soft ellipse in the box, its light kept. Balls so far are nearly all white; yellow, orange and pink ones exist."""
    x0, y0, x1, y1 = box; h = g.choice([g.uniform(18, 34), g.uniform(18, 34), g.uniform(5, 15), g.uniform(160, 178), g.uniform(35, 45)]); tint = cv2.cvtColor(np.uint8([[[int(h), g.randint(130, 230), 255]]]), cv2.COLOR_HSV2BGR)[0, 0] / 255.0
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]; r = np.hypot((xx - (x0 + x1) / 2) / max(1, (x1 - x0) / 2), (yy - (y0 + y1) / 2) / max(1, (y1 - y0) / 2)); m = np.clip((1.0 - r) / .15, 0, 1)[..., None]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); light = ((hsv[..., 1] < 95) & (hsv[..., 2] > 90)).astype(np.float32); m = m * cv2.GaussianBlur(light, (3, 3), 0)[..., None]                 # only the white of the ball, not the grass or the boot's colour
    return np.uint8(im * (1 - m) + im * tint * m)

def cut(boxes, x, y, s):
    """Boxes inside the crop, or None if the crop's edge leaves a ball half in."""
    out = []
    for b in boxes:
        c = [max(b[0], x), max(b[1], y), min(b[2], x + s), min(b[3], y + s)]; v = max(0, c[2] - c[0]) * max(0, c[3] - c[1]) / ((b[2] - b[0]) * (b[3] - b[1]))
        if v > .9: out.append([c[0] - x, c[1] - y, c[2] - x, c[3] - y])
        elif v > 0: return None
    return out

def main(D=D, labels=W / "labels.json", manifest=HERE / "manifest.json", picture=W / "crops.jpg", quality=lambda fold: 93):
    L = {r["id"]: r for r in json.loads(labels.read_text())}; M = json.loads(manifest.read_text()); T = []
    for fold, m in M["folds"].items():
        for s in ("train", "valid"):
            p = D / fold / s / "_annotations.coco.json"; d = json.loads(p.read_text()); names = [i["file_name"] for i in d["images"]]; k = dict(ball=0, recoloured=0, none=0)
            for n in names:
                r = L[n[:-4]]; g = random.Random(n); im = cv2.imread(str(W / "frames" / n)); B = [list(np.clip(b, 0, [1920, 1080, 1920, 1080]).astype(float)) for b, _ in r["boxes"]]; jobs = (["ball", "recoloured"] if s == "train" else ["ball"]) if B else []
                if g.random() < (.5 if B else 1): jobs.append("none")
                for j in jobs:
                    for _ in range(60):
                        if j == "none": e = g.randint(200, 900); x, y = g.randint(0, 1920 - e), g.randint(0, 1080 - e)
                        else: b = B[0]; e = int(np.clip(max(b[2] - b[0], b[3] - b[1]) * math.exp(g.uniform(math.log(12), math.log(60))), 160, 1080)); x = int(np.clip((b[0] + b[2]) / 2 - e * g.uniform(.12, .88), 0, 1920 - e)); y = int(np.clip((b[1] + b[3]) / 2 - e * g.uniform(.12, .88), 0, 1080 - e))
                        c = cut(B, x, y, e)
                        if c is not None and bool(c) == (j != "none"): break
                    else: continue
                    q = im[y:y + e, x:x + e].copy()
                    if j == "recoloured": q = recolour(q, c[0], g)
                    f = "%s__%s.jpg" % (n[:-4], j); cv2.imwrite(str(D / fold / s / f), q, [cv2.IMWRITE_JPEG_QUALITY, quality(fold)]); i = len(d["images"]); d["images"].append(dict(id=i, file_name=f, width=e, height=e)); k[j] += 1
                    for b in c: d["annotations"].append(dict(id=len(d["annotations"]), image_id=i, category_id=0, bbox=[round(float(v), 1) for v in (b[0], b[1], b[2] - b[0], b[3] - b[1])], area=float((b[2] - b[0]) * (b[3] - b[1])), iscrowd=0, kind="crop"))
                    if fold == "all" and len(T) < 144 and g.random() < .12: T.append((str(D / fold / s / f), c))
            p.write_text(json.dumps(d)); m["files"][s] = sorted(i["file_name"] for i in d["images"]); m["sha256"][s] = hashlib.sha256(p.read_bytes()).hexdigest(); m["totals"][s]["crops"] = k; m["totals"][s]["pictures"] = len(d["images"]); print(fold, s, len(d["images"]), k)
    manifest.write_text(json.dumps(M, indent=1)); tiles = []
    for f, c in T:
        q = cv2.imread(f); z = 160 / q.shape[0]; q = cv2.resize(q, (160, 160), interpolation=cv2.INTER_AREA); [cv2.rectangle(q, (int(b[0] * z) - 2, int(b[1] * z) - 2), (int(b[2] * z) + 2, int(b[3] * z) + 2), (0, 255, 0), 1) for b in c]; tiles.append(q)
    tiles += [np.zeros((160, 160, 3), np.uint8)] * (-len(tiles) % 12); cv2.imwrite(str(picture), np.vstack([np.hstack(tiles[a:a + 12]) for a in range(0, len(tiles), 12)]))

if __name__ == "__main__": main()
