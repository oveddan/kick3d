"""Make the mask variants B-F for the 18 pictures (6 offsets x 3 cameras). No network, no key. Writes foot/<variant>/{index.json,crops/} and masks.json.

  uv run -q --with numpy --with opencv-python-headless --with scipy --with matplotlib python experiments/body/baseline/sam3d/foot/prep.py

A  the existing outline (../out_kick, not copied, not re-sent)
B  outline dilated by 5% of his standing pixel height     C  by 15%
D  outline + a tube of radius 10% of height round BOTH legs of the HAND-MARKED body (hip-knee-ankle-toe). An oracle: it is told where the leg is.
E  outline + capsules along fast-moving pixels next to it. Uses only video + outline (and his pixel height for scale); no joint of ours. See streak().
F  no mask; crop = square, side 1.5 x the longer side of the outline's bounding box, centred on it, cut at the picture edges
"""
import json, sys, shutil
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; S3D = HERE.parent
sys.path.insert(0, str(S3D))
import common as C, compare as K  # noqa: E402
SRC = S3D / "out_kick"; VIDEO = C.ROOT / "video/pulisic-bicycle-kick.mp4"
OFFS = [-8, -6, -4, -2, 0, 2]; VIEWS = ["live", "side", "front"]; VARS = "BCDEF"
LEG = ["hip", "knee", "ankle", "toe"]

ref, views = C.load_reference(), C.load_views()
href = float(np.median([K.height_of(np.array([ref[o][n] for n in C.OURS])) for o in ref if C.phase(ref[o]) == "upright"]))
_cap = None


def frame(n):
    global _cap
    if _cap is None: _cap = cv2.VideoCapture(str(VIDEO))
    _cap.set(cv2.CAP_PROP_POS_FRAMES, n); ok, im = _cap.read(); assert ok, n
    return im


def entries():
    idx = json.loads((SRC / "index.json").read_text())
    es = [e for e in idx["entries"] if e["offset"] in OFFS and e["view"] in VIEWS]; assert len(es) == 18
    return idx, es


def hpx(e):
    cam = views[e["view"]][str(e["offset"])]["camera"]
    return cam["focal"] * href / C.cam_z(cam, C.hip_mid(ref[e["offset"]]))


def hand2d(e):
    cam = views[e["view"]][str(e["offset"])]["camera"]
    return np.array([C.project(cam, ref[e["offset"]][n]) for n in C.OURS])


def mask_of(e, d=SRC): return cv2.imread(str(d / "crops" / f"{e['id']}_mask.png"), 0) > 127


def dil(m, r):
    r = max(1, int(round(r))); return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def warp_to(img, base, bgmask):
    """Register a neighbouring frame to this one on the background (camera pans)."""
    g0, g1 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (base, img))
    p = cv2.goodFeaturesToTrack(g0, 600, 0.005, 6, mask=bgmask)
    q, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p, None, winSize=(31, 31), maxLevel=4)
    ok = st.ravel() == 1; M, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), int(inl.sum())


def streak(e, m, H, k=1, thr=20):
    """The fast thing next to him: pixels that differ from BOTH the frame before and the frame after (after registering the background), outside the
    outline, within 0.45 H of it. Moves of up to 4% of his height per frame are explained away, so slower players cancel. The strongest blob only (plus blobs within 0.08 H of it);
    capsule along its long axis, then a capsule joining it to the nearest outline pixel. Rules were set by looking at masks_*.jpg, before any answer."""
    x0, y0, x1, y1 = e["crop"]; f = frame(e["frame"]); full = np.zeros(f.shape[:2], bool); full[y0:y1, x0:x1] = m
    bg = np.where(dil(full, 0.6 * H), 0, 255).astype(np.uint8); ds = []; inl = []
    for s in (-k, k):
        w, n = warp_to(frame(e["frame"] + s), f, bg); inl.append(n)
        R = int(round(0.04 * H)); best = None      # anything explained by a move of up to 4% of his height per frame is "slow" (other players)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                if dx * dx + dy * dy > R * R: continue
                c = np.roll(w, (dy, dx), (0, 1))[y0:y1, x0:x1]
                q = cv2.GaussianBlur(np.abs(c.astype(np.float32) - f[y0:y1, x0:x1].astype(np.float32)).max(2), (0, 0), 1.0)
                best = q if best is None else np.minimum(best, q)
        ds.append(best)
    d = np.minimum(*ds)
    mot = cv2.morphologyEx(((d > thr) & ~dil(m, 1) & dil(m, 0.45 * H)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mot, connectivity=8)
    sc = [0] + [float(d[lab == i].sum()) for i in range(1, n)]
    if n < 2 or st[int(np.argmax(sc)), 4] < 0.003 * H * H: return m.copy(), [], d, inl
    top = lab == int(np.argmax(sc)); near = dil(top, 0.08 * H); blob = top.copy()
    for i in range(1, n):
        if ((lab == i) & near).any() and st[i, 4] >= 0.0008 * H * H: blob |= lab == i
    P = np.argwhere(blob)[:, ::-1].astype(float); mu = P.mean(0); w, V = np.linalg.eigh(np.cov((P - mu).T)); t = (P - mu) @ V[:, 1]
    a, b = mu + np.percentile(t, 3) * V[:, 1], mu + np.percentile(t, 97) * V[:, 1]; r = float(np.clip(2 * np.sqrt(w[0]), 0.05 * H, 0.10 * H))
    Q = np.argwhere(m)[:, ::-1].astype(float); q = Q[np.argmin(np.linalg.norm(Q - mu, axis=1))]
    add = np.zeros(m.shape, np.uint8)
    for u_, v_, rr in ((a, b, r), (mu, q, 0.05 * H)):
        u_, v_ = (tuple(int(round(z)) for z in w_) for w_ in (u_, v_)); cv2.line(add, u_, v_, 255, int(round(2 * rr)))
        for z in (u_, v_): cv2.circle(add, z, int(round(rr)), 255, -1)
    return (add > 0) | m, [{"a": a.tolist(), "b": b.tolist(), "r": r, "area": int(blob.sum())}], d, inl


def legs_tube(e, m, H):
    P = (hand2d(e) - np.array(e["crop"][:2])); add = np.zeros(m.shape, np.uint8); r = 0.10 * H
    for s in ("left", "right"):
        for a, b in zip(LEG, LEG[1:]):
            p, q = (tuple(int(round(v)) for v in P[C.IDX[f"{s}_{x}"]]) for x in (a, b))
            cv2.line(add, p, q, 255, int(round(2 * r))); cv2.circle(add, q, int(round(r)), 255, -1); cv2.circle(add, p, int(round(r)), 255, -1)
    return (add > 0) | m


def f_crop(cx, cy, w, f):
    """Square of side w round (cx, cy), clamped on all four sides, so the record is exactly what is cut."""
    x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - w / 2)); s = int(w)
    return [x0, y0, min(x0 + s, f.shape[1]), min(y0 + s, f.shape[0])], f


def main():
    idx, es = entries(); info = {}
    out = {v: [] for v in VARS}
    for v in VARS: (HERE / v / "crops").mkdir(parents=True, exist_ok=True)
    for e in es:
        m = mask_of(e); H = hpx(e); E_, caps, _, inl = streak(e, m, H)
        M = {"B": dil(m, .05 * H), "C": dil(m, .15 * H), "D": legs_tube(e, m, H), "E": E_}
        for v, mm in M.items():
            shutil.copyfile(SRC / "crops" / f"{e['id']}.jpg", HERE / v / "crops" / f"{e['id']}.jpg")
            cv2.imwrite(str(HERE / v / "crops" / f"{e['id']}_mask.png"), mm.astype(np.uint8) * 255); out[v].append(e)
        ys, xs = np.nonzero(m); w = max(np.ptp(xs), np.ptp(ys)) * 1.5; cx, cy = (xs.min() + xs.max()) / 2 + e["crop"][0], (ys.min() + ys.max()) / 2 + e["crop"][1]
        box, f = f_crop(cx, cy, w, frame(e["frame"])); x0, y0, x1, y1 = box
        cv2.imwrite(str(HERE / "F" / "crops" / f"{e['id']}.jpg"), f[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        out["F"].append({**e, "crop": box, "sent": [x1 - x0, y1 - y0]})
        info[e["id"]] = {"hpx": H, "streak_capsules": caps, "bg_inliers": inl, "area_vs_A": {v: float(mm.sum() / m.sum()) for v, mm in M.items()}}
    for v in VARS: (HERE / v / "index.json").write_text(json.dumps({**{k: idx[k] for k in idx if k != "entries"}, "entries": out[v]}, indent=1))
    (HERE / "masks.json").write_text(json.dumps(info, indent=1))
    for k, i in info.items(): print(k, round(i["hpx"]), i["bg_inliers"], len(i["streak_capsules"]), {a: round(b, 2) for a, b in i["area_vs_A"].items()})


if __name__ == "__main__": main()
