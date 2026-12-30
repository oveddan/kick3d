"""Cameras for every marked frame (offsets -12..+12 step 4) in the four views, and the pitch-line check.
Adapted from experiments/first_kick/timing/cameras.py and experiments/first_kick/timing/common.py (left unchanged). Each camera keeps the contact camera's position and differs by rotation and
zoom, registered by SIFT background matches chained in 4-frame steps: 0 -> +-4 -> +-8 -> +-12.
Check: the painted lines of the penalty-area template are projected, snapped to the white paint (reach 12 px) and the rms distance reported.
Writes experiments/first_kick/sequence/cameras.json."""
import json, sys
import cv2, numpy as np
from scipy.optimize import least_squares
from seqcommon import *
sys.path.insert(0, str(ROOT / "pipeline"))
from pitchcam.camera import Camera, line_distances
from pitchcam.marks import keep_smooth, snap
from pitchcam.ptz import image_kd, ptz_camera, transfer
from pitchcam.shot import carry_lines
from pitchcam.template import soccer_penalty_area

T = soccer_penalty_area(); REACH = 12; MIN_PIXELS = 25
SIFT = cv2.SIFT_create(5000)
FLANN = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))

def features(image, mask=None):
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY); m = np.full(g.shape, 255, np.uint8)
    if mask is not None: m[mask] = 0
    return SIFT.detectAndCompute(g, m)

def match(fa, fb, ratio=0.75, thresh=1.5):
    (ka, da), (kb, db) = fa, fb
    m = [x for x, y in FLANN.knnMatch(da, db, k=2) if x.distance < ratio * y.distance]
    p = np.float32([ka[x.queryIdx].pt for x in m]); q = np.float32([kb[x.trainIdx].pt for x in m])
    h, inl = cv2.findHomography(p, q, cv2.RANSAC, thresh); inl = inl.ravel().astype(bool)
    return cv2.findHomography(p[inl], q[inl], 0)[0], p[inl].astype(float), q[inl].astype(float), len(m)

def cam_from_json(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)), float(d["k1"]))

def cam_to_json(cam, **extra):
    return dict(focal=cam.focal, rotation=cam.rotation.tolist(), position=cam.position.tolist(), size=list(cam.size), k1=cam.k1, kd=image_kd(cam), **extra)

def register_camera(ref, p_ref, p_new):
    """Rotation and focal of a camera at ref's position that carries ref's pixels p_ref onto p_new. Distortion kd held."""
    kd = image_kd(ref)
    rv0 = cv2.Rodrigues(ref.rotation)[0].ravel()

    def build(x):
        return ptz_camera(ref.position, cv2.Rodrigues(x[1:4])[0], np.exp(x[0]), ref.size, kd)

    def res(x):
        e = transfer(ref, build(x), p_ref) - p_new
        return np.nan_to_num(e, nan=1e3).ravel()

    x0 = np.concatenate([[np.log(ref.focal)], rv0])
    fit = least_squares(res, x0, x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=500)
    cam = build(fit.x)
    e = np.linalg.norm(transfer(ref, cam, p_ref) - p_new, axis=1)
    return cam, float(np.sqrt(np.mean(e**2))), float(np.median(e))



def lines_in_frame(cam, grey):
    tr = carry_lines(cam, T, np.eye(3), SIZE)
    obs = {}
    for n, t in tr.items():
        t = np.asarray(t, float)
        if len(t) > 12:
            t = np.vstack([t[:: max(1, len(t) // 10)], t[-1:]])
        s = snap(grey, t, REACH)
        if len(s) >= MIN_PIXELS:
            k = keep_smooth(s)
            if len(k) >= MIN_PIXELS:
                obs[n] = k
    return obs



def line_error(cam, grey):
    """rms over lines (each line counts equally) of snapped-paint to projected-line distance, px; and per line."""
    obs = lines_in_frame(cam, grey)
    per = {n: float(np.sqrt(np.mean(line_distances(cam, p, T.lines[n]) ** 2))) for n, p in obs.items()}
    med = {n: float(np.median(np.abs(line_distances(cam, p, T.lines[n])))) for n, p in obs.items()}
    rms = float(np.sqrt(np.mean([v**2 for v in per.values()]))) if per else None
    return rms, per, {n: len(p) for n, p in obs.items()}, med



def main():
    stored = json.load(open(ROOT / "experiments/first_kick/results/bicycle/cameras_v3.json"))
    out = {"note": "cameras per marked frame; position of the contact camera held; see experiments/first_kick/sequence/cameras.py", "views": {}}
    for v in VIEWS:
        mask = cv2.imread(str(ROOT / f"experiments/first_kick/timing/masks/{v}.png"), 0) > 0
        img = {k: cv2.imread(str(frame_png(v, k))) for k in OFFSETS}
        grey = {k: i.min(axis=2) for k, i in img.items()}
        feats = {k: features(i, mask) for k, i in img.items()}
        cams = {0: cam_from_json(stored[v])}; info = {0: dict(source="existing contact camera")}
        order = sorted(OFFSETS, key=lambda k: (abs(k), k))
        for k in order:
            if k == 0: continue
            ref = max((o for o in OFFSETS if abs(o) < abs(k) and o * k >= 0), key=abs)   # next frame towards contact, same side
            _, p, q, n = match(feats[ref], feats[k])
            cam, rms, med = register_camera(cams[ref], p, q)
            cams[k] = cam; info[k] = dict(source=f"registered from offset {ref:+d}", registration_rms_px=rms, n_matches=int(len(p)))
        rows = {}
        for k in OFFSETS:
            rms, per, n, med = line_error(cams[k], grey[k])
            srms = line_error(cams[0], grey[k])[0] if k else None
            rows[k] = dict(line_rms_px=rms, per_line_rms=per, per_line_samples=n, static_contact_camera_rms_px=srms)
            print(f"{v:5s} {k:+3d}: line rms {None if rms is None else round(rms,2)} px over {len(per)} lines {sorted(per)} (frozen contact cam: {None if srms is None else round(srms,1)})  reg rms {round(info[k].get('registration_rms_px',0),2)} n={info[k].get('n_matches','')}", flush=True)
        out["views"][v] = {str(k): dict(offset=k, frame=frame_of(v, k), camera=cam_to_json(cams[k]), **info[k], check=rows[k]) for k in OFFSETS}
    (SEQ / "cameras.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
