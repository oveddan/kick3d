"""Per-frame cameras for offsets LO..HI in live, side, front, low; the in-goal camera is locked off (one camera).
Same method as experiments/first_kick/sequence/cameras.py: the contact camera's position is held, rotation+zoom registered by SIFT background
matches. Keyframes every 4 frames are chained outwards from contact; every other frame registers to its nearest keyframe.
Check: painted penalty-area lines projected and snapped to the paint (experiments/first_kick/sequence/cameras.py line_error). A frame fails if
its line rms > FAIL_PX or registration rms > 2 px; frames with too few lines in view (low, early) are kept only if the
registration is good, and flagged.  Writes experiments/ball/ball_track/cameras.json."""
import json
from common import *
from cameras import features, match, register_camera, line_error, lines_in_frame, cam_to_json, T   # experiments/first_kick/sequence/cameras.py
from scipy.optimize import least_squares
from pitchcam.camera import line_distances
from pitchcam.ptz import image_kd, ptz_camera, transfer

def refine(cam, ref, p, q, grey, rounds=2):
    """Pull a registered camera onto the paint: rotation+focal (position, distortion held) fitted to the snapped lines,
    each line counting once, plus the background matches to the reference frame counting as one more line.
    Stops chained registration from drifting. Needs >= 3 snapped lines, else returns cam unchanged."""
    kd = image_kd(cam)
    for _ in range(rounds):
        obs = lines_in_frame(cam, grey)
        if len(obs) < 3: return cam, False
        def build(x): return ptz_camera(cam.position, cv2.Rodrigues(x[1:4])[0], np.exp(x[0]), cam.size, kd)
        def res(x):
            c = build(x)
            r = [line_distances(c, pp, T.lines[n]) / np.sqrt(len(pp)) for n, pp in obs.items()]
            r.append(np.nan_to_num((transfer(ref, c, p) - q).ravel(), nan=1e3) / np.sqrt(len(p)))
            return np.concatenate(r)
        x0 = np.concatenate([[np.log(cam.focal)], cv2.Rodrigues(cam.rotation)[0].ravel()])
        cam = build(least_squares(res, x0, x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=300).x)
    return cam, True
FAIL_PX = 3.5
stored = json.load(open(ROOT / "experiments/first_kick/results/bicycle/cameras_v3.json"))

VIEWS_RUN = ("live", "side", "front", "low")
def main():
    vid = Video(); out = {"note": __doc__, "views": {}}
    for v in VIEWS_RUN:
        mask = cv2.imread(str(ROOT / f"experiments/first_kick/timing/masks/{v}.png"), 0) > 0
        offs = list(range(LO, HI + 1))
        if v == "low": offs = [k for k in offs if k < 99]          # cut at +99
        img = {k: vid.view(v, k) for k in offs}
        feats = {}
        def F(k):
            if k not in feats: feats[k] = features(img[k], mask)
            return feats[k]
        cams = {0: cam_from_json(stored[v])}; info = {0: dict(source="contact camera (cameras_v3)", reg_rms=0.0, n=0)}
        keys = [k for k in offs if k % 4 == 0]
        for k in sorted(keys, key=abs):
            if k == 0: continue
            ref = k - 4 if k > 0 else k + 4
            _, p, q, n = match(F(ref), F(k)); cam, rms, med = register_camera(cams[ref], p, q)
            cam, used = refine(cam, cams[ref], p, q, img[k].min(axis=2))
            rms = float(np.sqrt(np.mean(np.sum((transfer(cams[ref], cam, p) - q) ** 2, 1))))
            cams[k] = cam; info[k] = dict(source=f"key from {ref:+d}" + (", refined on paint" if used else ""), reg_rms=rms, n=int(len(p)))
        for k in offs:
            if k in cams: continue
            ref = min(keys, key=lambda r: (abs(r - k), abs(r)))
            _, p, q, n = match(F(ref), F(k)); cam, rms, med = register_camera(cams[ref], p, q)
            cam, used = refine(cam, cams[ref], p, q, img[k].min(axis=2))
            rms = float(np.sqrt(np.mean(np.sum((transfer(cams[ref], cam, p) - q) ** 2, 1))))
            cams[k] = cam; info[k] = dict(source=f"from key {ref:+d}" + (", refined on paint" if used else ""), reg_rms=rms, n=int(len(p)))
        rows = {}
        for k in offs:
            rms, per, ns, _ = line_error(cams[k], img[k].min(axis=2))
            nlines = len(per)
            ok = info[k]["reg_rms"] < 2.0 and (rms is None or rms < FAIL_PX or nlines < 2)
            flag = "few lines, registration only" if nlines < 2 else ""
            rows[str(k)] = dict(offset=k, frame=CONTACT[v] + k, camera=cam_to_json(cams[k]), **info[k], line_rms=rms, n_lines=nlines, ok=bool(ok), flag=flag)
        bad = [k for k in offs if not rows[str(k)]["ok"]]
        lr = [rows[str(k)]["line_rms"] for k in offs if rows[str(k)]["line_rms"] is not None]
        print(v, "median line rms", round(float(np.median(lr)), 2), "max", round(max(lr), 2), "failed", bad,
              "few-lines", [k for k in offs if rows[str(k)]["flag"]], flush=True)
        out["views"][v] = rows
    g = stored["goal"]
    out["views"]["goal"] = {str(k): dict(offset=k, frame=CONTACT["goal"] + k, camera=g, ok=True, source="locked-off camera, cameras_v3 goal") for k in range(LO, 94)}
    (BALL / "cameras.json").write_text(json.dumps(out, indent=0))

if __name__ == "__main__":
    main()
