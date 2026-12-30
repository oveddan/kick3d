"""The resting ball in the pass picture of every view: a point all views share, so the cleanest test of the cameras there.
One detector call per view, through the key helper. Writes out/ball_at_pass.json."""
import json
import pickle

from shared import OUT, cv2, np, video
import ball
import ptz_track as track
from cameras import PASS
from person import BOX
from scipy.optimize import least_squares

if __name__ == "__main__":
    v = video()
    win = pickle.load(open(OUT / "window.pkl", "rb"))
    old = pickle.load(open(OUT / "cams.pkl", "rb"))
    det, rows, obs = ball.Detector(OUT / "ball_cache"), {}, []
    for s, f in PASS.items():
        im = v.grab([f - 2])[f - 2]
        c = track.from_json(win[s][f - 2])
        x0, y0, x1, y1 = BOX[s]
        a, b = max(0, x0 - 60), max(0, y0 - 40)
        got = det.masks(im[b:y1 + 60, a:x1 + 60].copy())
        size = float(c.focal * 0.22 / np.linalg.norm(c.position - [58, 0, 0]))
        best = sorted([m for m in got if 0.5 * size < np.ptp(np.array(m[0]), axis=0).max() < 2.5 * size], key=lambda m: -m[1])
        if not best:
            print(s, "no ball", got, size)
            continue
        r = np.array(best[0][0])
        q = r.mean(0) + [a, b]
        rows[s] = dict(px=np.round(q, 1).tolist(), conf=round(best[0][1], 2), size_px=round(float(np.ptp(r, axis=0).mean()), 1), expected_px=round(size, 1), on_grass=np.round(c.on_ground(q[None], 0.11)[0, :2], 2).tolist())
        if f - 2 in old[s]:
            rows[s]["on_grass_with_the_chains_own_followed_camera"] = np.round(track.from_json(old[s][f - 2]).on_ground(q[None], 0.11)[0, :2], 2).tolist()
        obs.append((s, c, q))
        print(s, rows[s])
    X = least_squares(lambda X: np.concatenate([c.project(X[None])[0] - q for _, c, q in obs]), [58, 0, 0.1], loss="soft_l1").x
    print("met in 3D", np.round(X, 2), {s: round(float(np.linalg.norm(c.project(X[None])[0] - q)), 1) for s, c, q in obs})
    (OUT / "ball_at_pass.json").write_text(json.dumps(dict(position=X.tolist(), views=rows, calls=det.calls), indent=1))
