"""Question 6. The ball from the pass to the trap, on a sample of instants in the four different camera places (shots 0, 2, 3, 9; shots 6 and 8 are the
same recordings as 3 and 2). A rough arc between the two ends says where to look; both of the chain's ball finders are asked on that crop. Then one
flight (gravity, air drag, constant sideways push) is fitted to the pictures and what each picture misses by is measured.
Paid calls: at most 2 per picture, through the key helper; answers are kept in out/ball_cache. Writes out/flight.json."""
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

from shared import OUT, cameras, cv2, events, np, video
import ball
import ptz_track as track
from cameras import PASS
from person import window_cameras
from scipy.optimize import least_squares

VIEWS, FPS, TRAP = (0, 2, 3, 9), 50.0, 252 - 113
HALF = 330


def path(z, t, n=120):
    """z: start 3, velocity 3, drag (1/m), sideways push 3 (m/s2). -> positions at t (seconds)"""
    t = np.atleast_1d(t)
    steps = np.linspace(0, max(t.max(), 0.02), n)
    p, u, out, h = np.array(z[:3], float), np.array(z[3:6], float), [], steps[1]

    def acc(u):
        return np.array([0, 0, -9.81]) - abs(z[6]) * np.linalg.norm(u) * u + np.asarray(z[7:10])
    for _ in steps:
        out.append(p.copy())
        mid = u + acc(u) * h / 2
        p, u = p + mid * h, u + acc(mid) * h
    out = np.array(out)
    return np.stack([np.interp(t, steps, out[:, i]) for i in range(3)], 1)


def px(c, X):
    return c.project(np.atleast_2d(X))


def ends(ev, fitted, person):
    seq = [e for e in ev if e["step"] == "body3d_seq"][0]
    n = int(np.argmin(np.abs(np.array(seq["times"]) + (282 - 252) / FPS)))
    J = np.array([[np.nan] * 3 if p is None else p for p in seq["joints"][n]], float)
    return J


if __name__ == "__main__":
    v, ev = video(), events()
    fitted = pickle.load(open(OUT / "joint.pkl", "rb"))
    J = ends(ev, None, None)
    print("scorer's ankles at the trap", np.round(J[[15, 16]], 2).tolist())
    start = np.array(json.loads((OUT / "ball_at_pass.json").read_text())["position"])
    trap = np.nanmean(J[[15, 16]], 0) + [0, 0, 0.3]
    T = TRAP / FPS
    first = least_squares(lambda u: path([*start, *u, 0.007, 0, 0, 0], T)[0] - trap, (trap - start) / T + [0, 0, 13]).x
    guess = np.array([*start, *first, 0.007, 0, 0, 0])
    print("rough launch m/s", np.round(first, 1), "top of the arc m", round(float(path(guess, np.linspace(0, T, 60))[:, 2].max()), 1))
    at = [2, 5] + list(range(10, TRAP + 1, 9)) 
    cams = {s: window_cameras(v, fitted, s, PASS[s], 2, TRAP + 2) for s in VIEWS}
    pics = {s: v.grab([PASS[s] + k for k in at]) for s in VIEWS}
    sam, det = ball.Sam(OUT / "ball_cache"), ball.Detector(OUT / "ball_cache")
    todo = []
    for s in VIEWS:
        for k in at:
            c = cams[s].get(PASS[s] + k)
            X = path(guess, k / FPS)[0]
            q = px(c, X)[0]
            inside = bool((q > 0).all() and q[0] < 1920 and q[1] < 1080)
            todo.append(dict(shot=s, k=k, cam=c, guess=q, inside=inside, size=float(c.focal * 0.22 / c.depth(X)[0])))

    def ask(t):
        im = pics[t["shot"]][PASS[t["shot"]] + t["k"]]
        q = np.clip(t["guess"], [HALF, HALF], [1920 - HALF, 1080 - HALF])
        x0, y0 = (int(a) for a in q - HALF)
        part = im[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF].copy()
        t["corner"], t["found"], t["errors"] = (x0, y0), [], []
        for f in (sam, det):
            try:
                for ring, conf in f.masks(part):
                    r = np.array(ring, float)
                    lo, hi = r.min(0), r.max(0)
                    t["found"].append(dict(by=f.name, xy=((lo + hi) / 2 + [x0, y0]), wide=float(max(hi - lo)), conf=conf))
            except RuntimeError as error:
                t["errors"].append(str(error)[:120])
        return t
    with ThreadPoolExecutor(8) as run:
        todo = list(run.map(ask, todo))
    print("calls", sam.calls, det.calls, "errors", sorted({e for t in todo for e in t["errors"]}))
    for t in todo:          # the length of a blurred streak is allowed for
        t["cands"] = [c for c in t["found"] if 0.5 * t["size"] < c["wide"] < 4.5 * t["size"] + 6]
    pickle.dump((guess, trap, [{k: x for k, x in t.items()} for t in todo], sam.calls, det.calls), open(OUT / "flight.pkl", "wb"))
    for t in todo:
        print(t["shot"], t["k"], "in" if t["inside"] else "OUT", np.round(t["guess"]).astype(int).tolist(), round(t["size"], 1),
              [(c["by"][:3], *np.round(c["xy"]).astype(int).tolist(), round(c["wide"]), round(c["conf"], 2)) for c in t["cands"]][:5])
