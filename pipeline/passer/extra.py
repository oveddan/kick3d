"""Three loose ends, no calls: his track before the pass from all views together; the flight with a small clock shift per view; one view with both ends known.
Writes out/extra.json."""
import itertools
import json
import pickle

from shared import OUT, cv2, np, video
import joints as pose
import ptz_track as track
import sequence
from cameras import PASS
from flight import FPS, TRAP, VIEWS, path
from person import BOX
from scipy.optimize import least_squares

if __name__ == "__main__":
    out, v = {}, video()
    win = {s: {k: track.from_json(c) for k, c in w.items()} for s, w in pickle.load(open(OUT / "window.pkl", "rb")).items()}
    use, at = (0, 2, 6, 9), list(range(0, -73, -6))
    Q = {}
    for s in use:
        pics = v.grab([PASS[s] + k for k in range(-75, 1) if PASS[s] + k in win[s]])
        got, _ = sequence.follow({k - PASS[s]: p for k, p in pics.items()}, [k for k in range(0, -73, -2) if PASS[s] + k in win[s]], np.array(BOX[s], float))
        Q[s] = got
    rows, single = [], {s: [] for s in use}
    for k in at:
        here = [s for s in use if k in Q[s]]
        o = [(win[s][PASS[s] + k], Q[s][k][0][[11, 12]].mean(0)) for s in here]
        X = least_squares(lambda X: np.concatenate([c.project(X[None])[0] - q for c, q in o]), [59, -4, 0.9], loss="soft_l1").x
        r = {s: round(100 * float(np.linalg.norm(c.project(X[None])[0] - q) * c.depth(X[None])[0] / c.focal), 1) for s, (c, q) in zip(here, o)}
        ankles = {s: win[s][PASS[s] + k].on_ground(Q[s][k][0][[15, 16]], 0.12)[:, :2].mean(0) for s in here}
        for s in here:
            single[s].append(ankles[s])
        spread = [float(np.linalg.norm(a - b)) for a, b in itertools.combinations(ankles.values(), 2)]
        rows.append(dict(t=k / FPS, hips=np.round(X, 2).tolist(), miss_cm=r, feet_each_view={s: np.round(a, 2).tolist() for s, a in ankles.items()}, feet_apart_m=[round(float(np.median(spread)), 2), round(max(spread), 2)]))
        print(rows[-1])
    out["track"] = rows
    out["feet_apart_m"] = dict(middle=round(float(np.median([r["feet_apart_m"][0] for r in rows])), 2), worst=max(r["feet_apart_m"][1] for r in rows))
    d = np.array([r["hips"][:2] for r in rows])
    out["path_m"] = round(float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum()), 1)
    print(out["feet_apart_m"], "ran m", out["path_m"])

    # the flight, each view's clock free by a picture or so (view 3 fixed)
    _, trap, todo, _, _ = pickle.load(open(OUT / "flight.pkl", "rb"))
    F = json.loads((OUT / "flight.json").read_text())
    T = {(t["shot"], t["k"]): t for t in todo}
    P = F["pictures"]
    start = np.array(json.loads((OUT / "ball_at_pass.json").read_text())["position"])
    fine = np.linspace(-0.02, TRAP / FPS + 0.04, 400)
    ts = np.linspace(0, TRAP / FPS, 140)

    def at_times(z, t):
        g = np.linspace(0, TRAP / FPS + 0.05, 300)
        p = path(z, g, 300)
        return np.stack([np.interp(t, g, p[:, i]) for i in range(3)], 1)

    def run(P, z0, shifts=True, end=None):
        cams, xy, k = [T[p["shot"], p["k"]]["cam"] for p in P], np.array([p["xy"] for p in P]), np.array([p["k"] for p in P])
        w = np.array([[p["shot"] == s for s in VIEWS] for p in P], float)

        def res(q):
            X = at_times(q[:10], np.maximum((k + w @ (q[10:] * [1, 1, 0, 1])) / FPS, 0))
            e = np.array([c.project(x[None])[0] - y for c, x, y in zip(cams, X, xy)]).ravel() / 2
            more = [(q[:3] - start) / 0.1, [(q[6] - 0.006) / 0.004], q[7:10] / 2, q[10:] / (0.7 if shifts else 1e-6)]
            if end is not None:
                more.append((at_times(q[:10], np.array([TRAP / FPS]))[0] - end) / 0.4)
            return np.concatenate([e, *more])
        q = least_squares(res, np.r_[z0, np.zeros(4)], loss="soft_l1", x_scale=[.1, .1, .1, 1, 1, 1, .003, 1, 1, 1, .3, .3, .3, .3], max_nfev=100).x
        X = at_times(q[:10], np.maximum((k + w @ (q[10:] * [1, 1, 0, 1])) / FPS, 0))
        m = np.array([np.linalg.norm(c.project(x[None])[0] - y) * c.depth(x[None])[0] / c.focal for c, x, y in zip(cams, X, xy)])
        return q, m
    z0 = np.array([*start, *F["launch_ms"], F["drag_per_m"], *F["push_ms2"]])
    q, m = run(P, z0)
    A = path(q[:10], ts)
    who = np.array([p["shot"] for p in P])
    (OUT / "flight_z.json").write_text(json.dumps(dict(z=q[:10].tolist())))
    out["flight_with_shifts"] = dict(shift_pictures=dict(zip(VIEWS, np.round(q[10:], 2).tolist())), launch_speed_ms=round(float(np.linalg.norm(q[3:6])), 1), up_deg=round(float(np.degrees(np.arcsin(q[5] / np.linalg.norm(q[3:6])))), 1),
                                    top_m=round(float(A[:, 2].max()), 2), end=np.round(A[-1], 2).tolist(), length_m=round(float(np.linalg.norm(A[-1] - A[0])), 1), drag=round(float(q[6]), 4), push=np.round(q[7:10], 2).tolist(),
                                    miss_cm={s: [round(100 * float(np.median(m[who == s])), 1), round(100 * float(m[who == s].max()), 1)] for s in VIEWS})
    print(out["flight_with_shifts"])

    def off(sub, end=None):
        y, _ = run([p for p in P if p["shot"] in sub], z0 * [1, 1, 1, .9, 1.1, 1.1, 1, 0, 0, 0], shifts=len(sub) > 1, end=end)
        e = np.linalg.norm(path(y[:10], ts) - A, axis=1)
        return [round(float(np.median(e)), 2), round(float(e.max()), 2)]
    out["off_m_middle_worst"] = dict(two_views={"%d+%d" % c: off(c) for c in itertools.combinations(VIEWS, 2)}, one_view={s: off((s,)) for s in VIEWS}, one_view_and_trap_place={s: off((s,), trap) for s in VIEWS})
    print(out["off_m_middle_worst"])
    pics = []
    for p in P:
        if p["k"] in (5, 28, 55, 82, 109, 136):
            im = v.grab([PASS[p["shot"]] + p["k"]])[PASS[p["shot"]] + p["k"]]
            x, y = (int(a) for a in p["xy"])
            im = cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_CONSTANT)
            pics.append((p["shot"], p["k"], im[y:y + 80, x:x + 80]))
    from shared import sheet
    sheet([("%d +%d" % (a, b), c) for a, b, c in pics], "ball_seen.jpg", 6, 200)
    (OUT / "extra.json").write_text(json.dumps(out, indent=1))
