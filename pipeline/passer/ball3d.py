"""Level (c). The ball from the pass to the trap, every second picture. The flight fitted on the sample (flight_fit.py, extra.py) only says where to look:
a small crop to our ball detector in each of the four camera places, and to SAM 3 where the detector sees nothing. A point is `measured` only where two or
more camera places see the ball and their lines of sight pass within LIMIT of one point (and no other choice of views gives another place); elsewhere the flight's own point is given and called `fitted`.
The views' clocks differ by up to a picture. A sighting is carried to the shared instant with the flight's movement over that fraction of a picture, no more.
LIMIT and WILD were set after a first run at 0.40 m, which let one wrong sighting near 2.2 s through.
Paid calls through the key helper, answers kept in out/ball_cache. Writes out/ball3d.json."""
import itertools
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

from shared import OUT, np, video
import ball
from cameras import PASS
from clocks import late
from flight import FPS, TRAP, VIEWS, path
from person import window_cameras
from scipy.optimize import least_squares

HALF, LIMIT, NEAR = 160, 0.12, 1.0      # px; metres a line of sight may pass the point; metres from the flight within which a sighting is the ball
WILD = 0.6                              # metres from the flight: two views from nearly one side can agree by chance on a point far away
MOST_CALLS = 480


def meet(use):
    A = sum(np.eye(3) - np.outer(d, d) for _, d in use)
    return np.linalg.solve(A, sum((np.eye(3) - np.outer(d, d)) @ p for p, d in use))


def off(X, one):
    return float(np.linalg.norm(np.cross(X - one[0], one[1])))


if __name__ == "__main__":
    v, fitted, F = video(), pickle.load(open(OUT / "joint.pkl", "rb")), json.loads((OUT / "flight_z.json").read_text())
    z, trap_t = np.array(F["z"]), (TRAP + late(0)) / FPS         # the trap is a picture of shot 0
    g = np.linspace(0, 3.0, 1500)
    G = path(z, g, 1500)
    fly = lambda t: np.array([np.interp(t, g, G[:, i]) for i in range(3)])      # noqa: E731
    ks = list(range(0, TRAP + 1, 2))
    cams = {s: window_cameras(v, fitted, s, PASS[s], 2, TRAP + 2) for s in VIEWS}
    pics = {}
    sam, det = ball.Sam(OUT / "ball_cache"), ball.Detector(OUT / "ball_cache")
    todo = []
    for s in VIEWS:
        got = v.grab([PASS[s] + k for k in ks if PASS[s] + k in cams[s]])
        for k in ks:
            if PASS[s] + k in got:
                c, X = cams[s][PASS[s] + k], fly(max(0, (k + late(s)) / FPS))
                q = c.project(X[None])[0]
                if (q > 0).all() and q[0] < 1920 and q[1] < 1080:
                    x0, y0 = (int(a) for a in np.clip(q - HALF, 0, [1920 - 2 * HALF, 1080 - 2 * HALF]))
                    todo.append(dict(shot=s, k=k, cam=c, X=X, q=q, corner=(x0, y0), part=got[PASS[s] + k][y0:y0 + 2 * HALF, x0:x0 + 2 * HALF].copy(), size=float(c.focal * 0.22 / c.depth(X[None])[0])))

    def ask(t, finder):
        if sam.calls + det.calls >= MOST_CALLS:
            return None
        best = None
        for ring, conf in finder.masks(t["part"]):
            r = np.array(ring, float)
            lo, hi = r.min(0), r.max(0)
            xy = (lo + hi) / 2 + t["corner"]
            e = float(np.linalg.norm(xy - t["q"])) / t["size"] * 0.22
            if conf >= 0.3 and e < NEAR and 0.5 * t["size"] < max(hi - lo) < 4.5 * t["size"] + 6 and (best is None or conf - e / 2 > best["conf"] - best["from_flight"] / 2):
                best = dict(xy=xy, conf=conf, from_flight=e, by=finder.name)
        return best
    errors = []

    def both(t):
        for finder in (det, sam):
            try:
                a = ask(t, finder)
            except RuntimeError as error:
                errors.append(str(error)[:120])
                a = None
            if a:
                return dict(t, seen=a)
        return dict(t, seen=None)
    with ThreadPoolExecutor(8) as run:
        todo = list(run.map(both, todo))
    print("calls", det.calls, sam.calls, "errors", len(errors), sorted(set(errors))[:3])
    rows, away = [], {s: [] for s in VIEWS}
    for k in ks:
        t = k / FPS
        if t > trap_t + 1e-9:
            break
        use, by = {}, {}
        for x in todo:
            if x["k"] == k and x["seen"]:
                d = x["cam"].rays(x["seen"]["xy"][None])[0]
                shift = fly(t) - fly(max(0, (k + late(x["shot"])) / FPS))
                use[x["shot"]], by[x["shot"]] = (x["cam"].position + shift, d), x["seen"]["by"]
        n0 = len(use)
        miss = {}
        for size in range(len(use), 1, -1):         # the most views that agree; of equally many, those that agree best
            tries = []
            for some in itertools.combinations(use, size):
                X = meet([use[s] for s in some])
                e = {s: off(X, use[s]) for s in some}
                if max(e.values()) <= LIMIT and np.linalg.norm(X - fly(t)) < WILD:
                    tries.append((max(e.values()), some, X, e))
            if tries:
                _, some, X, miss = min(tries, key=lambda x: x[0])
                if any(np.linalg.norm(y[2] - X) > LIMIT for y in tries):        # different views give different places and nothing says which is right
                    miss = {}
                    break
                use = {s: use[s] for s in some}
                break
        if not miss:
            use = {}
        if len(use) >= 2:
            more = [float(np.linalg.norm(meet([o for w, o in use.items() if w != s]) - X)) for s in use] if len(use) > 2 else []
            for s, m in miss.items():
                away[s].append(m)
            rows.append(dict(t=t, xyz=np.round(X, 3).tolist(), kind="measured", views=list(use), miss_cm={s: round(100 * m, 1) for s, m in miss.items()}, without_one_view_cm=round(100 * max(more), 1) if more else None,
                             from_flight_cm=round(100 * float(np.linalg.norm(X - fly(t))), 1), left_out=n0 - len(use)))
        else:
            rows.append(dict(t=t, xyz=np.round(fly(t), 3).tolist(), kind="fitted", views=list(use)))
    m = [r for r in rows if r["kind"] == "measured"]
    turn = np.array([100 * np.linalg.norm(np.array(b["xyz"]) - (np.array(a["xyz"]) + c["xyz"]) / 2) for a, b, c in zip(rows, rows[1:], rows[2:]) if a["kind"] == b["kind"] == c["kind"] == "measured"])
    facts = dict(instants=len(rows), measured=len(m), fitted_at=[r["t"] for r in rows if r["kind"] == "fitted"], by_views={n: sum(len(r["views"]) == n for r in m) for n in (2, 3, 4)},
                 seen={s: [sum(bool(x["seen"]) for x in todo if x["shot"] == s), sum(x["shot"] == s for x in todo)] for s in VIEWS}, by_sam=sum(bool(x["seen"]) and x["seen"]["by"] == "SAM 3" for x in todo),
                 miss_cm={s: [round(100 * float(np.median(a)), 1), round(100 * max(a), 1)] for s, a in away.items()},
                 without_one_view_cm=[float(np.median([r["without_one_view_cm"] for r in m if r["without_one_view_cm"]])), max(r["without_one_view_cm"] or 0 for r in m)],
                 from_flight_cm=[float(np.median([r["from_flight_cm"] for r in m])), max(r["from_flight_cm"] for r in m)], off_middle_of_neighbours_cm=[round(float(np.median(turn)), 1), round(float(turn.max()), 1)],
                 highest=max(m, key=lambda r: r["xyz"][2])["xyz"], trap_t=trap_t, calls=dict(detector=det.calls, sam3=sam.calls), errors=len(errors))
    print(json.dumps(facts, indent=0))
    print([(round(r["t"], 2), r["xyz"], r["views"]) for r in rows[:4] + rows[-4:]])
    (OUT / "ball3d.json").write_text(json.dumps(dict(points=rows, facts=facts)))
