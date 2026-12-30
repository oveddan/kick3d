"""Question 6, second half: one flight through what the finders saw (no calls). Every start angle is tried; the flight most pictures agree with is
kept and fitted; then each view is left out in turn, each view is tried alone, and each instant is triangulated without any flight at all."""
import itertools
import json
import pickle

from shared import OUT, np
from flight import FPS, TRAP, VIEWS, path
from scipy.optimize import least_squares

NEAR = 0.6          # metres: a sighting this close to the flight counts as the ball


def miss_m(t, X):
    """metres, sideways, from each candidate of this picture to X"""
    c = t["cam"]
    q = c.project(X[None])[0]
    return np.array([np.linalg.norm(a["xy"] - q) for a in t["cands"]]) * float(c.depth(X[None])[0]) / c.focal


def score(z, todo):
    P = {t["k"]: None for t in todo}
    ks = sorted(P)
    P = dict(zip(ks, path(z, np.array(ks) / FPS)))
    s = 0
    for t in todo:
        if t["cands"]:
            e = miss_m(t, P[t["k"]])
            s += max(np.maximum(0, 1 - (e / 1.5) ** 2) * np.array([a["conf"] for a in t["cands"]]))
    return s


def chosen(z, todo, near):
    ks = sorted({t["k"] for t in todo})
    P = dict(zip(ks, path(z, np.array(ks) / FPS)))
    got = []
    for t in todo:
        if t["cands"]:
            e = miss_m(t, P[t["k"]])
            ok = [i for i in np.argsort(e) if e[i] < near]
            if ok:
                i = max(ok, key=lambda i: t["cands"][i]["conf"] - e[i] / near / 2)
                got.append((t, t["cands"][i], float(e[i])))
    return got


def fit(z, got, start):
    ks = sorted({t["k"] for t, _, _ in got})

    def res(p):
        P = dict(zip(ks, path(p, np.array(ks) / FPS)))
        return np.concatenate([(t["cam"].project(P[t["k"]][None])[0] - a["xy"]) * t["size"] / t["cam"].focal * t["cam"].focal / t["size"] / 3 for t, a, _ in got] +
                              [(p[:3] - start) / 0.1, [(p[6] - 0.006) / 0.004], p[7:10] / 2])
    return least_squares(res, z, loss="soft_l1", x_scale=[.1, .1, .1, 1, 1, 1, .003, 1, 1, 1], max_nfev=60).x


def whole(todo, start, trap, seeds=None):
    T, best = TRAP / FPS, None
    for up in ([None] if seeds is not None else np.arange(4, 17, 1.0)):
        if seeds is None:           # the drag that brings it to the trap at the right moment is found with the launch
            z = least_squares(lambda u: np.r_[path([*start, u[0], u[1], up, u[2] * 0.01, 0, 0, u[3]], T)[0] - trap, u[3] / 20], [(trap - start)[0] / T, (trap - start)[1] / T, 0.6, 0]).x
            z = np.array([*start, z[0], z[1], up, z[2] * 0.01, 0, 0, z[3]])
        else:
            z = seeds
        for near in (2.0, 1.2, NEAR, NEAR):
            got = chosen(z, todo, near)
            if len(got) < 5:
                break
            z = fit(z, got, start)
        s = score(z, todo)
        if best is None or s > best[0]:
            best = s, z
    return best


if __name__ == "__main__":
    guess, trap, todo, sam, det = pickle.load(open(OUT / "flight.pkl", "rb"))
    start = np.array(json.loads((OUT / "ball_at_pass.json").read_text())["position"])
    s, z = whole(todo, start, trap)
    ts = np.linspace(0, TRAP / FPS, 140)
    P = path(z, ts)
    got = chosen(z, todo, NEAR)
    print("score", round(s, 1), "launch", np.round(z[3:6], 1), "speed", round(float(np.linalg.norm(z[3:6])), 1), "drag", round(z[6], 4), "push", np.round(z[7:], 2), "top", round(P[:, 2].max(), 2), "end", np.round(P[-1], 2), "trap", np.round(trap, 2))
    out = dict(launch_ms=np.round(z[3:6], 1).tolist(), launch_speed_ms=round(float(np.linalg.norm(z[3:6])), 1), drag_per_m=round(float(z[6]), 4), push_ms2=np.round(z[7:], 2).tolist(), top_m=round(float(P[:, 2].max()), 2),
               end=np.round(P[-1], 2).tolist(), calls=dict(sam3=sam, detector=det), views={}, pictures=[])
    where = dict(zip(sorted({t["k"] for t in todo}), path(z, np.array(sorted({t["k"] for t in todo})) / FPS)))
    for v in VIEWS:
        mine = [t for t in todo if t["shot"] == v]
        seen = [g for g in got if g[0]["shot"] == v]
        inside = 0
        for t in mine:
            q = t["cam"].project(where[t["k"]][None])[0]
            inside += bool((q > 0).all() and q[0] < 1920 and q[1] < 1080)
        by = {n: len({t["k"] for t in mine for a in t["cands"] if a["by"] == n and miss_m(dict(t, cands=[a]), where[t["k"]])[0] < NEAR}) for n in ("SAM 3", "the detector")}
        out["views"][v] = dict(looked=len(mine), in_picture=inside, found=len(seen), by=by, missing=[t["k"] for t in mine if t["k"] not in [g[0]["k"] for g in seen]], miss_cm=round(100 * float(np.median([g[2] for g in seen])), 1), worst_cm=round(100 * max(g[2] for g in seen), 1))
        print(v, out["views"][v])
    for t, a, e in got:
        out["pictures"].append(dict(shot=t["shot"], k=t["k"], xy=np.round(a["xy"], 1).tolist(), wide=round(a["wide"], 1), conf=round(a["conf"], 2), by=a["by"], miss_cm=round(100 * e, 1)))
    # no flight at all: each instant by itself
    alone = []
    for k in sorted(where):
        here = [(t, a) for t, a, _ in got if t["k"] == k]
        if len(here) >= 2:
            X = least_squares(lambda X: np.concatenate([(t["cam"].project(X[None])[0] - a["xy"]) for t, a in here]), where[k]).x
            r = max(np.linalg.norm(t["cam"].project(X[None])[0] - a["xy"]) * t["cam"].depth(X[None])[0] / t["cam"].focal for t, a in here)
            alone.append(dict(k=k, position=np.round(X, 2).tolist(), views=[t["shot"] for t, _ in here], miss_cm=round(100 * float(r), 1), from_flight_cm=round(100 * float(np.linalg.norm(X - where[k])), 1)))
            print(alone[-1])
    out["instants"] = alone
    for v in VIEWS:
        _, y = whole([t for t in todo if t["shot"] != v], start, trap, z)
        out.setdefault("without_view_moves_cm", {})[v] = [round(100 * float(x), 1) for x in (np.median(np.linalg.norm(path(y, ts) - P, axis=1)), np.linalg.norm(path(y, ts) - P, axis=1).max())]
        mine = [g for g in got if g[0]["shot"] == v]
        y = fit(guess, mine, start)
        out.setdefault("one_view_only_moves_cm", {})[v] = [round(100 * float(x), 1) for x in (np.median(np.linalg.norm(path(y, ts) - P, axis=1)), np.linalg.norm(path(y, ts) - P, axis=1).max())]
    print("without", out["without_view_moves_cm"], "\nalone", out["one_view_only_moves_cm"])
    (OUT / "flight.json").write_text(json.dumps(out, indent=1))
