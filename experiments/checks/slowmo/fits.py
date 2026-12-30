"""All body fits for tests 1-5, in worker processes, each saved as it finishes (rerun to resume; an existing file is trusted, so use a new CACHE_DIR after changing sm.py).

The cost profile is made from several starts per speed, because one start often stops in a worse minimum: five independent ones (two for speeds outside 0.30-0.36), then twice from the best answers at the neighbouring speeds.

    uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python experiments/checks/slowmo/fits.py CACHE_DIR [--jobs 8]
"""
import argparse, multiprocessing, pickle, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
import sm
from sm import SLOW, REAL, SHOTS, EYE, THIRD
GRID = [.20, .22, .25, .28, .30, .32, THIRD, .345, .36, .38, .40, .45, .50]


def jobs():
    d = {v: "d" for v in SHOTS[1:]}; ds = {**d, **{v: "ds" for v in SLOW}}; J = {"ref": {}, "free": dict(free=ds)}; both = lambda r: dict.fromkeys(SLOW, r)   # noqa: E731
    # 1. wrong starts
    for r in (.2, .25, .4, .5): J[f"start {r}"] = dict(rate=both(r), free=ds)
    J["start .2/.5"] = dict(rate={"side_slow": .2, "pitch_level": .5}, free=ds)
    # spread of the recovered speed
    for k in range(8): J[f"block {k}"] = dict(free=ds, drop=(SLOW, k, 8))
    for v in REAL[1:]: J[f"without {v}"] = dict(free=ds, use=[q for q in SHOTS if q != v])
    J["without live"] = dict(free={**ds, "high_wide": ""}, use=SHOTS[1:])
    for v in SLOW: J[f"only {v}"] = dict(free=ds, use=[*REAL, v])
    for n, k in {"smooth x1/3": dict(smooth=1 / 3), "smooth x3": dict(smooth=3), "2D noise 5 %": dict(sig=.05)}.items(): J[n] = dict(free=ds, **k)
    # 2. pairs of slow shots at a wrong speed (feet, and the reference for test 5). The profile itself: profile_jobs()
    for r in (.30, THIRD, .36): J[f"profile both {r:.4f}"] = dict(rate=both(r), free=d)
    # 3. gravity: real-time shots only, contact frames by eye and freed; slow shots only
    rt = dict(use=list(REAL), c0=EYE, free={v: "d" for v in REAL[1:]}); J["real only"] = rt
    for k in range(8): J[f"real only block {k}"] = dict(rt, drop=(REAL, k, 8))
    for v in REAL: q = [w for w in REAL if w != v]; J[f"real only without {v}"] = dict(rt, use=q, free={q[1]: "d"})
    for n, k in {"smooth x1/3": dict(smooth=1 / 3), "smooth x3": dict(smooth=3)}.items(): J[f"real only {n}"] = dict(rt, **k)
    sl = dict(use=list(SLOW), free={"pitch_level": "d"})
    for r in GRID: J[f"slow only {r:.4f}"] = dict(sl, rate=both(r))
    for k in range(8): J[f"slow only block {k}"] = dict(sl, drop=(SLOW, k, 8))
    for n, k in {"smooth x1/3": dict(smooth=1 / 3), "smooth x3": dict(smooth=3)}.items(): J[f"slow only {n}"] = dict(sl, **k)
    # 4. ramp
    dsr = {**d, **{v: "dsr" for v in SLOW}}; J["ramp free"] = dict(free=dsr); J["ramp put in"] = dict(free=dsr, warp=both(.3))
    J["before contact"] = dict(free=ds, keep=dict.fromkeys(SLOW, (-99, 0))); J["after contact"] = dict(free=ds, keep=dict.fromkeys(SLOW, (0, 99)))
    for k in range(8):
        J[f"ramp block {k}"] = dict(free=dsr, drop=(SLOW, k, 8))
        for n, w in {"before": (-99, 0), "after": (0, 99)}.items(): J[f"{n} contact block {k}"] = dict(free=ds, keep=dict.fromkeys(SLOW, w), drop=(SLOW, k, 8))
    # 5. contact frame wrong on purpose
    for v in SHOTS:
        for k in (-2, -1, 1, 2):
            J[f"shift {v} {k:+d}"] = dict(free=d, shift={v: k})
            if abs(k) == 2 and v in REAL: J[f"shift60 {v} {k:+d}"] = dict(free=d, shift={v: k}, dlim=.06)
    return J


GRID24 = [.25, .30, .32, THIRD, .345, .36, .40]; STARTS = {"plain": {}, "clock +20 ms": dict(dt0=.02), "clock -20 ms": dict(dt0=-.02), "body moved 1": dict(jitter=(1, .05)), "body moved 2": dict(jitter=(2, .05))}


def points():
    """Every point of the cost profiles -> fit arguments, and its neighbours. One spline range for all, so that costs can be compared. 'free' = speed freed as well: the bottom of the curve."""
    d = {v: "d" for v in SHOTS[1:]}; T = {}
    for p, grid in (("profile", GRID), ("profile24", GRID24)):
        for v in SLOW:
            q = dict(use=[*REAL, v], rng=sm.RANGE, **(dict(maxoff=24) if p == "profile24" else {})); nm = [f"{p} {v} {r:.4f}" for r in grid]; mid = f"{p} {v} free"
            for i, r in enumerate(grid): T[nm[i]] = dict(q, rate={v: r}, free=d), [*nm[max(0, i - 1):i], *nm[i + 1:i + 2], *([mid] if .3 <= r <= .36 else [])]
            T[mid] = dict(q, free={**d, v: "ds"}), [n for n, r in zip(nm, grid) if .32 <= r <= .345]
    return T


def path(cache, n): return cache / (n.replace(" ", "_").replace("/", "-") + ".pkl")


def tries(cache, n):
    """All finished fits of one profile point: {start: result}"""
    out = {}
    for f in sorted(cache.glob(path(cache, n + " @ ").stem + "*.pkl")): r = pickle.loads(f.read_bytes()); out[r["name"].split(" @ ")[1]] = r
    return {k: r for k, r in out.items() if "error" not in r}


def best(cache, n): q = tries(cache, n); k = min(q, key=lambda k: q[k]["cost_all"]); return k, q[k]


def one(a):
    f, n, k = a; t = time.time()
    try: r = sm.fit(n, **k)
    except Exception as e: r = dict(name=n, error=repr(e))
    r["sec"] = time.time() - t; f.write_bytes(pickle.dumps(r)); print(n, "ERROR " + r["error"] if "error" in r else f"cost {r['cost_all']:.0f} g {r['g']} " + str({v: (round(float(q["rate"]), 4), round(float(q["dt_ms"]), 1)) for v, q in r["shots"].items()}), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cache", type=Path); a.add_argument("--jobs", type=int, default=8); a = a.parse_args(); a.cache.mkdir(exist_ok=True, parents=True)
    with multiprocessing.get_context("spawn").Pool(a.jobs) as p:
        def go(J): T = [(path(a.cache, n), n, k) for n, k in J.items()]; T = [t for t in T if not t[0].exists()]; print(len(T), "fits", flush=True); p.map(one, T, chunksize=1)
        T = points(); go(jobs() | {f"{n} @ {s}": dict(k, **q) for s, q in STARTS.items() for n, (k, _) in T.items() if s in ("plain", "clock +20 ms") or n.endswith("free") or .3 <= float(n.split()[-1]) <= .36})
        for w in (1, 2): B = {n: path(a.cache, f"{n} @ {best(a.cache, n)[0]}") for n in T}; go({f"{n} @ pass {w} from {m.split()[-1]}": dict(k, near=str(B[m])) for n, (k, nb) in T.items() for m in nb})
