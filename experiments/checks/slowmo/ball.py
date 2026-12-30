"""Test 6: the ball's flight against the same clocks. Saved ball positions (pipeline/ronaldo/auto/speed.json, 65 of them, placed roughly by eye and snapped to the blob), v2 cameras.

    uv run -q --with numpy --with scipy --with opencv-python-headless python experiments/checks/slowmo/ball.py        # -> ball.json

Same flight as pipeline/ronaldo/auto/speed.py (contact point, velocity in and out, drag, small constant swerve, gravity 9.81) with a free ramp and a free gravity added.
NOT independent of the clocks used in the body fit: the 1/3 and the contact frames came from this very ball fit. The body never used the ball positions, so ball against body IS a cross-check.
Incoming or outgoing flight is chosen by the fixed contact frame C (speed.py), not by the contact time being fitted. That matters only if the fitted contact crosses a picture; crossings() counts them.
`rate_sd`, `ramp_sd`, `g_sd` are formal (from the curvature of the fit). The errors to quote are in `resampled`: the scatter over 60 fits, each without a random fifth of the positions, scaled by sqrt(.8 / .2).
"""
import json, sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "pipeline/ronaldo/auto")); import speed as SP  # noqa: E402
SAVED = json.loads((ROOT / "pipeline/ronaldo/auto/speed.json").read_text()); SHOTS = SP.SHOTS; SLOW = ["side_slow", "pitch_level"]; C = SP.CONTACT; REAL = SHOTS[:3]


def load(cams):
    V = json.loads((ROOT / {"v2": "pipeline/ronaldo/cam2/cameras_v2.json", "stored": "pipeline/ronaldo/cameras.json"}[cams]).read_text())["views"]; cam = {s: {int(e["frame"]): e["camera"] for e in V[s]["frames"].values() if e.get("camera")} for s in SHOTS}
    obs = [(k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1]), np.array(p)) for k, p in SAVED["ball_px"].items()]; return cam, [o for o in obs if o[1] in cam[o[0]]]


def fly(P, v, t, g, a, n=8):
    f = lambda s: np.r_[s[3:], -SP.DRAG * np.linalg.norm(s[3:]) * s[3:] - [0, 0, g] + a]   # noqa: E731
    s, h = np.r_[P, v], t / n
    for _ in range(n): k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3); s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[:3]


def fit(cam, obs, start=1 / 3, fixed=None, shots=SHOTS, side="both", swerve=4.0, gfree=False, ramp=False, own=None):
    """fixed: {shot: rate}; every other slow shot's rate is free from `start`. ramp: speed changes linearly through each slow shot. own: residual weights"""
    obs = [o for i, o in enumerate(obs) if o[0] in shots and (side == "both" or (o[1] > C[o[0]]) == (side == "after")) and (own is None or own[i])]; fixed = fixed or {}; sl = [s for s in SLOW if s in shots]; fr = [s for s in sl if s not in fixed]; nr, ns = len(fr), len(shots); live0 = 15 + nr
    def unpack(x):
        rate = {s: 1. for s in REAL} | fixed | {s: x[15 + i] for i, s in enumerate(fr)}; c0 = {s: C[s] + x[live0 + i] for i, s in enumerate(shots)}; q = live0 + ns; rp = dict(zip(sl, x[q:q + len(sl)])) if ramp else {}; return rate, c0, rp, x[-1] if gfree else 9.81
    def raw(x):
        rate, c0, rp, g = unpack(x); out = []
        for s, f, uv in obs:
            t = (f - c0[s]) * rate[s] / 25; t = t + rp.get(s, 0) * t * t; aft = f > C[s]; out.append(SP.project(cam[s][f], fly(x[:3], x[6:9] if aft else x[3:6], t, g, x[12:15] if aft else x[9:12])) - uv)
        return np.array(out)
    x0 = np.r_[[11.4, -2.0, 2.3], [0, 5, -4], [-18, 4, 3], [0.] * 6, [start] * nr, [0.] * ns, [0.] * (len(sl) if ramp else 0), [9.81] * gfree]
    # contact frames held within a couple of pictures of the by-eye frame when only one side of the flight is used (nothing else pins them)
    r = least_squares(lambda x: np.r_[raw(x).ravel() / 2, x[9:15] / max(swerve, 1e-3), x[live0:live0 + ns] / 2.0], x0, loss="soft_l1", x_scale=np.r_[[1] * 3, [5] * 6, [3] * 6, [.2] * nr, [.5] * ns, [1.] * (len(sl) if ramp else 0), [5.] * gfree], max_nfev=400)
    rate, c0, rp, g = unpack(r.x); sd = np.sqrt(np.maximum(np.diag(np.linalg.pinv(r.jac.T @ r.jac)) * max(1, 2 * r.cost / max(1, 2 * len(obs) - len(r.x))), 0)); e = np.linalg.norm(raw(r.x), axis=1); q = live0 + ns
    return dict(cost=2 * r.cost, rate={s: rate[s] for s in sl}, rate_sd={s: sd[15 + i] for i, s in enumerate(fr)}, contact=c0, contact_sd=dict(zip(shots, sd[live0:].tolist())), ramp=rp, ramp_sd=dict(zip(sl, sd[q:q + len(sl)].tolist())) if ramp else {}, g=g, g_sd=float(sd[-1]) if gfree else None, median_px={s: float(np.median([a for a, o in zip(e, obs) if o[0] == s])) for s in shots if any(o[0] == s for o in obs)}, n=len(obs))


def crossings(q, obs): return sum((o[1] > C[o[0]]) != (o[1] > q["contact"][o[0]]) for o in obs if o[0] in q["contact"])


def main():
    R = {}; clean = lambda o: json.loads(json.dumps(o, default=float))   # noqa: E731
    for cams in ("v2", "stored"):
        cam, obs = load(cams); Q = R[cams] = {}
        Q["starts"] = {str(s): fit(cam, obs, start=s) for s in (.2, .25, 1 / 3, .4, .5)}
        for side in ("after", "before"): Q[side + "_only"] = {str(s): fit(cam, obs, start=s, side=side) for s in (.2, 1 / 3, .5)}
        Q["one_slow_shot"] = {v: fit(cam, obs, shots=REAL + [v]) for v in SLOW}; Q["ramp"] = fit(cam, obs, ramp=True); Q["third_fixed"] = fit(cam, obs, fixed=dict.fromkeys(SLOW, 1 / 3)); Q["no_swerve"] = fit(cam, obs, swerve=0)
        Q["gravity_real_time_only"] = {"swerve_0": fit(cam, obs, shots=REAL, swerve=0, gfree=True), "swerve_4": fit(cam, obs, shots=REAL, gfree=True)}
        n = len(obs); Q["resampled"] = {}
        for name, k in {"free": {}, "after_only": dict(side="after"), "before_only": dict(side="before"), "ramp": dict(ramp=True), "gravity_real_time_only": dict(shots=REAL, gfree=True)}.items():
            rng = np.random.default_rng(0); B = []
            for _ in range(60): q = fit(cam, obs, own=rng.random(n) > .2, **k); B.append([*q["rate"].values(), *(q["ramp"].values() if name == "ramp" else []), *([q["g"]] if "gfree" in k else [])])       # drop a random fifth of the positions
            sd = (np.std(B, 0) * np.sqrt(.8 / .2)).tolist(); Q["resampled"][name] = dict(g_sd=sd[-1]) if "gfree" in k else dict(rate_sd=dict(zip(SLOW, sd)), **(dict(ramp_sd=dict(zip(SLOW, sd[2:]))) if name == "ramp" else {}))
        Q["pictures_on_the_wrong_side_of_the_fitted_contact"] = {"free": crossings(Q["starts"][str(1 / 3)], obs), "ramp": crossings(Q["ramp"], obs), "after_only": crossings(Q["after_only"]["0.5"], [o for o in obs if o[1] > C[o[0]]]), "third_fixed": crossings(Q["third_fixed"], obs)}
        Q["profile"] = {f"{r:.4f}": {v: fit(cam, obs, shots=REAL + [v], fixed={v: r})["cost"] for v in SLOW} for r in (.2, .22, .25, .28, .3, .32, 1 / 3, .345, .36, .38, .4, .45, .5)}
        p = lambda q: ({s: round(v, 4) for s, v in q["rate"].items()}, {s: round(v, 4) for s, v in q["rate_sd"].items()}, round(q["cost"], 1), {s: round(v, 1) for s, v in q["median_px"].items()})   # noqa: E731
        print("==", cams, n)
        for k in Q["starts"]: print("start", k, *p(Q["starts"][k]))
        for side in ("after", "before"):
            for k, q in Q[side + "_only"].items(): print(side, k, *p(q))
        for k, q in Q["one_slow_shot"].items(): print("alone", *p(q))
        print("fixed", *p(Q["third_fixed"])); print("noswerve", *p(Q["no_swerve"])); print("ramp", *p(Q["ramp"]), Q["ramp"]["ramp"], Q["ramp"]["ramp_sd"]); print("resampled", Q["resampled"], "crossings", Q["pictures_on_the_wrong_side_of_the_fitted_contact"]); print("contact", Q["third_fixed"]["contact"], Q["starts"]["0.3333333333333333"]["contact"])
        print("g", {k: (q["g"], q["g_sd"], q["median_px"]) for k, q in Q["gravity_real_time_only"].items()}); print({k: {s: round(c, 1) for s, c in q.items()} for k, q in Q["profile"].items()}, flush=True)
    (HERE / "ball.json").write_text(json.dumps(clean(R), indent=1))


if __name__ == "__main__": main()
