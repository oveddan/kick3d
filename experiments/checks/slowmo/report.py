"""Collect everything into results.json and figure.jpg.

    uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python experiments/checks/slowmo/report.py CACHE_DIR
"""
import json, pickle, sys
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import sm
from sm import TF, SLOW, REAL, SHOTS, THIRD, HERE
from fits import GRID, GRID24, STARTS, best, jobs, tries
TX = np.arange(-.5, .5001, .005); FEET = [TF.I[f"{s}_{j}"] for s in ("left", "right") for j in ("ankle", "toe")]; KICK = [TF.RA, TF.RT]
CACHE = Path(sys.argv[1]); G = {}
for n in jobs():
    f = CACHE / (n.replace(" ", "_").replace("/", "-") + ".pkl"); G[n] = pickle.loads(f.read_bytes()) if f.exists() else dict(error="not run")
bad = {n: r["error"] for n, r in G.items() if "error" in r}; print("missing or failed:", bad)
ok = lambda n: "error" not in G[n]   # noqa: E731
jk = lambda x: float(np.sqrt((len(x) - 1) / len(x) * ((np.array(x) - np.mean(x)) ** 2).sum()))   # noqa: E731


def at(X, t): return np.array([[np.interp(t, TX, X[:, j, k]) for k in range(3)] for j in range(16)]).transpose(2, 0, 1)


def foot_px(P, X):
    """How far his feet move in the real-time pictures if the slow replay's answer is drawn in at the wrong moment."""
    out = {}
    for s in REAL:
        q = [p for p in P if TF.SHOTS[p["s"]] == s and abs(p["t"]) <= .45]; cam = TF.Cams(q); t = np.array([p["t"] for p in q]); H = np.array([p["H"] for p in q]); u0 = cam.proj(at(X, t))[0]; o = out[s] = {"his_height_px": float(np.median(H))}
        for name, t2 in {"0.30": t * THIRD / .30, "0.32": t * THIRD / .32, "0.345": t * THIRD / .345, "0.36": t * THIRD / .36, "time zero 5 ms off": t + .005, "time zero 13 ms off (one slow picture)": t + .0133}.items():
            d = np.linalg.norm(cam.proj(at(X, t2))[0] - u0, axis=-1); w = {"within 0.1 s": abs(t) <= .1, "0.1-0.25 s": (abs(t) > .1) & (abs(t) <= .25), "0.25-0.45 s": abs(t) > .25}
            o[name] = {k: dict(feet_median=float(np.median(d[m][:, FEET])), feet_max=float(d[m][:, FEET].max()), kicking_foot_max=float(d[m][:, KICK].max())) for k, m in w.items()}
    return out


def held(P, X):
    """The body from the real-time shots only against each slow shot, over speed AND time zero. No slow picture shaped this body. Its time zero is live picture 431, 18 ms after the 430.55 used elsewhere, so a time zero of about -18 ms here means agreement. Best leg/arm labels are chosen per picture; errors capped at 30 % of his height."""
    out = {}; R = np.arange(.24, .46, .005); D = np.arange(-60, 61, 5) / 1000
    for s in SLOW:
        q = [p for p in P if TF.SHOTS[p["s"]] == s and p["usable"]]; off = np.array([p["e"]["frame"] - sm.C0[s] for p in q]); m = abs(off) <= 24; q = [p for p, k in zip(q, m) if k]; off = off[m]; cam = TF.Cams(q); H = np.array([p["H"] for p in q])[:, None]; U = np.array([p["K"] for p in q]); Z = np.zeros((len(R), len(D)))
        for i, r in enumerate(R):
            for j, d in enumerate(D):
                uv = cam.proj(at(X, np.clip(off * r / 25 + d, -.48, .48)))[0]; e = np.minimum(np.linalg.norm(uv - U, axis=-1) / H, .3); f = np.minimum(np.linalg.norm(uv - U[:, TF.MIR], axis=-1) / H, .3)
                for ch in TF.CH: k = f[:, ch].sum(1) < e[:, ch].sum(1); e[np.ix_(k, ch)] = f[np.ix_(k, ch)]
                Z[i, j] = e.mean()
        i, j = np.unravel_index(Z.argmin(), Z.shape); b = Z.min(1); out[s] = dict(speed=float(R[i]), time_zero_ms=float(D[j] * 1e3), error_pct=float(Z.min() * 100), error_pct_at={f"{r:.3f}": float(np.interp(r, R, b) * 100) for r in (.25, .3, THIRD, .36, .4)}, speeds=R.tolist(), best_over_time_zero=b.tolist(), time_zero_at_best=[float(D[k] * 1e3) for k in Z.argmin(1)])
    return out


def main():
    TF.configure("v2", SHOTS, "fit"); P, _ = TF.load(); P = sm.times(P); sh = lambda n, s: {k: float(v) for k, v in G[n]["shots"][s].items()}; R = {}   # noqa: E731
    sp = lambda n: {s: round(float(G[n]["shots"][s]["rate"]), 4) for s in SLOW if s in G[n]["shots"]}   # noqa: E731
    R["1_wrong_starts (tests the optimiser, not the speed)"] = {n: dict(speed=sp(n), cost=round(G[n]["cost_all"], 1)) for n in G if n.startswith("start") and ok(n)} | {"start 1/3": dict(speed=sp("free"), cost=round(G["free"]["cost_all"], 1))}
    bl = [n for n in G if n.startswith("block") and ok(n)]; var = [n for n in ("without high_wide", "without behind", "without live", "only side_slow", "only pitch_level", "smooth x1/3", "smooth x3", "2D noise 5 %") if ok(n)]
    R["1_speed"] = {s: dict(speed=sh("free", s)["rate"], formal_sd=sh("free", s)["rate_sd"], drop_a_block_sd=jk([sh(n, s)["rate"] for n in bl]), variants={n: round(sh(n, s)["rate"], 4) for n in var if s in G[n]["shots"]}, corr_time_zero_speed=G["free"]["corr"].get(s)) for s in SLOW}
    for s in SLOW: R["1_speed"][s]["with_no_joint_rejected (the optimisation the misfit numbers come from)"] = dict(speed=sh("free", s)["rate_all"], drop_a_block_sd=jk([sh(n, s)["rate_all"] for n in bl]))
    for s in SLOW: q = R["1_speed"][s]; v = list(q["variants"].values()); q["variant_range"] = [min(v), max(v)]
    R["2_profile"] = {}
    for s in SLOW:
        for p, grid in (("profile", GRID), ("profile24", GRID24)):
            nm = [f"{p} {s} {r:.4f}" for r in grid]; T = [tries(CACHE, n) for n in nm]; W = [best(CACHE, n) for n in nm]; cs = [w[1]["cost_all"] for w in W]; kf, fr = best(CACHE, f"{p} {s} free"); b = min(*cs, fr["cost_all"]); ind = [sorted(q[k]["cost_all"] for k in STARTS if k in q) for q in T]
            R["2_profile"][s + (" (within 24 pictures of contact)" if p == "profile24" else "")] = dict(
                speeds=list(grid), cost=cs, rise={f"{r:.3f}": round(c - b, 1) for r, c in zip(grid, cs)}, best_start=[w[0] for w in W], fits_tried=[len(q) for q in T], time_zero_ms=[float(w[1]["shots"][s]["dt_ms"]) for w in W],
                independent_starts=dict(costs=ind, spread=[c[-1] - c[0] for c in ind], plain_start_above_best=[q["plain"]["cost_all"] - c for q, c in zip(T, cs)], best_independent_above_best=[c[0] - x for c, x in zip(ind, cs)]),
                bottom=dict(speed=float(fr["shots"][s]["rate_all"]), cost=fr["cost_all"], start=kf, speed_with_bad_joints_rejected=float(fr["shots"][s]["rate"]), every_start={k: [float(q["shots"][s]["rate_all"]), q["cost_all"]] for k, q in tries(CACHE, f"{p} {s} free").items()}))
    R["2_speed_and_time_zero_against_real_time_body"] = held(P, G["real only"]["X"])
    ro = [n for n in G if n.startswith("real only") and ok(n)]; rb = [n for n in ro if "block" in n]; sb = [n for n in G if n.startswith("slow only block") and ok(n)]
    R["3_gravity"] = dict(real_time_only=dict(g=G["real only"]["g"], air=G["real only"]["air"], drop_a_block_sd=jk([G[n]["g"] for n in rb]), blocks=[G[n]["g"] for n in rb], variants={n: G[n]["g"] for n in ro if "block" not in n and n != "real only"}),
                          slow_only={f"{r:.4f}": dict(g=G[f"slow only {r:.4f}"]["g"], air=G[f"slow only {r:.4f}"]["air"]) for r in GRID if ok(f"slow only {r:.4f}")}, slow_only_block_sd=jk([G[n]["g"] for n in sb]), slow_only_variants={n: G[n]["g"] for n in ("slow only smooth x1/3", "slow only smooth x3") if ok(n)}, all_shots=G["free"]["g"])
    g3 = R["3_gravity"]["slow_only"]; rs = np.array([float(r) for r in g3]); gs = np.array([v["g"] for v in g3.values()], float); i = np.argsort(rs); R["3_gravity"]["speed_at_which_slow_shots_fall_at_9.81"] = float(np.interp(-9.81, -gs[i], rs[i]))
    g0, e0 = R['3_gravity']['real_time_only']['g'], R['3_gravity']['real_time_only']['drop_a_block_sd']; R['3_gravity']['speed_at_which_slow_shots_match_the_real_time_fall'] = [float(np.interp(-x, -gs[i], rs[i])) for x in (g0 + e0, g0, g0 - e0)]
    R["4_ramp"] = {n: {s: {l: sh(n, s)[k] for k, l in dict(rate="rate", rate_sd="rate_formal_sd", ramp="ramp", ramp_sd="ramp_formal_sd", dt_ms="dt_ms").items()} for s in SLOW} for n in ("ramp free", "ramp put in", "before contact", "after contact") if ok(n)}
    for n, m in {"ramp free": "ramp", "before contact": "before contact", "after contact": "after contact"}.items():        # the errors to quote
        for s in SLOW:
            for k in ("rate", "ramp", "dt_ms") if m == "ramp" else ("rate", "dt_ms"): x = [sh(f"{m} block {i}", s)[k] for i in range(8) if ok(f"{m} block {i}")]; R["4_ramp"][n][s][f"{k}_drop_a_block_sd"] = jk(x); R["4_ramp"][n][s][f"{k}_blocks"] = x
    R["5_contact_shift"] = {}
    ref = {s: float(G["profile both 0.3333"]["shots"][s]["dt_ms"]) for s in SHOTS}
    for n in G:
        if n.startswith("shift") and ok(n):
            _, s, k = n.split(); k = int(k); per = 40 * TF.RATE[s]; f = {v: float(G[n]["shots"][v]["dt_ms"]) - ref[v] for v in SHOTS}
            R["5_contact_shift"][n] = dict(put_in_ms=k * per, found_ms=f[s] if s != "live" else -float(np.mean([f[v] for v in SHOTS[1:]])), others={v: round(x, 1) for v, x in f.items() if v != s}, cost_rise=G[n]["cost_all"] - G["profile both 0.3333"]["cost_all"])
    X = G["ref"]["X"]; R["foot_error_px"] = foot_px(P, X)
    alt = {}
    for s in REAL:
        q = [p for p in P if TF.SHOTS[p["s"]] == s and abs(p["t"]) <= .45]; cam = TF.Cams(q); t = np.array([p["t"] for p in q]); u0 = cam.proj(at(G["profile both 0.3333"]["X"], t))[0]
        alt[s] = {r: dict(feet_median=float(np.median(d[:, FEET])), feet_p90=float(np.percentile(d[:, FEET], 90))) for r in ("0.3000", "0.3600") for d in [np.linalg.norm(cam.proj(at(G[f"profile both {r}"]["X"], t))[0] - u0, axis=-1)]}
    R["foot_error_px_after_refitting_the_body_at_that_speed"] = alt
    # events read by eye in enlarged pictures: (frame, +-)
    E = dict(live={"cross struck": (392.3, .4), "his strike": (431, .5), "ball meets net": (451.5, .5)}, side_slow={"cross struck": (2588.2, .5), "his strike": (2704, .5), "ball meets net": (2765.5, .7)}, pitch_level={"his strike": (3160, .5), "ball meets net": (3221, .7)}); ev = {}
    for s in SLOW:
        k = list(E[s])
        for i, a in enumerate(k):
            for b in k[i + 1:]: L_, S_ = E["live"][b][0] - E["live"][a][0], E[s][b][0] - E[s][a][0]; r = L_ / S_; ev[f"{s}: {a} -> {b}"] = dict(live_pictures=round(L_, 1), slow_pictures=round(S_, 1), speed=r, speed_err=r * float(np.hypot(np.hypot(E["live"][a][1], E["live"][b][1]) / L_, np.hypot(E[s][a][1], E[s][b][1]) / S_)))
    R["events_by_eye"] = dict(frames=E, speed=ev); R["boards"] = json.loads((HERE / "boards.json").read_text())["compare"]; R["pictures"] = json.loads((HERE / "pictures.json").read_text())
    B = json.loads((HERE / "ball.json").read_text())["v2"]; S = B["resampled"]; F = B["starts"]["0.2"]
    R["6_ball"] = dict(note="sd = scatter over fits without a random fifth of the positions, scaled to the full set; formal_sd = from the curvature of the fit", n=F["n"], free=dict(speed=F["rate"], sd=S["free"]["rate_sd"], formal_sd=F["rate_sd"], cost=F["cost"], speed_from_every_start={k: v["rate"] for k, v in B["starts"].items()}),
                       ramp=dict(speed=B["ramp"]["rate"], sd=S["ramp"]["rate_sd"], formal_sd=B["ramp"]["rate_sd"], ramp=B["ramp"]["ramp"], ramp_sd=S["ramp"]["ramp_sd"], ramp_formal_sd=B["ramp"]["ramp_sd"], cost=B["ramp"]["cost"]), third_fixed=dict(cost=B["third_fixed"]["cost"]), no_swerve=dict(speed=B["no_swerve"]["rate"], formal_sd=B["no_swerve"]["rate_sd"], cost=B["no_swerve"]["cost"]),
                       **{k: dict(speed=B[k]["0.5"]["rate"], sd=S[k]["rate_sd"], formal_sd=B[k]["0.5"]["rate_sd"]) for k in ("after_only", "before_only")}, gravity_real_time_only={k: dict(g=v["g"], formal_sd=v["g_sd"], **(dict(sd=S["gravity_real_time_only"]["g_sd"]) if k == "swerve_4" else {})) for k, v in B["gravity_real_time_only"].items()}, profile_cost=B["profile"],
                       pictures_on_the_wrong_side_of_the_fitted_contact=B["pictures_on_the_wrong_side_of_the_fitted_contact"])
    R["failed_fits"] = bad; R["check_reproduces_stored_fit"] = dict(g=G["ref"]["g"], clocks_ms=ref)
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=float)); figure(R, B); print(json.dumps({k: v for k, v in R.items() if k not in ("pictures", "boards")}, default=lambda x: round(float(x), 5))[:30000])


def figure(R, B):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); f, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5)); col = {"side_slow": "#2a78d6", "pitch_level": "#d9660b"}; nm = {"side_slow": "side slow", "pitch_level": "pitch level"}
    for s in SLOW:
        q = R["2_profile"][s]; a.plot(q["speeds"], np.array(list(q["rise"].values())) + 1, "o-", color=col[s], ms=4, lw=1.8, label=f"body, {nm[s]}"); c = np.array([v[s] for v in B["profile"].values()]); a.plot([float(r) for r in B["profile"]], c - c.min() + 1, "s--", color=col[s], ms=3.5, lw=1, alpha=.7, label=f"ball, {nm[s]}")
    a.set_yscale("log"); a.set_ylabel("extra misfit over the best speed, plus 1 (log scale)"); a.set_title("Misfit against assumed speed (time zero free)", loc="left"); a.legend(frameon=False)
    g = R["3_gravity"]["slow_only"]; r = [float(x) for x in g]; b.plot(r, [v["g"] for v in g.values()], "o-", color="#444", ms=4, label="slow shots only"); x = np.linspace(.2, .5, 100); b.plot(x, 9.81 * (THIRD / x) ** 2, ":", color="#999", label="expected if the true speed is 1/3")
    q = R["3_gravity"]["real_time_only"]; b.axhspan(q["g"] - q["drop_a_block_sd"], q["g"] + q["drop_a_block_sd"], color="#2a9d5c", alpha=.18, lw=0); b.axhline(q["g"], color="#2a9d5c", label=f"real-time shots only: {q['g']:.1f} ± {q['drop_a_block_sd']:.1f}"); b.axhline(9.81, color="k", lw=.8, label="gravity, 9.81"); b.set_ylim(0, 30); b.set_ylabel("fall of the centre of mass, m/s²"); b.set_title("Fall while airborne against assumed speed", loc="left"); b.legend(frameon=False)
    for z in (a, b): z.axvline(THIRD, color="#bbb", lw=1, zorder=0); z.set_xlabel("assumed speed of the slow replays (1 = real time); grey line = 1/3")
    f.tight_layout(); f.savefig(HERE / "figure.jpg", dpi=130)


main()
