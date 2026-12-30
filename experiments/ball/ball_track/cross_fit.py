"""The cross, from the crosser's boot (-114) to -45, added to ball.json without changing the rest.

Why separately: one flight from -114 to the strike (track.py --cross, kept as experiments/ball/ball_track/fit_report_joint.json) fits the
cross itself well but pulls the established -45..0 part: the strike moves 6 cm up, and live and low errors there grow
from 2.1 to 2.9 px and from 12.7 to 16.9 px. The ball slows from 19 to 11 m/s along the cross, through the range
where a football's drag changes a lot, so one constant drag and spin over 2 s is too stiff. So the cross gets its
own gravity + drag + Magnus flight, joined to the existing track at -45: its position and velocity there are held
to the existing values within their sd.

Usage: uv run -q python experiments/ball/ball_track/cross_fit.py BASE.json   (BASE = ball.json of the -45..+95 fit; writes experiments/ball/ball_track/ball.json,
experiments/ball/ball_track/cross_fit_report.json)"""
import json, sys
from scipy.optimize import least_squares
from common import *
from flight import Flight, FPS, R
from ballfit import sigma, KD0, KD_SD

T_EYE = -117                     # first frame with the ball off the crosser's boot, by eye (README); contact between -118 and -117
T_JOIN = -45
OFF = {"live": 0.0, "side": -0.13, "front": -0.02, "low": 0.91}     # sub-frame offsets of the -45..+95 fit (fit_report)
W_SD = 0.3


ALL = ("live", "side", "front", "low")
SD_FLOOR = 0.02      # m: camera and model error the statistical sd leaves out


def main(base_file, views=ALL, sys_sd=None):
    base = json.load(open(base_file)); FR = {f["offset"]: f for f in base["frames"]}
    cams = load_cams(); tm = time_maps()
    det = {v: {int(k): np.array(p) for k, p in d.items()} for v, d in json.load(open(BALL / "detections.json"))["det"].items()}
    x45 = np.array(FR[T_JOIN]["xyz"]); sd45 = np.maximum(np.array(FR[T_JOIN]["sd"]), 0.005)
    v45 = (-3 * np.array(FR[T_JOIN]["xyz"]) + 4 * np.array(FR[T_JOIN + 1]["xyz"]) - np.array(FR[T_JOIN + 2]["xyz"])) / 2 * FPS   # one-sided, 2nd order
    obs = []
    for v in views:         # in-goal shot does not reach before about -100 real; its weak camera adds nothing here
        for k, p in det[v].items():
            if k not in tm[v] or k not in cams[v]: continue
            t = tm[v][k] + OFF[v]
            if T_EYE - 0.5 <= t <= T_JOIN + 0.5:
                d = cams[v][k].depth(np.atleast_2d(x45))[0]
                obs.append(dict(view=v, k=k, t=t, px=p, sigma=sigma(v, t, 0.22 * cams[v][k].focal / max(d, 1.0))))

    def flight(q):
        # integrate backwards from the join: Flight's pre-strike branch does exactly that, with the "strike" at the join
        return Flight(q[0:3], q[3:6], q[3:6], [], q[6], w_pre=q[7:10], t_start=T_EYE - 3 - T_JOIN, t_end=1.0)

    def pos(f, t): return f.pos(t - T_JOIN)[0]

    def res(q, priors=True):
        f = flight(q); r = []
        for o in obs:
            e = (cams[o["view"]][o["k"]].project(pos(f, o["t"]))[0] - o["px"]) / o["sigma"]
            r.append(np.nan_to_num(e, nan=50.0))
        r = np.concatenate(r)
        if priors:
            r = np.concatenate([r, (q[0:3] - x45) / sd45, (q[3:6] - v45) / 0.1, [(q[6] - KD0) / KD_SD], q[7:10] / W_SD])
        return r

    q0 = np.concatenate([x45, v45, [KD0], np.zeros(3)])
    fit = least_squares(res, q0, loss="soft_l1", f_scale=3.0, x_scale="jac")
    e = np.linalg.norm(res(fit.x, False).reshape(-1, 2), axis=1)
    dropped = [dict(view=o["view"], k=o["k"], t=o["t"], err_sigma=float(x)) for o, x in zip(obs, e) if x >= 4]
    obs[:] = [o for o, x in zip(obs, e) if x < 4]
    fit = least_squares(res, fit.x, x_scale="jac")
    J = fit.jac; dof = max(1, len(fit.fun) - len(fit.x)); chi2 = float((fit.fun ** 2).sum() / dof)
    cov = np.linalg.pinv(J.T @ J) * max(1.0, chi2)
    q = fit.x; f = flight(q)

    ts = list(range(T_EYE, T_JOIN))         # from -117, where the flight leaves grass level
    def vec(qq):
        ff = flight(qq)
        return np.concatenate([np.concatenate([pos(ff, t) for t in ts]), [np.linalg.norm(ff.vel(t - T_JOIN)[0]) for t in ts]])
    y0 = vec(q); Jy = np.zeros((len(y0), len(q))); sdq = np.sqrt(np.clip(np.diag(cov), 0, None))
    for i in range(len(q)):
        h = max(1e-4, sdq[i] * 0.1); qq = q.copy(); qq[i] += h; Jy[:, i] = (vec(qq) - y0) / h
    sdy = np.sqrt(np.clip(np.diag(Jy @ cov @ Jy.T), 0, None))
    P = y0[:3 * len(ts)].reshape(-1, 3); PS = sdy[:3 * len(ts)].reshape(-1, 3); S = y0[3 * len(ts):]; SS = sdy[3 * len(ts):]
    if sys_sd is None: return dict(ts=ts, P=P, S=S, q=q)
    PS = np.sqrt(PS ** 2 + sys_sd["pos"] ** 2 + SD_FLOOR ** 2); SS = np.sqrt(SS ** 2 + sys_sd["speed"] ** 2 + 0.2 ** 2)

    seen = {}
    for v in ("live", "side", "front", "low"):
        for k in det[v]:
            if k in tm[v] and k in cams[v]: seen.setdefault(tm[v][k], set()).add(v)
    new = []
    for i, t in enumerate(ts):
        nv = len(seen.get(t, ())); k = 1.0 if nv >= 2 else 2.0
        new.append(dict(offset=t, t=round(t / FPS, 4), xyz=[round(float(x), 3) for x in P[i]], sd=[round(float(x) * k, 3) for x in PS[i]],
                        speed=round(float(S[i]), 2), speed_sd=round(float(SS[i]) * k, 2), seen_views=nv,
                        model="flight (cross)" if nv >= 2 else f"flight (cross), pinned by fitted frames both sides; seen in {nv} view(s) here, sd doubled"))
    # when the backward flight reaches grass level (centre 0.11 m): the flight's own launch time
    tt = np.arange(T_EYE - 3, T_EYE + 3, 0.01); Z = np.array([pos(f, t)[2] for t in tt])
    t_ground = float(tt[np.argmax(Z >= R)]) if (Z >= R).any() and Z[0] < R else None

    # reprojection per view
    rr = res(q, False).reshape(-1, 2); rep = {}
    for v in ("live", "side", "front", "low"):
        idx = [i for i, o in enumerate(obs) if o["view"] == v]
        px = np.array([np.linalg.norm(rr[i]) * obs[i]["sigma"] for i in idx])
        if len(px): rep[v] = dict(n=len(px), median_px=round(float(np.median(px)), 2), p90_px=round(float(np.percentile(px, 90)), 2))
    join_gap = dict(pos_m=float(np.linalg.norm(pos(f, T_JOIN) - x45)), vel_ms=float(np.linalg.norm(f.vel(0.0)[0] - v45)))

    out = dict(base)
    out["frames"] = new + [fr for fr in base["frames"] if fr["offset"] >= T_JOIN]
    xc = P[0]
    note = ("the US crosser's (dark shirt, yellow boots) boot meets the ball between frames -118 and -117, by eye: ball at rest at his foot up to -118 "
            "in live and side and up to -118 in front (front's own frame -119, it repeats one frame earlier), blurred and moving at -117 in all three, "
            "then it flies past Haiti #8's leg. "
            f"The fitted flight, run backwards, reaches ball-on-grass height (centre 0.11 m) at {t_ground:+.1f}; offset {T_EYE} is the first tracked frame and xyz the ball there. "
            "Views that reach it: live, side, front (no cuts back to -160). Low has the crosser out of frame (the ball enters it about -105); "
            "the in-goal shot starts later (about -100 real). The yellow blobs on the grass in live at -116..-111 are the crosser's boots, not the ball")
    out["events"] = [dict(type="cross", offset=T_EYE, xyz=[round(float(a), 3) for a in xc], note=note)] + [e for e in base["events"] if e["type"] != "cross"]
    out["time_offsets_frames"] = dict(OFF, goal=0.93); out["goal_clock_scale"] = [1.0, 0.939]
    out["note"] = base["note"].replace("Flight model up to the net", "Cross (-114..-46): own flight joined at -45 (cross_fit.py); flight model -45 to the net")
    (BALL / "ball.json").write_text(json.dumps(out, indent=1))
    rep_out = dict(chi2_dof=chi2, kd=float(q[6]), magnus=q[7:10].tolist(), launch_speed=float(S[0]), launch_speed_sd=float(SS[0]),
                   t_grass_level=t_ground, join_gap=join_gap, reprojection=rep, dropped=dropped, offsets=OFF, n_obs=len(obs))
    (BALL / "cross_fit_report.json").write_text(json.dumps(rep_out, indent=1))
    print(json.dumps(rep_out, indent=1))


def run(base_file):
    """Fit with all four views, and with live+side only, without front, without low. The spread is the systematic sd."""
    fits = {name: main(base_file, views=v) for name, v in (("all", ALL), ("live+side", ("live", "side")), ("no front", ("live", "side", "low")), ("no low", ("live", "side", "front")))}
    P0 = fits["all"]["P"]
    dev = {n: f["P"] - P0 for n, f in fits.items() if n != "all"}
    sysd = np.max(np.abs(np.stack(list(dev.values()))), axis=0)
    sys_speed = np.max(np.abs(np.stack([f["S"] - fits["all"]["S"] for n, f in fits.items() if n != "all"])), axis=0)
    # live and side are about 30 degrees apart: their worst direction is along the bisector of their viewing rays
    cams = load_cams(); i = fits["all"]["ts"].index(-80)
    rays = [P0[i] - cams[v][-80].position for v in ("live", "side")]
    worst = sum(r / np.linalg.norm(r) for r in rays); worst /= np.linalg.norm(worst)
    summary = {n: dict(max_cm=round(float(np.abs(d).max() * 100), 1), median_along_worst_cm=round(float(np.median(np.abs(d @ worst)) * 100), 1),
                       max_along_worst_cm=round(float(np.abs(d @ worst).max() * 100), 1)) for n, d in dev.items()}
    print("variants vs all-view fit", summary, "worst direction", worst.round(2))
    main(base_file, views=ALL, sys_sd=dict(pos=sysd, speed=sys_speed))
    rep = json.load(open(BALL / "cross_fit_report.json")); rep["variants_vs_all_views"] = summary; rep["live_side_worst_direction"] = worst.tolist()
    (BALL / "cross_fit_report.json").write_text(json.dumps(rep, indent=1))
    B = json.load(open(BALL / "ball.json")); annotate_cameras(B["time_offsets_frames"], B["goal_clock_scale"])


if __name__ == "__main__":
    run(sys.argv[1])
