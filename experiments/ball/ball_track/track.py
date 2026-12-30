"""Ball track for Pulisic's bicycle kick: 2D detection in five views, events from the data, piecewise flight fit.

Usage:  uv run -q python experiments/ball/ball_track/track.py            (all stages; ~30 min)
        uv run -q python experiments/ball/ball_track/track.py --refit    (reuse experiments/ball/ball_track/detections.json)
        uv run -q python experiments/ball/ball_track/track.py --cross    (reuse detections; redo the cross part, LO..-44, guided)
Needs experiments/ball/ball_track/cameras.json (experiments/ball/ball_track/ball_cameras.py) and writes experiments/ball/ball_track/time_maps.json, experiments/ball/ball_track/detections.json, experiments/ball/ball_track/ball.json,
experiments/ball/ball_track/fit_report.json, experiments/ball/ball_track/ball_on_frames.jpg. See experiments/ball/ball_track/README.md.
"""
import json, sys
from scipy.optimize import least_squares
from detect import *
from guided import rough, guided, by_time, robust_point, smooth
from ballfit import Model, make_obs, KD0
from flight import FPS, R
from pitchcam.camera import triangulate

OUT_HI = 95
CROSS_BY_EYE = -114              # crosser's boot meets the ball (side, live, front; +-1 frame), see README
EVENT_STAT_MIN = 10.0            # kink statistic (F-like) needed to call an event
MAN_DROP = {}                    # (view, k) -> reason, for detections removed by hand after looking (none needed so far)


# ---------------------------------------------------------------- 2D detections
def stage1(vid, cams):
    """Trackers seeded near the contact point at offsets -6 and +6, run outwards and inwards."""
    det = {}
    for v in VIEWS:
        c = cams[v]; tr = {}
        for sk, rng in ((-6, [(-1, LO), (1, 0)]), (6, [(1, HI), (-1, 1)])):
            p = c[sk].project(CONTACT_XYZ)[0]; s = ball_px(c[sk], CONTACT_XYZ)
            r = find(vid.view(v, sk), p, s * 10, s)
            if r is None: continue
            for st, stop in rng: tr.update(follow(vid, v, c, sk, r[0], st, stop))
        det[v] = {k: r[0] for k, r in tr.items()}
    return det


def flight_path(model, p, t_hi):
    d = model.unpack(p); f = model.flight(d)
    return {t: f.pos(float(t))[0] for t in range(LO, t_hi + 1)}


def late_path(det, cams, tm, t0):
    """After the ball meets the net: robust triangulation of the views that still see it, smoothed (not ballistic)."""
    pts = {}
    for t, obs in by_time(det, tm).items():
        if t < t0: continue
        o = [(v, p) for v, k, p in obs if v != "goal"]
        r = robust_point(o, {v: cams[v][k] for v, k, p in obs}) if len(o) >= 2 else None
        if r is not None: pts[t] = r[0]
    return pts


def kink_scan(pts, lo=-40, hi=90, W=7):
    """F-like statistic for a break in a gravity parabola at t (two fits vs one, +-W frames). Returns {t: stat}."""
    T = np.array(sorted(pts)); P = np.array([pts[t] for t in T]); out = {}
    def res(ts, ps):
        s = ts / FPS; A = np.column_stack([np.ones_like(s), s]); y = ps.copy(); y[:, 2] += 0.5 * 9.81 * s ** 2
        c = np.linalg.lstsq(A, y, rcond=None)[0]; return ((A @ c - y) ** 2).sum()
    for t in range(lo, hi):
        a = (T >= t - W) & (T < t); b = (T > t) & (T <= t + W); m = (T == t)
        if a.sum() < 4 or b.sum() < 4: continue
        j = res(T[a | b | m], P[a | b | m]); s = res(T[a | m], P[a | m]) + res(T[b | m], P[b | m])
        out[t] = float((j - s) / max(s, 1e-4) * ((a | b | m).sum() - 4) / 4)
    return out


def pick_events(stat):
    ev = []
    for t, s in sorted(stat.items()):
        if s >= EVENT_STAT_MIN and s == max(stat.get(u, 0) for u in range(t - 4, t + 5)): ev.append(t)
    return ev


def triangulated(det, cams, tm):
    pts = {}
    for t, obs in by_time(det, tm).items():
        o = [(v, p) for v, k, p in obs if v != "goal"]
        r = robust_point(o, {v: cams[v][k] for v, k, p in obs}) if len(o) >= 2 else None
        if r is not None: pts[t] = r[0]
    return pts


# ---------------------------------------------------------------- fit
def sizes_for(det, cams, tm, path):
    out = {}
    for v in det:
        for k in det[v]:
            if k in tm[v] and k in cams[v]:
                t = min(max(tm[v][k], min(path)), max(path)); out[(v, k)] = ball_px(cams[v][k], path[t])
    return out


def start_vector(path, events):
    x0 = np.concatenate([path[0], (path[0] - path[-3]) / 3 * FPS, (path[3] - path[0]) / 3 * FPS, [KD0], [0, 0, 0, 0], [1.0, 1.0]])
    hi = max(path)
    for typ, t in events:
        a, b = min(int(t) + 1, hi - 3), min(int(t) + 4, hi)
        x0 = np.concatenate([x0, [t], (path[b] - path[a]) / (b - a) * FPS])
    return np.concatenate([x0, np.zeros(6 + 3 * len(events))])


def run_fit(obs, cams, events, path, t_end, x0=None, drop_sigma=4.0, t_start=-50.0):
    m = Model(obs, cams, events, t_end=t_end, t_start=t_start)
    x0 = start_vector(path, events) if x0 is None else x0
    fit = least_squares(m.residuals, x0, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=300)
    r = m.residuals(fit.x, False).reshape(-1, 2); n = np.linalg.norm(r, axis=1)
    keep = [o for o, e in zip(obs, n) if e < drop_sigma]
    dropped = [dict(view=o["view"], k=o["k"], t=o["t"], err_sigma=float(e), err_px=float(e * o["sigma"])) for o, e in zip(obs, n) if e >= drop_sigma]
    m = Model(keep, cams, events, t_end=t_end, t_start=t_start)
    fit = least_squares(m.residuals, fit.x, loss="linear", x_scale="jac", max_nfev=300)
    return m, fit, dropped


def covariance(m, fit):
    J = fit.jac; dof = max(1, len(fit.fun) - len(fit.x))
    chi2 = float((fit.fun ** 2).sum() / dof)
    cov = np.linalg.pinv(J.T @ J) * max(1.0, chi2)
    return cov, chi2


def propagate(m, p, cov, fn, eps_scale=1e-4):
    """sd of fn(params) (vector) by linear propagation with a numerical Jacobian."""
    y0 = np.asarray(fn(p), float); J = np.zeros((len(y0), len(p)))
    sd_p = np.sqrt(np.clip(np.diag(cov), 0, None))
    for i in range(len(p)):
        h = max(eps_scale, sd_p[i] * 0.1)
        q = p.copy(); q[i] += h; J[:, i] = (np.asarray(fn(q), float) - y0) / h
    return y0, J @ cov @ J.T


def stage_cross(det, cams, vid, tm, t_lo=LO, t_hi=-44):
    """Detections from the cross back to its launch: guided by the backward extrapolation of the current fit,
    then by the smoothed triangulation of what is found, twice."""
    R0 = json.load(open(BALL / "fit_report.json"))
    m0 = Model([], cams, [(t, 0.0) for t in R0["event_types"]], t_start=t_lo - 2)
    f0 = m0.flight(m0.unpack(np.array(R0["params"])))
    path = {t: f0.pos(float(t))[0] for t in range(t_lo, 0)}
    for it, g in enumerate((0.8, 0.5, 0.4)):
        new = guided({t: x for t, x in path.items() if t <= t_hi + 2}, cams, vid, tm, gate_m=g)
        for v in det:
            for k in [k for k in det[v] if tm[v].get(k, 99) <= t_hi]: det[v].pop(k)
            for k, p in new[v].items():
                if tm[v].get(k, 99) <= t_hi: det[v][k] = p
        pts = {t: x for t, x in triangulated(det, cams, tm).items() if t <= -40}
        sm = smooth(pts, half=3)
        path.update({t: x for t, x in sm.items() if t <= -40})
        print("cross stage", it, {v: sum(1 for k in det[v] if tm[v].get(k, 99) <= t_hi) for v in det}, flush=True)
    return det


# ---------------------------------------------------------------- main
def main(refit=False, cross=False):
    cams = load_cams(); tm = time_maps(); vid = Video()
    dfile = BALL / "detections.json"
    if refit and dfile.exists():
        D = json.load(open(dfile)); det = {v: {int(k): np.array(p) for k, p in d.items() if int(k) in cams[v]} for v, d in D["det"].items()}
    else:
        det = stage1(vid, cams); print("stage 1", {v: len(d) for v, d in det.items()}, flush=True)
        for it, g in enumerate((0.6, 0.4)):
            path = rough(det, cams, vid, tm, until=66); det = guided(path, cams, vid, tm, gate_m=g)
            print("guided", it, {v: len(d) for v, d in det.items()}, flush=True)
        # provisional fit to t = 66 with the events the kink scan finds there, then guide again with it
        ev = pick_events(kink_scan(triangulated(det, cams, tm), hi=60))
        print("provisional events", ev, flush=True)
        events = [("bounce" if 5 < t < 30 else "deflection", float(t)) for t in ev if t != 0]
        path = rough(det, cams, vid, tm, until=66)
        obs = [o for o in make_obs(det, cams, tm, sizes_for(det, cams, tm, path)) if o["t"] <= 64]
        m, fit, _ = run_fit(obs, cams, events, path, 70)
        fpath = flight_path(m, fit.x, 66)
        det2 = guided(fpath, cams, vid, tm, gate_m=0.35)
        # late: front and live keep seeing the ball in the net; follow it from t = 62 and guide the others with it
        for v in ("front", "live", "side"):
            ks = [k for k in sorted(cams[v]) if k in tm[v] and tm[v][k] >= 62]
            if not ks: continue
            q = cams[v][ks[0]].project(fpath[62])[0]
            for k, r in follow(vid, v, cams[v], ks[0], q, 1, max(ks), max_miss=4).items():
                if tm[v].get(k, -99) > 64: det2[v][k] = r[0]
        lp = late_path(det2, cams, tm, 65)
        full = dict(fpath); full.update({t: x for t, x in smooth(lp, half=2).items() if t > 66})
        det3 = guided(full, cams, vid, tm, gate_m=0.35)
        for v in det3:
            for k, p in det2[v].items():
                if tm[v].get(k, -99) > 64 and k not in det3[v]: det3[v][k] = p
        det = det3
        dfile.write_text(json.dumps(dict(note="ball centre (px) per view and view offset k; see track.py",
                                         det={v: {str(k): [float(p[0]), float(p[1])] for k, p in sorted(d.items())} for v, d in det.items()})))
    if cross:
        det = stage_cross(det, cams, vid, tm)
        dfile.write_text(json.dumps(dict(note="ball centre (px) per view and view offset k; see track.py",
                                         det={v: {str(k): [float(p[0]), float(p[1])] for k, p in sorted(d.items())} for v, d in det.items()})))
    for (v, k) in MAN_DROP: det[v].pop(k, None)

    # events from the data
    pts = triangulated(det, cams, tm)
    stat = kink_scan(pts, lo=min(pts) + 4, hi=max(pts) - 7)
    ev = pick_events(stat)
    # the cross: the earliest break before the strike (ball on the crosser's boot -> flight); by eye if none
    early = [t for t in ev if t < -60]
    t_cross = float(early[-1]) if early else float(CROSS_BY_EYE)
    ev = [t for t in ev if t >= -60]
    print("cross launch", t_cross, "(by eye", CROSS_BY_EYE, ")", flush=True)
    print("kink statistic peaks", {t: round(stat[t], 1) for t in ev}, flush=True)
    path = smooth({t: x for t, x in pts.items() if t <= 66})
    OUT_LO = int(np.ceil(t_cross))
    t_net = None; events = []
    for t in ev:
        if t == 0: continue
        if 5 < t < 30: events.append(("bounce", float(t)))
        elif t < 62: events.append(("deflection", float(t)))
        else: t_net = float(t); break
    if t_net is None: t_net = 70.0
    print("events", events, "net", t_net, flush=True)

    obs = [o for o in make_obs(det, cams, tm, sizes_for(det, cams, tm, path)) if t_cross + 0.5 <= o["t"] <= t_net]
    m, fit, dropped = run_fit(obs, cams, events, path, t_net + 1, t_start=t_cross)
    # net contact time: the flight after the last event meets the net where the late (in-net) track starts to depart
    cov, chi2 = covariance(m, fit); p = fit.x; d = m.unpack(p); f = m.flight(d)
    print("fit chi2/dof", round(chi2, 2), "dropped", len(dropped), "kd", round(d["kd"], 4), "offsets", {k: round(x, 2) for k, x in d["off"].items()},
          "goal scale", round(d["gscale"], 3), round(d["gscale_pre"], 3), flush=True)

    # in the net: smoothed triangulation of the views that still see it
    lp = late_path(det, cams, tm, int(t_net))
    T = np.array(sorted(lp)); P = np.array([lp[t] for t in T])

    def in_net(t):
        w = np.exp(-0.5 * ((T - t) / 2.0) ** 2); A = np.column_stack([np.ones(len(T)), T - t, (T - t) ** 2]) * np.sqrt(w)[:, None]
        c, *_ = np.linalg.lstsq(A, P * np.sqrt(w)[:, None], rcond=None)
        return c[0], c[1] * FPS
    late_res = np.array([np.linalg.norm(in_net(t)[0] - lp[t]) for t in T]) if len(T) else np.array([])
    late_sd = float(np.sqrt(np.mean(late_res ** 2)) * 1.5) if len(T) else 0.2

    # outputs per frame
    frames = []
    ts = np.arange(OUT_LO, OUT_HI + 1)
    tf = [t for t in ts if t <= t_net]
    def posvec(q):
        ff = m.flight(m.unpack(q)); return np.concatenate([ff.pos(float(t))[0] for t in tf])
    def speedvec(q):
        ff = m.flight(m.unpack(q)); return np.array([np.linalg.norm(ff.vel(float(t))[0]) for t in tf])
    pos, pcov = propagate(m, p, cov, posvec); spd, scov = propagate(m, p, cov, speedvec)
    psd = np.sqrt(np.clip(np.diag(pcov), 0, None)).reshape(-1, 3); ssd = np.sqrt(np.clip(np.diag(scov), 0, None))
    pos = pos.reshape(-1, 3)
    seen = {}
    for v in det:
        for k in det[v]:
            if k in tm[v]: seen.setdefault(tm[v][k], set()).add(v)
    for i, t in enumerate(tf):
        nv = len(seen.get(int(t), ())); k = 1.0 if nv >= 2 else 2.0
        frames.append(dict(offset=int(t), t=round(t / FPS, 4), xyz=[round(float(x), 3) for x in pos[i]], sd=[round(float(x) * k, 3) for x in psd[i]],
                           speed=round(float(spd[i]), 2), speed_sd=round(float(ssd[i]) * k, 2), seen_views=nv,
                           model="flight" if nv >= 2 else f"flight, pinned by fitted frames both sides; seen in {nv} view(s) here, sd doubled"))
    for t in ts:
        if t <= t_net or len(T) == 0 or t > T.max(): continue
        x, vel = in_net(t)
        frames.append(dict(offset=int(t), t=round(t / FPS, 4), xyz=[round(float(a), 3) for a in x], sd=[round(late_sd, 3)] * 3,
                           speed=round(float(np.linalg.norm(vel)), 2), speed_sd=round(float(max(0.3, late_sd * FPS / 3)), 2),
                           seen_views=len(seen.get(int(t), ())), model="in net (smoothed triangulation, not ballistic)"))

    # events
    def ev_xyz(t): return [round(float(x), 3) for x in f.pos(t)[0]]
    cross_note = (f"crosser's boot meets the ball: kink in the track at {t_cross:+.0f}; by eye {CROSS_BY_EYE} (side: ball on the grass at -115, rising at -113; "
                  "live: last on the grass at -114; front: hidden behind Haiti #8 at -114). Views reaching it: live, side, front; low has the crosser out of "
                  "frame; the in-goal shot starts later. xyz = start of the fitted flight")
    events_out = [dict(type="cross", offset=round(t_cross, 2), xyz=ev_xyz(t_cross), note=cross_note),
                  dict(type="strike", offset=0.0, xyz=ev_xyz(0.0), note=f"kicking-boot contact; speed {np.linalg.norm(d['vpre']):.1f} m/s in, {np.linalg.norm(d['vpost']):.1f} m/s out")]
    for typ, (t, va, w) in sorted(zip(m.ev_types, d["events"]), key=lambda e: e[1][0]):
        x = f.pos(t)[0]; vin = f.vel(t - 0.05)[0]
        note = f"speed {np.linalg.norm(vin):.1f} -> {np.linalg.norm(va):.1f} m/s"
        if typ == "deflection" and abs(x[0]) < 0.4 and abs(abs(x[1]) - 3.66) < 0.4:
            typ2 = "deflection"; note = "inside of the far (+y) post, just behind the line; " + note
        else: typ2 = typ
        if typ == "bounce": note = "on the grass in the six-yard box; " + note
        events_out.append(dict(type=typ2, offset=round(float(t), 2), xyz=[round(float(a), 3) for a in x], note=note))
    # goal line: first time the whole ball is past the line (centre x <= -0.11) and when the centre crosses x = 0
    tt = np.arange(30, t_net, 0.01); X = f.pos(tt)
    i0 = int(np.argmax(X[:, 0] <= 0.0)); i1 = int(np.argmax(X[:, 0] <= -R))
    events_out.append(dict(type="goal_line", offset=round(float(tt[i1]), 2), xyz=[round(float(a), 3) for a in X[i1]],
                           note=f"whole ball over the line (centre x = -0.11); centre on the line at offset {tt[i0]:.2f}, y = {X[i0,1]:.2f}, z = {X[i0,2]:.2f}"))
    events_out.append(dict(type="net", offset=round(t_net, 2), xyz=ev_xyz(t_net), note="ball meets the netting behind the far post (break in the track, kink scan); the net patch above the far post starts moving in the front view at offset 70-71 (experiments/ball/ball_track/checks.json net_motion_front); afterwards it moves with the net"))

    # reprojection errors per view (all kept detections, fitted model up to the net)
    rep = {}
    rr = m.residuals(p, False).reshape(-1, 2)
    for v in VIEWS:
        idx = [i for i, o in enumerate(m.obs) if o["view"] == v]
        e = np.array([np.linalg.norm(rr[i]) * m.obs[i]["sigma"] for i in idx])
        if len(e): rep[v] = dict(n=len(e), median_px=round(float(np.median(e)), 2), rms_px=round(float(np.sqrt(np.mean(e ** 2))), 2), p90_px=round(float(np.percentile(e, 90)), 2))
    out = dict(fps=60, units="metres, seconds; origin mid goal line, x into the pitch, y along the goal line (+y = far post from Pulisic), z up",
               note="xyz = ball centre. offset = frames from the strike at 60 fps on the live view's clock. Flight model up to the net; after it, smoothed triangulation. See experiments/ball/ball_track/README.md",
               frames=frames, events=events_out)
    (BALL / "ball.json").write_text(json.dumps(out, indent=1))
    report = dict(chi2_dof=chi2, kd=d["kd"], time_offsets_frames={k: float(x) for k, x in d["off"].items()}, goal_clock_scale=[d["gscale"], d["gscale_pre"]],
                  magnus=dict(pre=d["wpre"].tolist(), post=d["wpost"].tolist(), events=[e[2].tolist() for e in d["events"]]),
                  v_pre=d["vpre"].tolist(), v_post=d["vpost"].tolist(), kink_statistic={str(k): v for k, v in stat.items()},
                  reprojection=rep, dropped=dropped, late_sd=late_sd, params=p.tolist(), param_sd=np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(),
                  event_types=m.ev_types, t_net=t_net)
    (BALL / "fit_report.json").write_text(json.dumps(report, indent=1))
    print("reprojection", rep)
    for e in events_out: print(e)
    return m, p


if __name__ == "__main__":
    main(refit="--refit" in sys.argv or "--cross" in sys.argv, cross="--cross" in sys.argv)
