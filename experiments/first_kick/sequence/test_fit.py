"""Synthetic tests of experiments/first_kick/sequence/fit.py. Truth: a smooth bicycle-kick-like motion built from a skeleton with fixed bone lengths, placed at the real contact pelvis
and projected through the real per-frame cameras (experiments/first_kick/sequence/cameras.json). Marks: 3 models x 2 variants with realistic noise (per-point noise, per-model bias,
a bias shared by all models, 3% gross outliers), one view missing entirely at one frame, hidden joints, and (test C) one whole view on the wrong player.
  uv run -q python experiments/first_kick/sequence/test_fit.py            # A: accuracy with a missing view  B: wrong-player rejection  C: speed/accel coverage -> motion_calibration.json
Prints results; writes experiments/first_kick/sequence/test_fit_results.json."""
import json, sys, time
import numpy as np
import fit
from fit import *

CAMS, _ = load_cameras(); BOXES = load_players()
SK = json.load(open(ROOT / "experiments/first_kick/results/bicycle/skeleton_consensus.json"))["joints_all"]
ANCHOR = (np.array(SK["kick_hip"]["xyz"]) + np.array(SK["trail_hip"]["xyz"])) / 2
LB = {"head_neck": .2, "neck_sho": .19, "upper_arm": .32, "forearm": .26, "torso": .52, "hip_w": .17, "thigh": .43, "shin": .42, "foot": .2}


def d(a):  # direction in the x-z plane, a = 0 pointing down
    return np.array([np.sin(a), 0.0, -np.cos(a)])


T_OFF, VZ0, VX = -25.0, 3.9, 0.8      # last foot leaves the ground at -25 frames; hip-midpoint upward speed 3.9 m/s there (a gentle forward drift)
_G = np.arange(-44, 13.001, 0.05)


def _smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def _zprof():
    """Hip-midpoint height: standing 0.84 m, loading dip to 0.61 m, push (velocity ramps to VZ0 over 9 frames), then ballistic flight."""
    vz = np.zeros(len(_G)); t0, t1 = T_OFF - 26, T_OFF - 9; A = 0.23 * np.pi * 60 / (2 * 17)
    for i, t in enumerate(_G):
        if t0 <= t < t1: vz[i] = -A * np.sin(np.pi * (t - t0) / 17)
        elif t1 <= t <= T_OFF: vz[i] = VZ0 * _smooth((t - t1) / 9)
        elif t > T_OFF: vz[i] = VZ0 - 9.81 * (t - T_OFF) / 60
    z = 0.84 + np.cumsum(vz) * (0.05 / 60); return z, vz


_Z, _VZ = _zprof()


def ik(hip, ank, pole, l1=LB["thigh"], l2=LB["shin"]):
    v = ank - hip; d = np.clip(np.linalg.norm(v), abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3); u = v / (np.linalg.norm(v) + 1e-9); a = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d); h = np.sqrt(max(l1 ** 2 - a ** 2, 0))
    p = pole - (pole @ u) * u; p = p / (np.linalg.norm(p) + 1e-9); return hip + u * a + p * h


def truth(t):
    """16 joints at time t (frames from contact): standing and loading on planted feet, push-off at T_OFF, ballistic flight of the hip midpoint, kick at 0."""
    s = t / 12.0; pz = float(np.interp(t, _G, _Z))
    pel = np.array([ANCHOR[0] + VX * t / 60.0, ANCHOR[1] + 0.02 * t / 60.0, pz])
    phi = np.deg2rad(55 + 45 * s) if t >= -12 else np.deg2rad(5 + 5 * _smooth((t + 36) / 24.0))
    up = np.array([-np.sin(phi), 0, np.cos(phi)]); side = np.array([0, 1.0, 0]); sw = 0.5 * (np.tanh(t / 2.5) + 1)
    a, k = 2.1 + 1.5 * sw, -(1.1 - 0.7 * sw); J = {}
    J["kick_hip"], J["trail_hip"] = pel + side * LB["hip_w"] / 2, pel - side * LB["hip_w"] / 2
    J["neck"] = pel + up * LB["torso"]; J["head"] = J["neck"] + up * LB["head_neck"]
    J["reach_sho"], J["other_sho"] = J["neck"] + side * LB["neck_sho"], J["neck"] - side * LB["neck_sho"]
    foot0 = np.array([ANCHOR[0] + VX * (-36) / 60.0 + 0.1, ANCHOR[1] + 0.02 * (-36) / 60.0, 0.0])
    for leg, aa, kk, t_free, blend, sgn in (("kick", a, k, T_OFF - 4, 8.0, +1), ("trail", 0.9 + 0.7 * s, -1.2, T_OFF, 6.0, -1)):
        hip = J[f"{leg}_hip"]; kfk = hip + LB["thigh"] * d(aa); afk = kfk + LB["shin"] * d(aa + kk)
        pin = foot0 + np.array([0.0, sgn * 0.10, 0.08]); w = float(_smooth((t - t_free) / blend))
        ank = (1 - w) * pin + w * afk; vv = ank - hip
        if np.linalg.norm(vv) > 0.848: ank = hip + vv / np.linalg.norm(vv) * 0.848   # the foot cannot stay planted once the hip is out of reach
        pole = (1 - w) * np.array([1.0, 0, 0]) + w * (kfk - hip)
        J[f"{leg}_ank"] = ank; J[f"{leg}_knee"] = ik(hip, ank, pole)
        ft = (1 - w) * np.array([1.0, 0, 0]) + w * d(aa + kk + np.pi / 2); ft = ft / np.linalg.norm(ft)
        J[f"{leg}_toe"] = ank + LB["foot"] * ft; J[f"{leg}_toe"][2] = max(J[f"{leg}_toe"][2], 0.02) if w < 1 else J[f"{leg}_toe"][2]
        if w < 1: J[f"{leg}_toe"] = np.array([J[f"{leg}_toe"][0], J[f"{leg}_toe"][1], 0.02 * (1 - w) + w * J[f"{leg}_toe"][2]])
    J["reach_elb"] = J["reach_sho"] + LB["upper_arm"] * d(0.4 - 0.5 * s); J["reach_wri"] = J["reach_elb"] + LB["forearm"] * d(0.7 - 0.5 * s)
    J["other_elb"] = J["other_sho"] + LB["upper_arm"] * d(2.0 + 0.6 * s); J["other_wri"] = J["other_elb"] + LB["forearm"] * d(2.4 + 0.6 * s)
    return J, pel


def ball(t):
    J0, _ = truth(0.0); a, b = J0["kick_ank"], J0["kick_toe"]; f = (b - a) / np.linalg.norm(b - a)
    n = np.array([-f[2], 0, f[0]]); n = n if n[2] > 0 else -n
    b0 = (a + b) / 2 + BALL_R * n
    return b0 + (np.array([-3.0, 0, 2.0]) * t / FPS if t < 0 else np.array([14.0, 3.0, 4.0]) * t / FPS)


def full(t):
    J, _ = truth(t); return np.array([J[n] for n in JOINTS] + [ball(t)])


def true_takeoff():
    """The same planted-foot rule as fit.derived, applied to the TRUE motion; also the true hip-midpoint velocity there."""
    g = np.arange(-36, 0.001, GRID); P = np.array([full(t) for t in g]); V = np.array([(full(t + 0.02) - full(t - 0.02)) / 0.04 * FPS for t in g])
    pl = planted_mask(P)
    i = last_planted(pl); hv = hip_mid(V)
    return dict(offset=float(g[i]), up_speed=float(hv[i, 2]), speed=float(np.linalg.norm(hv[i])), physical_t_off=T_OFF, physical_vz0=VZ0)


def true_motion(t, e=0.02):
    P, Pm, Pp = full(t), full(t - e), full(t + e)
    if t == 0: Pm = full(-e); Pp = full(e)
    v = (Pp - Pm) / (2 * e) * FPS; a = (Pp - 2 * P + Pm) / e ** 2 * FPS ** 2
    return P, v, a


def make_raw(rng, cams, ks, missing_view=None, hidden=True, wrong=None, noise=1.0):
    # Noise. Measured in experiments/first_kick/consensus/raw (argon, sol, astra at contact, px): upright-vs-rotated gap median live 2.1 / side 1.5 / front 3.1 / low 7.2 (p90 10.7 / 3.8 / 7.7 / 39.6),
    # spread between models median 1.1 / 0.8 / 1.6 / 5.8 (p90 4.1 / 1.8 / 4.1 / 12.4). The noise below is NOT smaller: per-variant sd 2.5 / 2.5 / 2.5 / 5 px,
    # a per-model bias of 1.2 x that, a bias shared by all models (3 / 3 / 3 / 8 px), 8% heavy-tailed variants (x4) and 3% gross outliers (40 px).
    sd = {"live": 2.5, "side": 2.5, "front": 2.5, "low": 5.0}; SHARED = {"live": 3.0, "side": 3.0, "front": 3.0, "low": 8.0}; raw = {}
    models = ["argon", "sol", "astra"]
    bias = {(m, v, j): rng.normal(0, 1.2 * sd[v] * noise, 2) for m in models for v in VIEWS for j in ALL}
    shared = {(v, j): rng.normal(0, SHARED[v] * noise, 2) for v in VIEWS for j in ALL}
    for k in ks:
        P = full(k)
        for v in VIEWS:
            if (v, k) not in cams or (v, k) == missing_view: continue
            pix = cams[(v, k)].project(P)
            for ji, j in enumerate(ALL):
                if np.isnan(pix[ji]).any(): continue
                seen_by = models
                if hidden and v == "side" and j in ("kick_hip", "kick_knee") and k in (-8, 0): seen_by = [models[0]]
                if hidden and v == "low" and j.startswith(("reach", "other")): continue
                if wrong is not None and (v, k) == wrong:
                    cen = pix.mean(0); pt = pix[ji] + np.array([70.0, 25.0]) + rng.normal(0, 8, 2)  # another body nearby
                    raw[(v, k, j)] = {m: {0: pt + rng.normal(0, sd[v], 2), 90: pt + rng.normal(0, sd[v], 2)} for m in seen_by}; continue
                for m in seen_by:
                    vr = {}
                    for rot in (0, 90):
                        e = rng.normal(0, sd[v] * noise, 2)
                        if rng.random() < 0.08: e = e + rng.normal(0, 3 * sd[v], 2)
                        if rng.random() < 0.03: e = e + rng.normal(0, 40, 2)
                        vr[rot] = pix[ji] + shared[(v, j)] + bias[(m, v, j)] + e
                    raw[(v, k, j)] = {**raw.get((v, k, j), {}), m: vr}
    return raw


def run_fit(raw, ks, draws=0, seed=0, time_offsets=True):
    obs, dropped = observations(raw, BOXES)
    res = build(obs, CAMS, ks, draws, time_offsets, rejected_votes=dropped, seed=seed, verbose=False); return res


def errors(res, frames=np.arange(-36, 13)):
    P = res["P"]; st = res["status"]; ks = res["prob"].ks; out = {"key": [], "mid": []}
    for fi, f in enumerate(frames):
        for ji, j in enumerate(ALL):
            if f in ks:
                if st[(int(f), j)] is None: continue
                kind = "key"
            else:
                lo = max([k for k in ks if k < f], default=None); hi = min([k for k in ks if k > f], default=None)
                if lo is None or hi is None or not (st[(lo, j)] and st[(hi, j)]): continue
                kind = "mid"
            out[kind].append((j, int(f), float(np.linalg.norm(P[fi, ji] - full(float(f))[ji]))))
    return out


def sparsity():
    """D: is a 4-frame spacing enough? Spline through the TRUE positions (no cameras): bias of speed/accel, then with 3 cm noise on every sample."""
    tt = np.arange(-12, 13, dtype=float); D = {}
    for h in (4, 3, 2, 1):
        kn = np.arange(-12, 13, h, dtype=float)
        for who in ("kick_toe", "neck"):
            ji = JI[who]; Wv = track_weights(tt, kn, None, 1) * FPS; Wa = track_weights(tt, kn, None, 2) * FPS ** 2
            Y = np.array([full(k)[ji] for k in kn]); Tv = np.array([true_motion(t)[1][ji] for t in tt]); Ta = np.array([true_motion(t)[2][ji] for t in tt])
            bv = np.linalg.norm(Wv @ Y - Tv, axis=1); ba = np.linalg.norm(Wa @ Y - Ta, axis=1); rg = np.random.default_rng(0); nv, na = [], []
            for _ in range(200):
                Yn = Y + rg.normal(0, 0.03, Y.shape); nv.append(np.linalg.norm(Wv @ Yn - Tv, axis=1)); na.append(np.linalg.norm(Wa @ Yn - Ta, axis=1))
            D[f"spacing{h}_{who}"] = dict(peak_true_speed=round(float(np.linalg.norm(Tv, axis=1).max()), 1), peak_true_accel=round(float(np.linalg.norm(Ta, axis=1).max()), 0),
                                         speed_err_noise_free_max=round(float(bv.max()), 2), accel_err_noise_free_max=round(float(ba.max()), 0),
                                         speed_err_rms_3cm_noise=round(float(np.sqrt(np.mean(np.square(nv)))), 2), accel_err_rms_3cm_noise=round(float(np.sqrt(np.mean(np.square(na)))), 0))
    return D


def takeoff_test(nseeds=5, draws=0):
    """E: motion with a known plant, push-off and flight (T_OFF = -25 frames, hip-midpoint up speed 3.9 m/s there), marks as in the other tests, low view not in shot
    before -12. How well are the take-off time and the upward speed recovered, and are the sds right?"""
    ks = [k for k in OFFSETS]; tr = true_takeoff(); rows = []
    for sd_ in range(nseeds):
        res = run_fit(make_raw(np.random.default_rng(30 + sd_), CAMS, ks), ks, draws=draws, seed=sd_)
        tk, sd = res["takeoff"], res["takeoff_sd"]
        rows.append(dict(found=tk is not None, offset=None if tk is None else tk["offset"], up_speed=None if tk is None else tk["up_speed"], speed=None if tk is None else tk["speed"],
                         offset_sd=None if sd is None else sd["offset"], up_speed_sd=None if sd is None else sd["up_speed"], gravity=res["gravity"]))
    f = [r for r in rows if r["found"]]
    out = dict(truth=tr, runs=rows, found=len(f), n=len(rows))
    if f:
        eo = [r["offset"] - tr["offset"] for r in f]; ev = [r["up_speed"] - tr["up_speed"] for r in f]
        out.update(offset_err_frames=[round(x, 2) for x in eo], up_speed_err=[round(x, 2) for x in ev], offset_rms_frames=round(float(np.sqrt(np.mean(np.square(eo)))), 2), up_speed_rms=round(float(np.sqrt(np.mean(np.square(ev)))), 2),
                   mean_sd_offset=round(float(np.mean([r["offset_sd"] or np.nan for r in f])), 2), mean_sd_up_speed=round(float(np.mean([r["up_speed_sd"] or np.nan for r in f])), 2))
    return out


def commit_test(nseeds=6):
    """F: the first-visible-sign rule on synthetic motion with known events (hip dip/push-off from -34, trailing foot leaves at -25, torso lean grows from -36): the rule applied to the
    TRUE motion against the rule applied to fitted motion, and how much it moves with the thresholds."""
    g = np.arange(-36, 0.001, GRID); Pt = np.array([full(t) for t in g]); tsig = commit_signals(Pt); to, tsigns = commit_from(tsig, g)
    ks = list(OFFSETS); rows = []
    for sd_ in range(nseeds):
        res = run_fit(make_raw(np.random.default_rng(50 + sd_), CAMS, ks), ks, draws=60, seed=sd_); cm = res["commit"]
        rows.append(None if cm is None else dict(offset=cm["offset"], sd=cm["offset_sd"], signs={s["key"]: s["offset"] for s in cm["signs"]}, sensitivity_range=cm["sensitivity"]["range_frames"]))
    f = [r for r in rows if r]; err = [r["offset"] - to for r in f if to is not None]
    return dict(truth_commit=to, truth_signs=tsigns, runs=rows, found=len(f), n=nseeds, err_frames=[round(e, 2) for e in err], err_rms=(round(float(np.sqrt(np.mean(np.square(err)))), 2) if err else None),
                mean_sd=(round(float(np.mean([r["sd"] for r in f if r["sd"] is not None])), 2) if any(r["sd"] is not None for r in f) else None),
                mean_sensitivity_range=(round(float(np.mean([r["sensitivity_range"] for r in f if r["sensitivity_range"] is not None])), 2) if f else None))


def main():
    if "--only-f" in sys.argv:
        F = commit_test(); r = json.load(open(SEQ / "test_fit_results.json")); r["F"] = F; (SEQ / "test_fit_results.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(F, default=float)); return
    if "--only-e" in sys.argv:
        E = takeoff_test(); r = json.load(open(SEQ / "test_fit_results.json")); r["E"] = E; (SEQ / "test_fit_results.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(E, default=float)); return
    if "--only-d" in sys.argv:
        D = sparsity(); r = json.load(open(SEQ / "test_fit_results.json")); r["D"] = D; (SEQ / "test_fit_results.json").write_text(json.dumps(r, indent=1))
        for k, v in D.items(): print(k, v)
        return
    ks = list(OFFSETS); results = {}
    t00 = time.time()
    # --- sanity: truth above ground, in frame in every camera
    for k in range(-36, 13):
        assert (full(k)[:, 2] >= 0.0).all(), (k, full(k)[:, 2].min())
        J, _ = truth(float(k)); assert abs(np.linalg.norm(J["kick_knee"] - J["kick_hip"]) - LB["thigh"]) < 1e-6 and abs(np.linalg.norm(J["trail_ank"] - J["trail_knee"]) - LB["shin"]) < 1e-6, k
    # A: accuracy, one view missing at one frame
    rng = np.random.default_rng(1); raw = make_raw(rng, CAMS, ks, missing_view=("front", 8))
    t0 = time.time(); res = run_fit(raw, ks); print(f"A fit {time.time() - t0:.0f}s")
    er = errors(res); key = np.array([e[2] for e in er["key"]]) * 100; mid = np.array([e[2] for e in er["mid"]]) * 100
    L = dict(zip(CLASSES, res["L"]))
    results["A"] = dict(key_median_cm=float(np.median(key)), key_p90_cm=float(np.percentile(key, 90)), mid_median_cm=float(np.median(mid)), mid_p90_cm=float(np.percentile(mid, 90)),
                        n_key=len(key), rejected=len(res["rejected"]), time_offsets=res["dt"],
                        bone_err_cm={c: round(float((L[c] - LB[c]) * 100), 1) for c in CLASSES},
                        front_plus8_joint_err_cm=round(float(np.mean([e[2] for e in er["key"] if e[1] == 8]) * 100), 1),
                        null_joints_at_key_frames=int(sum(1 for (k, j), s in res["status"].items() if s is None)))
    print("A", json.dumps(results["A"]))
    # B: one whole view on the wrong player at one frame
    wrong = ("live", -4); rng = np.random.default_rng(2); rawB = make_raw(rng, CAMS, ks, wrong=wrong)
    resB = run_fit(rawB, ks); rej = [r for r in resB["rejected"] if (r["view"], r["offset"]) == wrong]
    other = [r for r in resB["rejected"] if (r["view"], r["offset"]) != wrong]
    erB = np.array([e[2] for e in errors(resB)["key"]]) * 100
    resB0 = run_fit(make_raw(np.random.default_rng(2), CAMS, ks), ks); erB0 = np.array([e[2] for e in errors(resB0)["key"]]) * 100
    results["B"] = dict(wrong_view_marks=len([1 for j in ALL if (wrong[0], wrong[1], j) in rawB]), rejected_from_wrong_view=len(rej), rejected_elsewhere=len(other),
                        key_median_cm_with_wrong_view=float(np.median(erB)), key_median_cm_same_marks_without_it=float(np.median(erB0)),
                        key_p90_cm_with=float(np.percentile(erB, 90)), key_p90_cm_without=float(np.percentile(erB0, 90)))
    print("B", json.dumps(results["B"]))
    # C: speed / acceleration coverage
    frames = np.arange(-36, 13); rows = {"fast": {"speed": [], "accel": []}, "slow": {"speed": [], "accel": []}}; nseeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 2
    for sd_ in range(nseeds):
        raw = make_raw(np.random.default_rng(10 + sd_), CAMS, ks); res = run_fit(raw, ks, draws=12, seed=sd_)
        for fi, f in enumerate(frames):
            P, V, Ac = true_motion(float(f)); st = res["status"]; ksl = res["prob"].ks
            for ji, j in enumerate(ALL):
                if f in ksl and st[(int(f), j)] is None: continue
                if f not in ksl:
                    lo = max([k for k in ksl if k < f], default=None); hi = min([k for k in ksl if k > f], default=None)
                    if lo is None or hi is None or not (st[(lo, j)] and st[(hi, j)]): continue
                cls = "fast" if j in FAST else "slow"
                if j == "ball" and f == 0: continue
                rows[cls]["speed"].append((abs(np.linalg.norm(res["V"][fi, ji]) - np.linalg.norm(V[ji])), res["sdS"][fi, ji], j, int(f), float(np.linalg.norm(V[ji]))))
                rows[cls]["accel"].append((abs(np.linalg.norm(res["A"][fi, ji]) - np.linalg.norm(Ac[ji])), res["sdA"][fi, ji], j, int(f), float(np.linalg.norm(Ac[ji]))))
    foot = [(x[0], x[4], x[1]) for x in rows["fast"]["speed"] if x[2] in ("kick_ank", "kick_toe") and x[3] in (-2, 0, 2)]
    fa = np.array([f[0] for f in foot])
    foot_cal = dict(n=len(foot), true_speed_median=round(float(np.median([f[1] for f in foot])), 1), abs_err_median=round(float(np.median(fa)), 2), abs_err_p90=round(float(np.percentile(fa, 90)), 2),
                    note="kicking ankle/toe speed at offsets -2, 0, +2, fitted minus true, synthetic motion with peak foot speed about 20 m/s")
    cal = {"inflate": {}, "no_accel": [], "calibrated": True, "foot_speed_near_contact": foot_cal, "note": "from experiments/first_kick/sequence/test_fit.py: factor on the refit sd so that |estimate - truth| < 2 sd in >= 90% of cases; accel omitted where even x6 does not reach that (accel) ; speed capped at x12",
           "coverage": {}}
    for cls, d_ in rows.items():
        cal["inflate"][cls] = {}
        for q, arr in d_.items():
            a = np.array([(x[0], x[1]) for x in arr]); chosen = None
            for f_ in ((1, 1.5, 2, 3, 4, 6, 8, 12) if q == "speed" else (1, 1.5, 2, 3, 4, 6)):
                cov = float(np.mean(a[:, 0] < 2 * f_ * np.maximum(a[:, 1], 1e-6)))
                if cov >= 0.9: chosen = f_; break
            cov1 = float(np.mean(a[:, 0] < 2 * a[:, 1])); cal["coverage"][f"{cls}_{q}_at_x1"] = round(cov1, 2)
            cal["inflate"][cls][q] = chosen if chosen else (12 if q == "speed" else 6)
            cal["coverage"][f"{cls}_{q}_median_abs_err"] = round(float(np.median(a[:, 0])), 2)
            cal["coverage"][f"{cls}_{q}_median_true"] = round(float(np.median([x[4] for x in arr])), 2)
            if q == "accel" and chosen is None: cal["no_accel"] += sorted(FAST) if cls == "fast" else sorted(set(ALL) - FAST)
    # per-joint check of accel: omit joints where it is still poor
    for j in ALL:
        arr = [x for x in rows["fast" if j in FAST else "slow"]["accel"] if x[2] == j]
        if arr:
            f_ = cal["inflate"]["fast" if j in FAST else "slow"]["accel"]; cov = np.mean([x[0] < 2 * f_ * max(x[1], 1e-6) for x in arr])
            cal["coverage"][f"accel_{j}_after_inflate"] = round(float(cov), 2)
            if cov < 0.8 and j not in cal["no_accel"]: cal["no_accel"].append(j)
    cal["no_accel"] = sorted(set(cal["no_accel"]))
    results["C"] = cal; (SEQ / "motion_calibration.json").write_text(json.dumps(cal, indent=1)); print("C", json.dumps(cal))
    results["D"] = sparsity(); results["E"] = takeoff_test(); print("E", json.dumps(results["E"], default=float))
    (SEQ / "test_fit_results.json").write_text(json.dumps(results, indent=1, default=float)); print(f"total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
