"""Contact frame only (offset 0, Pulisic): solve kicking ankle, kicking toe and ball centre together so the foot no longer passes through the ball.

    pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/toe_in_ball/fix.py   # from the project folder

Reads scene/, experiments/ball/ball_track/, handmarks/marks/, experiments/first_kick/marks/bicycle/foot_dense.json. Writes fix_results.json, before_after_3d.jpg and before_after_live.jpg here, and the
copy scene_contact/ (scene/ with offset 0 changed, then built with its own build.py). Never writes into scene/. Explained in fix.md.

A picture is compared at its own time ("real_offset" in experiments/ball/ball_track/cameras.json), with the page's straight line between frames; neighbours stay fixed.
The low camera's frame 0 shows offset +0.91; its frame -1 shows -0.09, so that one is used.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure as M  # noqa: E402  (loaders, cameras, distances; also fixes thread counts)
import numpy as np  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

sys.path.insert(0, str(M.ROOT / "experiments/first_kick/sequence"))
import fit as SF  # noqa: E402  (the original pipeline: its spline gives "motion")

ROOT, C, rnd, dist = M.ROOT, M.C, M.rnd, M.dist
OUT = ROOT / "scene_contact"
JN = ("kick_ank", "kick_toe")
TUBE = 0.012 * 1.7          # m, smallest half-thickness of the kicking foot in scene/app.js (updateFigure, speed colours)
D_MIN = 0.135               # m: ball 0.11 + drawn foot 0.02 + 0.005. First choice was 0.12
HAND = {"kick_ank": "right_ankle", "kick_toe": "right_toe"}
PICS = (("live", 0), ("side", 0), ("front", 0), ("low", -1))   # view, frame: the pictures that show offset 0 within 0.13 frame
PX_RMS = {v: q["rms_px"] for v, q in M.load("experiments/ball/ball_track/fit_report_joint.json")["reprojection"].items()}
SD = dict(hand_px=dict(kick_ank=3.0, kick_toe=7.5), ai_mark_factor=2.0, foot_prior_m={n: M.FR[0]["joints"][n]["sd"] for n in JN}, foot_length_m=0.002,
          ball_px={v: PX_RMS[v] for v, _ in PICS}, ball_prior_m=0.08, touch_pull_m=0.03)
SD_WHY = dict(hand_px="ankle 3: handmarks/score/summary.md, an ankle error of 2-3 px may be mostly marking noise. toe 7.5: 2.5 times the ankle, the toe/ankle error ratio in experiments/body/bodyfit/floor/summary.md",
              ai_mark_factor="each AI by-eye mark (foot_dense.json, the scene fit's input) keeps its own sigma times 2, a choice, so it counts less than a hand mark",
              foot_prior_m="the joint's stored sd in scene/kick.json, applied to each axis", foot_length_m="a choice: tight",
              ball_px="rms miss of the flight fit in that view over the whole clip, experiments/ball/ball_track/fit_report_joint.json",
              ball_prior_m="independent checks of the ball at contact disagree by 5 to 15 cm (summary.md), applied to each axis", touch_pull_m="a choice: weak")
X0 = np.concatenate([M.jt(0, "kick_ank"), M.jt(0, "kick_toe"), M.ball(0)])
LEN = dist(X0[:3], X0[3:6])


def at(kind, x, t):
    """Position of an item at time t near 0 when its offset-0 position is x."""
    if t == 0:
        return x
    k = -1 if t < 0 else 1
    n = M.ball(k) if kind == "ball" else M.jt(k, kind)
    return x * (1 - abs(t)) + n * abs(t)


def evidence():
    """[kind of item, source, view, frame, pixel, whitening matrix]"""
    det = M.load("experiments/ball/ball_track/detections.json")["det"]
    ai = M.load("experiments/first_kick/marks/bicycle/foot_dense.json")["marks"]
    out = []
    for v, k in PICS:
        f = ROOT / f"handmarks/marks/{v}_{k:+04d}.json"
        for j in JN:
            if f.exists():
                q = json.loads(f.read_text())["blind"]["marks"][HAND[j]]
                if q["status"] == "placed":
                    out.append((j, "hand", v, k, np.array([q["x"], q["y"]]), np.eye(2) / SD["hand_px"][j]))
            for m in ai:
                if (m["view"], m["offset"], m["joint"]) == (v, k, j):
                    if "sigma" in m:
                        W = np.eye(2) / m["sigma"]
                    else:
                        a = np.radians(m["angle_deg"])
                        W = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) / np.array([[m["sigma_along"]], [m["sigma_across"]]])
                    out.append((j, "ai", v, k, np.array(m["xy"]), W / SD["ai_mark_factor"]))
        if det[v].get(str(k)):
            out.append(("ball", "detection", v, k, np.array(det[v][str(k)]), np.eye(2) / SD["ball_px"][v]))
    return out


EV = evidence()
PART = {"kick_ank": slice(0, 3), "kick_toe": slice(3, 6), "ball": slice(6, 9)}


def seg(x):
    return M.seg_point(x[:3], x[3:6], x[6:9])   # closest point, share from the ankle, distance


def miss(x, e):
    kind, _, v, k, u, _ = e
    return C.project(M.cam(v, k), at(kind, x[PART[kind]], M.real(v, k))) - u


def cost(x, dmin, sd_ball, ev, touch=True, foot=1.0):
    r = [e[5] @ miss(x, e) for e in ev]
    r += [(x[PART[j]] - X0[PART[j]]) / (foot * SD["foot_prior_m"][j]) for j in JN]
    r += [(x[6:9] - X0[6:9]) / sd_ball, [(dist(x[:3], x[3:6]) - LEN) / SD["foot_length_m"], (seg(x)[2] - dmin) / SD["touch_pull_m"] * touch]]
    return float(np.sum(np.concatenate(r) ** 2))


def solve(dmin=D_MIN, sd_ball=None, start=None, ev=EV, touch=True, foot=1.0):
    """foot: factor on the foot's stay-put sds. touch=False: neither the constraint nor the pull to d_min, to see what the pictures and priors say alone."""
    sd_ball = sd_ball or SD["ball_prior_m"]
    f = lambda q: cost(X0 + q / 100, dmin, sd_ball, ev, touch, foot)    # unknowns in cm from today's positions
    con = dict(type="ineq", fun=lambda q: 100 * (seg(X0 + q / 100)[2] - dmin))
    q = np.zeros(9) if start is None else 100 * (start - X0)
    for _ in range(4):                                            # restarts clear the solver's memory; the last ones barely move
        s = minimize(f, q, method="SLSQP", constraints=[con] if touch else [], options=dict(maxiter=500, ftol=1e-12))
        q = s.x
    return X0 + q / 100, float(s.fun), bool(s.success)


def headline(x):
    a, t, b = x[:3], x[3:6], x[6:9]
    _, u, d = seg(x)
    return dict(toe_to_centre_cm=rnd(100 * dist(t, b)), ankle_to_centre_cm=rnd(100 * dist(a, b)), foot_line_to_centre_cm=rnd(100 * d, 2),
                drawn_foot_clear_of_ball_cm=rnd(100 * (d - TUBE - M.R_REG), 2), closest_point_pct_from_ankle=rnd(100 * u, 0), foot_length_cm=rnd(100 * dist(a, t), 2), shin_length_cm=rnd(100 * dist(a, M.jt(0, "kick_knee"))))


def moved(x):
    out = {}
    for n, s in PART.items():
        m = x[s] - X0[s]
        c = np.array(M.cam("live", 0)["position"]) - X0[s]
        out[n] = dict(cm=rnd(100 * np.linalg.norm(m)), toward_live_camera_cm=rnd(100 * m @ c / np.linalg.norm(c)), up_cm=rnd(100 * m[2]),
                      into_pitch_x_cm=rnd(100 * m[0]), along_goal_line_y_cm=rnd(100 * m[1]))
    return out


def pictures(x):
    rows = []
    for e in EV:
        kind, src, v, k, u, _ = e
        px = np.linalg.norm(miss(x, e))
        c = M.cam(v, k)
        cm = 100 * px * C.cam_z(c, at(kind, x[PART[kind]], M.real(v, k))) / c["focal"]
        rows.append(dict(item=kind, source=src, view=v, frame=k, shows_offset=M.real(v, k), miss_px=rnd(px), miss_cm=rnd(cm),
                         miss_px_without_time_shift=rnd(dist(C.project(c, x[PART[kind]]), u))))
    return rows


def path(x, n, t):
    """Playback, straight lines between whole frames."""
    return at(n, x[PART[n]], t)


def playback(x):
    ts = np.linspace(-1, 1, 4001)
    d = [M.seg_point(path(x, "kick_ank", t), path(x, "kick_toe", t), path(x, "ball", t))[2] for t in ts]
    i = int(np.argmin(d))
    under = ts[np.array(d) < M.R_REG - 1e-6]
    return dict(min_foot_line_cm=rnd(100 * d[i], 2), at_offset=rnd(ts[i], 2), under_11_cm_from_to=[rnd(under[0], 2), rnd(under[-1], 2)] if len(under) else None)


def ball_step(x):
    b, p, n = x[6:9], M.ball(-1), M.ball(1)
    sp = lambda a, c: 60 * dist(a, c)
    v0, v1 = b - p, n - b
    hit = (M.ball(1) - M.ball(0)) - (M.ball(0) - M.ball(-1))      # change of the ball's velocity in the flight fit = direction of the push
    q = b - seg(x)[0]
    return dict(speed_in_m_s=rnd(sp(p, b)), speed_out_m_s=rnd(sp(b, n)), turn_deg=rnd(np.degrees(np.arccos(v0 @ v1 / np.linalg.norm(v0) / np.linalg.norm(v1))), 0),
                angle_foot_to_ball_vs_push_deg=rnd(np.degrees(np.arccos(q @ hit / np.linalg.norm(q) / np.linalg.norm(hit))), 0))


def variant(sol):
    x, _, ok = sol
    h, m = headline(x), moved(x)
    return dict(toe=h["toe_to_centre_cm"], ankle=h["ankle_to_centre_cm"], foot_line=h["foot_line_to_centre_cm"], ankle_moved=m["kick_ank"]["cm"], toe_moved=m["kick_toe"]["cm"],
                ball_moved=m["ball"]["cm"], playback_min=playback(x)["min_foot_line_cm"], converged=ok)


# ---------------------------------------------------------------- foot speeds, by the original rule
def knots():
    """experiments/first_kick/sequence/fit.py (main): every frame with a mark is a knot = the key frames and the frames of the dense mark files."""
    k = {int(f["offset"]) for f in M.KICK["frames"] if f["key"]}
    for f in SF.DENSE_FILES:
        k |= {int(m["offset"]) for m in json.loads(Path(f).read_text())["marks"]}
    return sorted(k)


KN = knots()


def foot_speed(n, offs, x=None):
    """evaluate() + motion_entry() of experiments/first_kick/sequence/fit.py: length of the derivative of the not-a-knot cubic spline through the knots, m/s."""
    X = np.array([x[PART[n]] if x is not None and k == 0 else M.jt(k, n) for k in KN])
    W = SF.track_weights(list(offs), KN, None, 1) * SF.FPS
    return np.linalg.norm(W @ X, axis=1), W, X


def reproduction():
    """Untouched scene: does the rule give the stored speeds? Positions are stored to 0.1 mm, so also ask whether positions that round to the stored ones
    give every stored speed exactly (a linear program; the result is then checked with the full formula)."""
    offs, out = [-5, -4, -3, -2, 2, 3, 4, 5], {}
    for n in JN:
        old = np.array([M.FR[o]["motion"][n]["speed"] for o in offs])
        s, W, X = foot_speed(n, offs)
        V = W @ X
        A = np.concatenate([W * (V[:, [c]] / s[:, None]) for c in range(3)], axis=1)      # change of speed per change of each coordinate
        lp = linprog(np.zeros(A.shape[1]), A_ub=np.vstack([A, -A]), b_ub=np.concatenate([old + 0.004 - s, s - old + 0.004]), bounds=[(-4.9e-5, 4.9e-5)] * A.shape[1], method="highs")
        exact = bool(lp.success and (np.round(np.linalg.norm(W @ (X + lp.x.reshape(3, -1).T), axis=1), 2) == old).all())
        out[n] = dict(offsets=offs, stored=old.tolist(), recomputed=rnd(s, 2), largest_difference_m_s=rnd(np.abs(s - old).max(), 4), same_two_decimals=int((np.round(s, 2) == old).sum()),
                      exact_within_rounding_of_stored_positions=exact)
    fd = {o: rnd(30 * dist(M.ball(o + 1), M.ball(o - 1)), 2) for o in offs}
    out["ball"] = dict(rule="derivative of the fitted flight (experiments/ball/ball_track/track.py); needs the whole flight refitted", stored={o: M.BF[o]["speed"] for o in offs}, central_difference=fd,
                       same_two_decimals=sum(fd[o] == M.BF[o]["speed"] for o in offs))
    return out


REPRO = reproduction()
FOOT_OK = all(REPRO[n]["exact_within_rounding_of_stored_positions"] and REPRO[n]["largest_difference_m_s"] <= 0.015 for n in JN)


def speeds(x):
    """offset: [stored, by the rule after the fix]; only -1, 0, +1 are written to the copy"""
    offs = list(range(-5, 6))
    return {n: {o: [M.FR[o]["motion"][n]["speed"], rnd(v, 2)] for o, v in zip(offs, foot_speed(n, offs, x)[0])} for n in JN}


# ---------------------------------------------------------------- the copy of the scene
def require(ok, why):
    if not ok:
        raise RuntimeError(f"contact fix stopped: {why}")


def check_solution(x, ok):
    """Before anything is written: converged, finite, constraint met to 1 mm, also after rounding to the 0.1 mm that is stored."""
    require(ok, "the solver did not report success; nothing written")
    require(np.isfinite(x).all(), "the solution has values that are not finite; nothing written")
    for y, what in ((x, "solution"), (np.round(x, 4), "rounded solution")):
        require(seg(y)[2] >= D_MIN - 0.001, f"{what}: foot line {100 * seg(y)[2]:.2f} cm from the ball's centre, limit {100 * D_MIN:g} cm; nothing written")


def check_stored():
    """After writing: the same test on the numbers read back from the copy. Returns the stored distance in cm."""
    f = next(q for q in json.loads((OUT / "kick.json").read_text())["frames"] if q["offset"] == 0)
    y = np.array(f["joints"]["kick_ank"]["xyz"] + f["joints"]["kick_toe"]["xyz"] + f["ball"], float)
    require(np.isfinite(y).all() and seg(y)[2] >= D_MIN - 0.001, "scene_contact/kick.json as stored breaks the limit; results not written, do not use the copy")
    return rnd(100 * seg(y)[2], 2)


def write_copy(x):
    skip = shutil.ignore_patterns("kick.backup-*.json", "kick.before-*.json", "__pycache__", ".DS_Store")
    shutil.copytree(ROOT / "scene", OUT, ignore=skip, dirs_exist_ok=True)
    d = json.loads((ROOT / "scene/kick.json").read_text())
    f = next(q for q in d["frames"] if q["offset"] == 0)
    r4 = lambda v: [round(float(a), 4) for a in v]
    f["joints"]["kick_ank"]["xyz"], f["joints"]["kick_toe"]["xyz"], f["ball"] = r4(x[:3]), r4(x[3:6]), r4(x[6:9])
    if FOOT_OK:
        for n in JN:
            for o, v in zip((-1, 0, 1), foot_speed(n, (-1, 0, 1), x)[0]):
                next(g for g in d["frames"] if g["offset"] == o)["motion"][n]["speed"] = round(float(v), 2)
    e = next(q for q in d["ball_events"] if q["type"] == "strike")
    assert e["xyz"] == M.FR[0]["ball"]                                # the strike is the offset-0 ball, so it moves with it
    e["xyz"] = f["ball"]
    d["note"] += "\nOffset 0: kicking ankle, kicking toe and ball were re-solved with a non-penetration constraint, see experiments/contact/contact_frame/toe_in_ball/fix.md"
    (OUT / "kick.json").write_text(json.dumps(d, indent=INDENT, separators=SEP))
    # build.py takes every ball position from experiments/ball/ball_track/ball.json; the copy must keep the re-solved one at offset 0
    s = (OUT / "build.py").read_text()
    old = '        use_ball_track(data, HERE.parent / "ball" / "ball.json")\n'
    assert s.count(old) == 1
    new = ('        solved = next(fr["ball"] for fr in data["frames"] if fr["offset"] == 0)   # re-solved contact ball, experiments/contact/contact_frame/toe_in_ball/fix.md\n' + old
           + '        next(fr for fr in data["frames"] if fr["offset"] == 0)["ball"] = solved\n'
           + '        next(e for e in data["ball_events"] if e["type"] == "strike")["xyz"] = solved\n')
    (OUT / "build.py").write_text(s.replace(old, new))
    subprocess.run([sys.executable, "-B", str(OUT / "build.py")], check=True, cwd=ROOT)


RAW = (ROOT / "scene/kick.json").read_text()
INDENT, SEP = next((i, s) for i in (None, 1, 2) for s in (None, (",", ":")) if json.dumps(json.loads(RAW), indent=i, separators=s) == RAW.rstrip("\n"))


def leaves(o, p=""):
    if isinstance(o, dict):
        return {k: v for n, q in o.items() for k, v in leaves(q, f"{p}.{n}" if p else n).items()}
    if isinstance(o, list) and o and isinstance(o[0], dict):
        return {k: v for i, q in enumerate(o) for k, v in leaves(q, f"{p}[offset {q['offset']}]" if p == "frames" else f"{p}[{i}]").items()}
    return {p: o}


def page_data(p):
    s = p.read_text()
    i = s.index("window.KICK_DATA = ") + 19
    return json.JSONDecoder().raw_decode(s, i)[0]


def changed(a, b):
    a, b = leaves(a), leaves(b)
    return sorted(k for k in a.keys() | b.keys() if a.get(k, "missing") != b.get(k, "missing"))


# ---------------------------------------------------------------- pictures
BEFORE, AFTER = "#d1495b", "#00798c"


def pic_3d(x):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4), sharex=True, sharey=True)
    for ax, y, name, col in ((axs[0], X0, "Before", BEFORE), (axs[1], x, "After", AFTER)):
        a, t, b = y[:3], y[3:6], y[6:9]
        e = (t - a) / np.linalg.norm(t - a)
        n = (a - b) - ((a - b) @ e) * e
        n = -n / np.linalg.norm(n)                                # foot line runs left to right, ball drawn above it
        P = lambda q: (100 * (q - b) @ e, 100 * (q - b) @ n)
        q, _, d = seg(y)
        ax.add_patch(plt.Circle((0, 0), 100 * M.R_REG, fc="#eeeeee", ec="#555555", lw=1.5))
        ax.plot(*zip(P(a), P(t)), color=col, lw=5, solid_capstyle="round")
        for w, l in ((a, "ankle"), (t, "toe")):
            ax.plot(*P(w), "o", ms=12, color=col)
            ax.annotate(l, P(w), (0, -20), textcoords="offset points", ha="center", fontsize=11)
        ax.plot(*zip((0, 0), P(q)), "k--", lw=1.2)
        ax.plot(0, 0, "k+", ms=10)
        ax.annotate(f"{100 * d:.1f} cm", (P(q)[0] / 2, P(q)[1] / 2), (8, 0), textcoords="offset points", fontsize=13, fontweight="bold", va="center")
        ax.set_title(f"{name}: foot line {100 * d:.1f} cm from the ball's centre", fontsize=12)
        ax.set_aspect("equal")
        ax.axis("off")
    axs[0].set_xlim(-19, 19)
    axs[0].set_ylim(-19, 13)
    fig.text(0.5, 0.03, "Pulisic, contact frame. Ball drawn at its true radius, 11 cm. Seen square-on to the foot line and the ball's centre.", ha="center", fontsize=10)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.93, 0.02)
    fig.savefig(HERE / "before_after_3d.jpg", dpi=130)
    plt.close(fig)


def pic_live(x):
    import cv2
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 273)
    ok, im = cap.read()
    assert ok and im.shape[:2] == (1080, 1920), "live frame not read"
    c, S, W, H = M.cam("live", 0), 12, 90, 64
    x0, y0 = 522 - W // 2, 499 - H // 2
    im = cv2.resize(im[y0:y0 + H, x0:x0 + W], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    P = lambda u: tuple(int(round(v)) for v in ((u[0] - x0 + 0.5) * S, (u[1] - y0 + 0.5) * S))
    bgr = lambda h: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))
    RED, BLUE, YEL = bgr("#ff4d5e"), bgr("#19d3f3"), bgr("#ffe14d")
    for y, col in ((X0, RED), (x, BLUE)):
        a, t = C.project(c, y[:3]), C.project(c, y[3:6])
        u, r = M.ball_px(c, y[6:9])
        cv2.circle(im, P(u), int(round(r * S)), col, 2, cv2.LINE_AA)
        cv2.line(im, P(a), P(t), col, 3, cv2.LINE_AA)
        cv2.circle(im, P(a), 7, col, -1, cv2.LINE_AA)
        cv2.circle(im, P(t), 11, col, 3, cv2.LINE_AA)
    for e in EV:
        if e[1] == "hand" and e[2] == "live":
            cv2.drawMarker(im, P(e[4]), YEL, cv2.MARKER_CROSS, 26, 3, cv2.LINE_AA)
    bar = np.full((64, im.shape[1], 3), 25, np.uint8)
    for i, (l, col) in enumerate((("before", RED), ("after", BLUE), ("hand marks", YEL))):
        cv2.putText(bar, l, (20 + 170 * i, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    cv2.putText(bar, "Pulisic, live frame 273. Circle = ball, line = foot, filled dot = ankle, ring = toe", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(HERE / "before_after_live.jpg"), np.vstack([im, bar]), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    x, c0, ok = solve()
    check_solution(x, ok)
    rng = np.random.default_rng(1)
    starts = []
    for _ in range(12):
        y, c1, ok1 = solve(start=X0 + rng.normal(0, 0.03, 9))
        starts.append(dict(converged=ok1, cost=rnd(c1, 4), largest_difference_mm=rnd(1000 * max(dist(y[s], x[s]) for s in PART.values()), 3)))
    d = {f"d_min {100 * q:g} cm": variant(solve(dmin=q)) for q in (0.11, 0.12, D_MIN, 0.14)}
    d.update({f"ball prior sd {100 * q:.0f} cm": variant(solve(sd_ball=q)) for q in (0.04, 0.15)})
    d["without the low camera"] = variant(solve(ev=[e for e in EV if e[2] != "low"]))
    d["without the front ball detection"] = variant(solve(ev=[e for e in EV if e[0] != "ball" or e[2] != "front"]))
    d["no constraint, no pull to contact"] = variant(solve(touch=False))
    d["stay-put sds divided by sqrt 3"] = variant(solve(sd_ball=SD["ball_prior_m"] / 3 ** 0.5, foot=3 ** -0.5))   # as if the sds were 3D radii, not per axis
    y = X0.copy()
    y[6:9] = 2 * seg(X0)[0] - X0[6:9] - 0.08 * (X0[6:9] - seg(X0)[0]) / seg(X0)[2]      # ball started on the other side of the foot
    y, c2, ok2 = solve(start=y)
    other = dict(converged=ok2, cost=rnd(c2, 3), ball_step=ball_step(y), result=variant((y, c2, ok2)))
    write_copy(x)
    stored = check_stored()
    old, new = json.loads(RAW), json.loads((OUT / "kick.json").read_text())
    pg = page_data(OUT / "data.js")
    p0 = next(f for f in pg["frames"] if f["offset"] == 0)
    n0 = next(f for f in new["frames"] if f["offset"] == 0)
    res = dict(clip="Pulisic bicycle kick, offset 0 only", d_min_cm=100 * D_MIN, sds=SD, sds_from=SD_WHY,
               solver=dict(method="SLSQP", converged=ok, cost_before=rnd(cost(X0, D_MIN, SD["ball_prior_m"], EV), 3), cost_after=rnd(c0, 3), constraint_slack_mm=rnd(1000 * (seg(x)[2] - D_MIN), 4), perturbed_starts_3cm_sd=starts, start_with_ball_on_other_side=other),
               xyz_m=dict(before={n: rnd(X0[s], 4) for n, s in PART.items()}, after={n: rnd(x[s], 4) for n, s in PART.items()}),
               before=headline(X0), after=headline(x), moved=moved(x), pictures_before=pictures(X0), pictures_after=pictures(x),
               playback_before=playback(X0), playback_after=playback(x), motion_reproduction=REPRO, foot_speed_recomputed=FOOT_OK, foot_speed_m_s_stored_and_new=speeds(x), ball_step_before=ball_step(X0), ball_step_after=ball_step(x), sensitivity=d,
               copy=dict(foot_line_cm_as_stored=stored, kick_json_changed=changed(old, new), data_js_changed=changed(page_data(ROOT / "scene/data.js"), pg),
                         kick3d_html_data_equals_data_js=page_data(OUT / "kick3d.html") == pg,
                         page_offset_0_equals_kick_json=p0["ball"] == n0["ball"] and all(p0["joints"][n]["xyz"] == n0["joints"][n]["xyz"] for n in JN)))
    pic_3d(x)
    pic_live(x)
    (HERE / "fix_results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, separators=(",", ":")))
