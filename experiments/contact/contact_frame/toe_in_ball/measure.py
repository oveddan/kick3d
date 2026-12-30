"""Measure why the kicking toe is drawn inside the ball at contact (Pulisic clip; Ronaldo only as a comparison). Measures, changes nothing.

    pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/toe_in_ball/measure.py   # from the project folder; writes results.json beside it
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "experiments/body/bodyfit/harness"))
import harness as HN  # noqa: E402  (fixes thread counts and adds experiments/body/baseline/sam3d to the path)
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
import common as C  # noqa: E402

V3 = ["live", "side", "front"]
R_REG = 0.11


def load(rel):
    return json.loads((ROOT / rel).read_text())


def rnd(x, n=1):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, n) for v in x]
    return round(float(x), n)


def dist(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def seg_point(a, b, p):
    a, b, p = map(np.asarray, (a, b, p))
    L2 = float((b - a) @ (b - a))
    u = float(np.clip((p - a) @ (b - a) / L2, 0, 1)) if L2 > 0 else 0.0   # both ends at one point: the distance to that point
    q = a + u * (b - a)
    return q, u, dist(q, p)


KICK = load("scene/kick.json")
FR = {int(f["offset"]): f for f in KICK["frames"]}
CAMS = C.load_views()
BALLJ = load("experiments/ball/ball_track/ball.json")
BF = {int(f["offset"]): f for f in BALLJ["frames"]}


def jt(o, n):
    return np.array(FR[o]["joints"][n]["xyz"], float)


def ball(o):
    return np.array(FR[o]["ball"], float)


def along(get, t):
    """Linear interpolation between whole frames, as scene/app.js draws."""
    i = int(np.floor(t))
    a = t - i
    return get(i) if a == 0 else get(i) * (1 - a) + get(i + 1) * a


def cam(view, k):
    return CAMS[view][str(k)]["camera"]


def real(view, k):
    return float(CAMS[view][str(k)]["real_offset"])


def ball_px(c, X, r=R_REG):
    """Projected centre and radius (px) of a ball of radius r at X."""
    u = C.project(c, X)
    R = np.array(c["rotation"])
    return u, float(np.mean([dist(C.project(c, X + s * r * R[i]), u) for i in (0, 1) for s in (-1, 1)]))


def toe_ankle(toe, ank, b, r=R_REG):
    q, u, d = seg_point(ank, toe, b)
    out = dict(toe_to_centre_cm=rnd(100 * dist(toe, b)), toe_minus_radius_cm=rnd(100 * (dist(toe, b) - r)),
               ankle_to_centre_cm=rnd(100 * dist(ank, b)), ankle_minus_radius_cm=rnd(100 * (dist(ank, b) - r)),
               segment_closest_cm=rnd(100 * d), segment_minus_radius_cm=rnd(100 * (d - r)), segment_fraction_from_ankle=rnd(u, 2))
    return out


# ---------------------------------------------------------------- 1
def item1():
    out = {}
    for f in ("scene/app.js", "v1/scene/app.js", "v2/viewer.js"):
        s = (ROOT / f).read_text()
        m = re.search(r"const BALL_R = ([0-9.]+)", s)
        out[f] = dict(BALL_R_m=float(m.group(1)), mesh_uses_it="SphereGeometry(BALL_R" in s,
                      ball_mesh_scaled=bool(re.search(r"\bball\.scale", s)))
    s = (ROOT / "scene/app.js").read_text()
    out["highlight_halo_radius_m"] = R_REG * 1.5 if "BALL_R * 1.5" in s else None
    out["drawn_joint_dot_min_radius_m"] = 0.035
    out["regulation_radius_m"] = R_REG
    return out


# ---------------------------------------------------------------- 2
def item2():
    d = (ROOT / "scene/data.js").read_text()
    data = json.loads(d[d.index("=") + 1:].strip().rstrip(";"))
    D = {int(f["offset"]): f for f in data["frames"]}
    same = all(D[o]["ball"] == FR[o]["ball"] and D[o]["joints"] == FR[o]["joints"] for o in range(-6, 7))
    rows = {o: toe_ankle(jt(o, "kick_toe"), jt(o, "kick_ank"), ball(o)) for o in range(-6, 7)}
    ts = np.round(np.arange(-1.5, 1.5001, 0.01), 2)
    d_toe = [dist(along(lambda i: jt(i, "kick_toe"), t), along(ball, t)) for t in ts]
    i = int(np.argmin(d_toe))
    return dict(fps=KICK["fps"], contact_offset=0, heel_present=any("heel" in n for n in FR[0]["joints"]),
                frame_step=sorted({int(b - a) for a, b in zip(sorted(FR), sorted(FR)[1:])}), data_js_equals_kick_json_near_contact=same,
                video_frame_at_contact={v: CAMS[v]["0"]["frame"] for v in V3}, real_offset_at_contact={v: real(v, 0) for v in V3},
                joint_status_at_contact={n: FR[0]["joints"][n]["status"] for n in ("kick_toe", "kick_ank")},
                joint_sd_cm_at_contact={n: rnd(100 * FR[0]["joints"][n]["sd"]) for n in ("kick_toe", "kick_ank")},
                foot_length_cm_at_contact=rnd(100 * dist(jt(0, "kick_toe"), jt(0, "kick_ank"))),
                frames=rows, closest_toe_in_interpolated_playback=dict(offset=float(ts[i]), toe_to_centre_cm=rnd(100 * d_toe[i])))


# ---------------------------------------------------------------- 3
def item3():
    det = load("experiments/ball/ball_track/detections.json")["det"]
    tm = load("experiments/ball/ball_track/time_maps.json")
    fit = load("experiments/ball/ball_track/fit_report_joint.json")
    out = dict(near_contact={o: {k: BF[o][k] for k in ("xyz", "sd", "seen_views", "model", "speed")} for o in range(-2, 3)},
               scene_ball_equals_ball_json=all(np.allclose(ball(o), BF[o]["xyz"], atol=1e-4) for o in range(-6, 7)),
               fit_chi2_dof=rnd(fit["chi2_dof"], 2), fit_reprojection_whole_clip=fit["reprojection"],
               dropped_observations=[(q["view"], q["k"]) for q in fit["dropped"]],
               leave_one_view_out_strike_shift_cm={k: rnd(100 * dist(v["strike"], BF[0]["xyz"])) for k, v in load("experiments/ball/ball_track/leave_one_out.json").items()})
    px = {}
    for v in ("live", "side", "front", "low"):
        px[v] = {}
        for k in range(-2, 3):
            if str(k) not in CAMS[v]:
                continue
            u, r = ball_px(cam(v, k), ball(k))
            ut = C.project(cam(v, k), along(ball, real(v, k)))
            q = det[v].get(str(k))
            px[v][k] = dict(projected=rnd(u), radius_px=rnd(r), detected=rnd(q) if q else None,
                            miss_px=rnd(dist(u, q)) if q else None, miss_px_at_views_own_time=rnd(dist(ut, q)) if q else None,
                            miss_cm_at_ball_depth=rnd(100 * R_REG * dist(ut, q) / r) if q else None)
    out["projection_vs_detection"] = px
    # side + front only, both detected at contact (their clocks are within 0.13 frame of live)
    X = HN.triangulate([cam(v, 0) for v in ("side", "front")], [det[v]["0"] for v in ("side", "front")])
    out["side_front_triangulation_at_contact"] = dict(xyz=rnd(X, 3), from_scene_ball_cm=rnd(100 * dist(X, ball(0))),
                                                      residual_px=[rnd(dist(C.project(cam(v, 0), X), det[v]["0"])) for v in ("side", "front")])
    # independent check: one free flight from the detections before contact, one from those after; never joined
    def flight(ks):
        obs = [(cam(v, k), np.array(det[v][str(k)]), real(v, k)) for v in V3 for k in ks if str(k) in det[v] and str(k) in CAMS[v]]

        def res(p):
            return np.concatenate([C.project(c, p[:3] + p[3:] * t / 60 + 0.5 * np.array([0, 0, -9.81]) * (t / 60) ** 2) - u for c, u, t in obs])
        p0 = np.r_[BF[0]["xyz"], 0, 0, 0]
        s = least_squares(res, p0, loss="soft_l1", f_scale=3.0, x_scale=[1, 1, 1, 10, 10, 10])
        return (lambda t: s.x[:3] + s.x[3:] * t / 60 + 0.5 * np.array([0, 0, -9.81]) * (t / 60) ** 2), len(obs), float(np.median(np.linalg.norm(res(s.x).reshape(-1, 2), axis=1)))
    pre, n0, m0 = flight(range(-12, 0))
    post, n1, m1 = flight(range(1, 13))
    ts = np.round(np.arange(-2, 2.001, 0.01), 2)
    gap = [dist(pre(t), post(t)) for t in ts]
    i = int(np.argmin(gap))
    out["separate_flights_before_and_after"] = dict(
        pictures_before=n0, pictures_after=n1, median_residual_px=[rnd(m0), rnd(m1)],
        before_at_0_from_scene_ball_cm=rnd(100 * dist(pre(0), ball(0))), after_at_0_from_scene_ball_cm=rnd(100 * dist(post(0), ball(0))),
        gap_between_them_at_0_cm=rnd(100 * gap[int(np.argmin(np.abs(ts)))]), closest_at_offset=float(ts[i]), closest_gap_cm=rnd(100 * gap[i]),
        meeting_point_from_scene_ball_cm=rnd(100 * dist((pre(ts[i]) + post(ts[i])) / 2, ball(0))),
        toe_to_meeting_point_cm=rnd(100 * dist(along(lambda k: jt(k, "kick_toe"), float(ts[i])), (pre(ts[i]) + post(ts[i])) / 2)))
    return out


# ---------------------------------------------------------------- the ball the scene's skeleton was actually fitted against
def fit_ball():
    """experiments/first_kick/sequence/fit.py pulled the ankle-toe line to 0.12 m from ITS OWN ball (from the models' marks), then output experiments/ball/ball_track/ball.json instead.
    Its ball is not stored; triangulate the same marks, with the same cameras, at contact."""
    sys.path.insert(0, str(ROOT / "experiments/first_kick/sequence"))
    import fit as SF
    cams, _ = SF.load_cameras()
    boxes = SF.load_players()
    obs, _ = SF.observations(SF.load_raw(SF.SEQ / "raw", ["argon", "sol"]), boxes, None)
    use = [(v, xy, s) for (v, k, j), lst in obs.items() if k == 0 and j == "ball" and (v, k) in cams for xy, s in lst]

    def res(X):
        return np.concatenate([(np.asarray(cams[v, 0].project(X)[0], float).reshape(2) - xy) / s for v, xy, s in use])
    s = least_squares(res, ball(0), loss="soft_l1")
    X = s.x
    return dict(note="approximate: triangulated from the model ball marks at contact only, without the fit's smoothing or per-view time shifts",
                constant_BALL_R_m=float(SF.BALL_R), constant_SIG_CONTACT_m=float(SF.SIG_CONTACT), views=sorted({v for v, _, _ in use}), n_marks=len(use),
                xyz=rnd(X, 3), from_tracked_ball_cm=rnd(100 * dist(X, ball(0))),
                median_residual_px=rnd(float(np.median([dist(cams[v, 0].project(X)[0], xy) for v, xy, s in use]))),
                scene_foot_to_this_ball=toe_ankle(jt(0, "kick_toe"), jt(0, "kick_ank"), X))


# ---------------------------------------------------------------- 4
def marks():
    out = []
    for f in sorted((ROOT / "handmarks/marks").glob("*.json")):
        m = json.loads(f.read_text())
        if abs(m["offset"]) <= 4:
            out.append(m)
    return sorted(out, key=lambda m: (m["offset"], V3.index(m["view"])))


def ray_miss(c, u, X):
    d = C.unproject_dir(c, u)
    w = X - np.array(c["position"])
    return float(np.linalg.norm(w - (w @ d) * d))


def item4():
    det = load("experiments/ball/ball_track/detections.json")["det"]
    out = []
    for m in marks():
        v, k = m["view"], m["offset"]
        c, t = cam(v, k), real(v, k)
        b = along(ball, t)
        ub, r = ball_px(c, b)
        row = dict(picture=m["picture"], offset=k, view_real_offset=t, video_frame=m["video_frame"], ball_radius_px=rnd(r), ball_centre_px=rnd(ub),
                   detected_ball_px=rnd(det[v][str(k)]) if str(k) in det[v] else None)
        for name, j in (("toe", "kick_toe"), ("ankle", "kick_ank")):
            q = m["blind"]["marks"][f"right_{name}"]
            X = along(lambda i: jt(i, j), t)
            us = C.project(c, X)
            e = dict(status=q["status"], scene_px=rnd(us), scene_to_ball_centre_in_radii=rnd(dist(us, ub) / r, 2))
            if q["status"] == "placed":
                h = np.array([q["x"], q["y"]])
                e.update(hand_px=rnd(h), hand_to_ball_centre_px=rnd(dist(h, ub)), hand_to_ball_centre_in_radii=rnd(dist(h, ub) / r, 2),
                         scene_miss_px=rnd(dist(us, h)), scene_miss_cm_at_ball_depth=rnd(100 * R_REG * dist(us, h) / r),
                         hand_line_of_sight_closest_to_ball_centre_cm=rnd(100 * ray_miss(c, h, b)))
                if row["detected_ball_px"]:
                    e["hand_to_DETECTED_ball_in_radii"] = rnd(dist(h, det[v][str(k)]) / r, 2)
            row[name] = e
        out.append(row)
    return out


# ---------------------------------------------------------------- 5
def item5():
    M = marks()
    out = dict(cases={}, counts={})
    for name, j in (("toe", "kick_toe"), ("ankle", "kick_ank")):
        by = {}
        for m in M:
            q = m["blind"]["marks"][f"right_{name}"]
            if q["status"] == "placed":
                by.setdefault(m["offset"], []).append((m["view"], [q["x"], q["y"]]))
        rows = {}
        for o, l in sorted(by.items()):
            if len(l) < 2:
                continue
            cs = [cam(v, o) for v, _ in l]
            X = HN.triangulate(cs, [u for _, u in l])
            rows[o] = dict(views=[v for v, _ in l], xyz=rnd(X, 3), residual_px=[rnd(dist(C.project(c, X), u)) for c, (_, u) in zip(cs, l)],
                           to_ball_centre_cm=rnd(100 * dist(X, ball(o))), scene_joint_off_by_cm=rnd(100 * dist(X, jt(o, j))))
        out["cases"][name] = rows
        out["counts"][name] = len(rows)
    return out


def dense():
    """experiments/first_kick/marks/bicycle/foot_dense.json: an AI's by-eye marks of the kicking leg, the input of the scene's foot. NOT truth."""
    d = load("experiments/first_kick/marks/bicycle/foot_dense.json")
    out = {}
    for o in range(-2, 3):
        e = {}
        for j in ("kick_toe", "kick_ank"):
            l = [m for m in d["marks"] if m["offset"] == o and m["joint"] == j and m["view"] in V3]
            cs = [cam(m["view"], o) for m in l]
            X = HN.triangulate(cs, [m["xy"] for m in l])
            e[j] = dict(views=[m["view"] for m in l], to_ball_centre_cm=rnd(100 * dist(X, ball(o))), from_scene_joint_cm=rnd(100 * dist(X, jt(o, j))),
                        residual_px=[rnd(dist(C.project(c, X), m["xy"])) for c, m in zip(cs, l)])
        out[o] = e
    return out


# ---------------------------------------------------------------- 6
def item6():
    out = {}
    offs = (-2, 0, 2)

    def both(P):   # P(o, joint name) -> xyz
        r = {}
        for o in offs:
            t, a = P(o, "right_toe"), P(o, "right_ankle")
            r[o] = toe_ankle(t, a, ball(o))
            r[o]["boot_tip_pushed_15pct_to_centre_cm"] = rnd(100 * dist(t + HN.PUSH * (t - a), ball(o)))
            r[o]["toe_from_scene_toe_cm"] = rnd(100 * dist(t, jt(o, "kick_toe")))
        return r
    for label, rel in (("sam3d_fit (experiments/body/baseline/sam3d/fit_kick)", "experiments/body/baseline/sam3d/fit_kick/body.json"), ("sam3d_triangulation (tri_kick)", "experiments/body/baseline/sam3d/tri_kick/body.json")):
        M = load(rel)["moments"]
        out[label] = both(lambda o, n: np.array(M[str(o)]["joints"][n], float))
    for rel, keys in (("experiments/body/bodyfit/control/fits.npz", ("X_current", "X_control", "X_no_body")), ("experiments/body/bodyfit/jointed/fits.npz", ("X_jointed", "X_jointed_67ms"))):
        if not (ROOT / rel).exists():
            out[rel] = "missing"
            continue
        z = np.load(ROOT / rel)
        assert str(z["folds"][0]) == "none"
        of, names = list(z["offsets"]), list(z["joints"])
        for k in keys:
            out[f"{k} ({rel}, nothing hidden)"] = both(lambda o, n: z[k][0, of.index(o), names.index(n)].astype(float))
    P = load("v2/pulisic.json")
    J = P["joints"]
    v2 = {}
    for body in ("hand", "auto"):
        i = P[body]["t"].index(0)
        x = P[body]["xyz"][i]
        b = P["ball"]["xyz"][P["ball"]["t"].index(0)]
        v2[body] = toe_ankle(np.array(x[J.index("right_toe")]), np.array(x[J.index("right_ankle")]), np.array(b))
    out["v2_page_pulisic_at_contact"] = v2
    R = load("v2/ronaldo.json")
    J = R["joints"]
    bt, bx = np.array(R["ball"]["t"]), np.array(R["ball"]["xyz"])
    at, ax = np.array(R["auto"]["t"]), np.array(R["auto"]["xyz"])
    rows = {}
    for t in (-0.02, 0.0, 0.02):
        x = ax[int(np.argmin(abs(at - t)))]
        toe, ank = x[J.index("right_toe")], x[J.index("right_ankle")]
        b = bx[int(np.argmin(abs(bt - t)))]
        rows[f"{t:+.2f} s"] = toe_ankle(toe, ank, b)
        rows[f"{t:+.2f} s"]["boot_tip_pushed_15pct_to_centre_cm"] = rnd(100 * dist(toe + HN.PUSH * (toe - ank), b))
    out["v2_page_RONALDO_auto"] = dict(body_step_s=rnd(float(np.median(np.diff(at))), 3), ball_step_s=rnd(float(np.median(np.diff(bt))), 3), rows=rows)
    return out


# ---------------------------------------------------------------- 7
def item7():
    out = dict(toe_moves_cm_from_minus1_to_0=rnd(100 * dist(jt(0, "kick_toe"), jt(-1, "kick_toe"))),
               toe_moves_cm_from_0_to_plus1=rnd(100 * dist(jt(1, "kick_toe"), jt(0, "kick_toe"))),
               ankle_moves_cm_from_minus1_to_0=rnd(100 * dist(jt(0, "kick_ank"), jt(-1, "kick_ank"))),
               scene_toe_speed_m_s={o: FR[o]["motion"]["kick_toe"]["speed"] for o in (-1, 0, 1)})
    out["foot_shifted_against_ball_at_contact"] = {s: toe_ankle(jt(s, "kick_toe"), jt(s, "kick_ank"), ball(0)) for s in (-2, -1, 0, 1, 2)}
    return out


# ---------------------------------------------------------------- extras: the SAM body against the pictures, and other ball positions
def sam_vs_marks():
    """The v2 page's automatic body (the one that puts the toe near the centre) against the hand marks."""
    M = load("experiments/body/baseline/sam3d/fit_kick/body.json")["moments"]
    out = {}
    for m in marks():
        v, k = m["view"], m["offset"]
        if str(k) not in M:
            continue
        c = cam(v, k)
        t, a = (np.array(M[str(k)]["joints"][n], float) for n in ("right_toe", "right_ankle"))
        ub, r = ball_px(c, ball(k))
        row = {}
        for name, X in (("toe", t), ("toe_pushed_to_boot_tip", t + HN.PUSH * (t - a)), ("ankle", a)):
            q = m["blind"]["marks"]["right_toe" if name.startswith("toe") else "right_ankle"]
            u = C.project(c, X)
            row[name] = dict(to_ball_centre_in_radii=rnd(dist(u, ub) / r, 2))
            if q["status"] == "placed":
                row[name]["miss_to_hand_px"] = rnd(dist(u, [q["x"], q["y"]]))
                row[name]["miss_to_hand_cm_at_ball_depth"] = rnd(100 * R_REG * dist(u, [q["x"], q["y"]]) / r)
        out[m["picture"]] = row
    return out


def sam_playback():
    M = load("experiments/body/baseline/sam3d/fit_kick/body.json")["moments"]

    def at(t):   # linear between the body's samples (every 2nd frame), as v2 draws
        lo = 2 * int(np.floor(t / 2))
        a = (t - lo) / 2
        return tuple(np.array(M[str(lo)]["joints"][n], float) * (1 - a) + np.array(M[str(lo + 2)]["joints"][n], float) * a for n in ("right_toe", "right_ankle"))
    ts = np.round(np.arange(-1.5, 1.5001, 0.01), 2)
    d = [dist(at(t)[0], along(ball, t)) for t in ts]
    i = int(np.argmin(d))
    return dict(closest_toe_offset=float(ts[i]), closest_toe_to_centre_cm=rnd(100 * d[i]),
                foot_shifted_interpolated={s: toe_ankle(*at(s), ball(0)) for s in (-1, 0, 1)})


def ball_alternatives(i3):
    """Toe and ankle distances if the ball at contact were where another estimate puts it."""
    M = load("experiments/body/baseline/sam3d/fit_kick/body.json")["moments"]["0"]["joints"]
    alt = {"scene (ball.json)": ball(0)}
    for k, v in load("experiments/ball/ball_track/leave_one_out.json").items():
        if k != "none":
            alt[f"flight fit without {k}"] = np.array(v["strike"])
    alt["side+front pictures at contact"] = np.array(i3["side_front_triangulation_at_contact"]["xyz"])
    out = {}
    for n, b in alt.items():
        out[n] = dict(from_scene_ball_cm=rnd(100 * dist(b, ball(0))))
        for label, t, a in (("scene", jt(0, "kick_toe"), jt(0, "kick_ank")), ("sam", np.array(M["right_toe"]), np.array(M["right_ankle"]))):
            out[n][label] = dict(toe_cm=rnd(100 * dist(t, b)), ankle_cm=rnd(100 * dist(a, b)), segment_cm=rnd(100 * seg_point(a, t, b)[2]))
    return out


# ---------------------------------------------------------------- checks
def checks():
    fl = load("experiments/body/bodyfit/floor/results.json")["cases"][0]
    j = f"right_{fl['kind']}" if fl["joint"].startswith("right") else fl["joint"]
    V = {m["view"]: m for m in (json.loads(f.read_text()) for f in (ROOT / "handmarks/marks").glob("*.json")) if m["offset"] == fl["moment"]}
    cs = [cam(v, fl["moment"]) for v in fl["used"]]
    X = HN.triangulate(cs, [[V[v]["blind"]["marks"][j]["x"], V[v]["blind"]["marks"][j]["y"]] for v in fl["used"]])
    u = C.project(cam(fl["held_out"], fl["moment"]), X)
    return dict(floor_case=f"{fl['joint']} {fl['moment']} predicted in {fl['held_out']}", stored_px=rnd(fl["predicted"], 2), recomputed_px=rnd(u, 2),
                difference_px=rnd(dist(u, fl["predicted"]), 2),
                penalty_spot_px={v: rnd(C.project(cam(v, 0), [11, 0, 0])) for v in V3},
                penalty_spot_paint_rms_px={v: CAMS[v]["0"].get("paint_per_feature", {}).get("penalty_spot") for v in V3})


if __name__ == "__main__":
    i3 = item3()
    out = dict(clip="Pulisic bicycle kick (item 6 also holds a RONALDO comparison)", ball_radius_used_m=R_REG,
               item1_drawn_ball=item1(), item2_scene_distances=item2(), item3_ball_at_contact=i3, scene_fit_own_ball=fit_ball(),
               item4_hand_marks=item4(), item5_hand_triangulation=item5(), extra_ai_dense_marks=dense(), item6_other_fits=item6(),
               item7_time_shift=item7(), extra_sam_body_vs_hand_marks=sam_vs_marks(), extra_sam_playback=sam_playback(),
               extra_ball_alternatives=ball_alternatives(i3), checks=checks())
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, separators=(",", ":")))
