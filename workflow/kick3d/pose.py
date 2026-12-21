"""The kick maths, written once.  The Workflow's custom Python blocks are generated from this file.

Plain functions on plain dicts (JSON in, JSON out), so they are tested without the Workflows engine.
`Camera` and `triangulate` are NOT redefined here: they come from `pitchcam.camera`, and
`build_workflow.py` pastes their source into each block's code, so the Workflow runs the same maths as the scripts.

Inputs
  joints   {view: {joint: {"xy": [x, y], "sigma": px, ...}}}      (the marks/*/joints.json shape)
  cameras  {view: {"focal", "rotation", "position", "size", "k1"}}  (the results/*/cameras_v2.json shape)
  views    list of view names, the order the views arrive in

A view with no camera, or no joints, is skipped and named in `skipped_views`; it never raises.
"""

import numpy as np

from pitchcam.camera import Camera, triangulate  # replaced by the pasted source in the generated blocks

DEFAULT_SIGMA = 8.0
"""Pixels, for a mark that carries no sigma."""

JOINT_ORDER = ["head", "reach_sho", "reach_elb", "reach_wri", "trail_hip", "trail_knee", "trail_ank",
               "kick_hip", "kick_knee", "kick_ank", "ball"]
EDGES = [[1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [8, 9], [9, 10], [5, 8]]
"""1-based pairs into JOINT_ORDER, for the keypoint visualiser."""

SEGMENTS = {
    "kick_thigh": ("kick_hip", "kick_knee"), "kick_shin": ("kick_knee", "kick_ank"),
    "trail_thigh": ("trail_hip", "trail_knee"), "trail_shin": ("trail_knee", "trail_ank"),
    "upper_arm": ("reach_sho", "reach_elb"), "forearm": ("reach_elb", "reach_wri"),
    "hip_width": ("kick_hip", "trail_hip"),
}
PLAUSIBLE_M = {
    "kick_thigh": (0.33, 0.58), "trail_thigh": (0.33, 0.58), "kick_shin": (0.33, 0.55), "trail_shin": (0.33, 0.55),
    "upper_arm": (0.22, 0.38), "forearm": (0.20, 0.34), "hip_width": (0.10, 0.32),
}
"""Adult lengths, for a WARNING only. Nothing is fitted to them."""
KNEES = {"kick": ("kick_hip", "kick_knee", "kick_ank"), "trail": ("trail_hip", "trail_knee", "trail_ank")}


def camera_from_json(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], dtype=float), np.array(d["position"], dtype=float),
                  tuple(d.get("size", (1920, 1080))), float(d.get("k1", 0.0)))


def _mark(joints, view, name):
    m = (joints or {}).get(view, {}).get(name)
    if not m or m.get("xy") is None:
        return None
    return np.array(m["xy"], dtype=float), float(m.get("sigma") or DEFAULT_SIGMA)


def usable_views(joints, cameras, views):
    """({view: Camera}, {view: reason it was skipped}), keeping the order of `views`."""
    cams, skipped = {}, {}
    for v in views:
        c = (cameras or {}).get(v)
        if not c:
            skipped[v] = "no camera"
        elif not (joints or {}).get(v):
            skipped[v] = "no joints"
        else:
            try:
                cams[v] = camera_from_json(c)
            except (KeyError, TypeError, ValueError) as e:
                skipped[v] = f"bad camera ({e})"
    return cams, skipped


def _fit(cams, joints, name, views):
    """One joint from `views`: (point, {view: reprojection px}, {view: sigma}, {view: pixel})."""
    marks = {v: _mark(joints, v, name) for v in views}
    vs = [v for v in views if marks[v] is not None]
    px = np.array([marks[v][0] for v in vs])
    sg = np.array([marks[v][1] for v in vs])
    x, err = triangulate([cams[v] for v in vs], px, sg)
    return x, dict(zip(vs, err)), dict(zip(vs, sg)), dict(zip(vs, px))


def _seen(joints, cams, name):
    return [v for v in cams if _mark(joints, v, name) is not None]


def _z(errs, sigmas):
    return {v: (float(errs[v] / sigmas[v]) if np.isfinite(errs[v]) else float("inf")) for v in errs}


def triangulate_pose(joints, cameras, views, flag_sigmas=3.0):
    """3D joints, per-view reprojection errors, and the joints where the views disagree.

    A joint is flagged when some view's reprojection error is more than `flag_sigmas` times that mark's sigma.
    With 3+ views the suspect view is named by leave-one-out: the one view whose removal leaves the others
    agreeing while the removed mark itself is off. If that is not clear-cut (two views would both explain it,
    or none) nobody is named. With 2 views nobody is ever named, because two rays cannot say which is wrong.
    A joint seen in only 2 views has "cross_checked": False: two rays nearly always meet, so a small error there
    does not mean the marks are right.
    """
    views = list(views)
    cams, skipped = usable_views(joints, cameras, views)
    names = sorted({n for v in cams for n in joints[v]})
    points, detail, unplaced, flags = {}, {}, {}, []
    for n in names:
        vs = _seen(joints, cams, n)
        if len(vs) < 2:
            unplaced[n] = f"seen in {len(vs)} usable view(s); need 2"
            continue
        x, err, sg, px = _fit(cams, joints, n, vs)
        z = _z(err, sg)
        worst = max(z, key=z.get)
        flagged = z[worst] > flag_sigmas
        suspect, note = None, ""
        if flagged and len(vs) == 2:
            note = "the 2 views disagree; with 2 views there is no way to say which is wrong"
        elif flagged:
            cands = {}
            for v in vs:
                rest = [u for u in vs if u != v]
                x2, e2, s2, _ = _fit(cams, joints, n, rest)
                z2 = _z(e2, s2)
                own = float(np.linalg.norm(cams[v].project(x2)[0] - np.array(_mark(joints, v, n)[0])) / sg[v])
                if max(z2.values()) <= flag_sigmas and own > flag_sigmas:
                    cands[v] = own
            if len(cands) == 1:
                suspect = next(iter(cands))
                note = f"without {suspect} the other views agree and {suspect}'s mark is {cands[suspect]:.1f} sigma off the result"
            elif cands:
                note = "more than one view could be the cause (" + ", ".join(sorted(cands)) + "); not naming one"
            else:
                note = "no single view explains it (leave-one-out leaves the rest still disagreeing)"
        points[n] = [float(c) for c in x]
        detail[n] = {"xyz": points[n], "views": vs, "reprojection_px": {v: float(e) for v, e in err.items()},
                     "sigma_px": {v: float(s) for v, s in sg.items()}, "z": z, "flagged": bool(flagged),
                     "suspect_view": suspect, "note": note,
                     "cross_checked": len(vs) >= 3}
        if flagged:
            flags.append({"joint": n, "worst_view": worst, "worst_z": z[worst], "suspect_view": suspect, "note": note})
    rms = {}
    for v in cams:
        e = [d["reprojection_px"][v] for d in detail.values() if v in d["reprojection_px"]]
        if e:
            rms[v] = float(np.sqrt(np.mean(np.square(e))))
    return {"points": points, "detail": detail, "flags": flags, "views_used": list(cams), "skipped_views": skipped,
            "unplaced": unplaced, "view_rms_px": rms}


def _angle(a, b, c):
    u, w = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1))))


def leg_metrics(detail, joints, cameras, draws=200, seed=0, low=5.0, high=95.0):
    """Segment lengths, knee angles and ball height, each with a low-high percentile range from the marks' sigma.

    The range comes from re-marking every joint in every view `draws` times with Gaussian noise of that mark's sigma
    and re-triangulating. It says how much the pixel marks matter; it does NOT include camera error.
    A knee angle is only ever reported together with its range.
    """
    rng = np.random.default_rng(seed)
    cams, _ = usable_views(joints, cameras, list(cameras or {}))
    need = {j for a, b in SEGMENTS.values() for j in (a, b)} | {j for k in KNEES.values() for j in k} | {"ball"}
    need = sorted(j for j in need if j in detail)
    samples = {j: [] for j in need}
    for _ in range(int(draws)):
        for j in need:
            vs = detail[j]["views"]
            px = np.array([_mark(joints, v, j)[0] for v in vs]) + rng.normal(size=(len(vs), 2)) * np.array(
                [[detail[j]["sigma_px"][v]] for v in vs])
            samples[j].append(triangulate([cams[v] for v in vs], px, np.array([detail[j]["sigma_px"][v] for v in vs]))[0])
    samples = {j: np.array(s) for j, s in samples.items()}
    centre = {j: np.array(detail[j]["xyz"]) for j in need}

    def band(values):
        return [float(np.percentile(values, low)), float(np.percentile(values, high))]

    lengths, warnings = {}, []
    for s, (a, b) in SEGMENTS.items():
        if a in centre and b in centre:
            d = float(np.linalg.norm(centre[a] - centre[b]))
            lengths[s] = {"m": d, "range_m": band(np.linalg.norm(samples[a] - samples[b], axis=1))}
            lo, hi = PLAUSIBLE_M[s]
            if not lo <= d <= hi:
                warnings.append(f"The {s.replace('_', ' ')} comes out {d:.2f} m long; an adult's is usually {lo:.2f} to {hi:.2f} m. "
                                "A camera or a mark is probably off.")
        else:
            warnings.append(f"{s} not measured: {a if a not in centre else b} was not placed in 3D.")
    knees = {}
    for leg, (h, k, a) in KNEES.items():
        if all(j in centre for j in (h, k, a)):
            angles = [_angle(samples[h][i], samples[k][i], samples[a][i]) for i in range(len(samples[h]))]
            knees[leg] = {"deg": _angle(centre[h], centre[k], centre[a]), "range_deg": band(angles)}
            if knees[leg]["range_deg"][1] - knees[leg]["range_deg"][0] > 40:
                warnings.append(f"{leg} knee angle is very uncertain: {knees[leg]['range_deg'][0]:.0f} to {knees[leg]['range_deg'][1]:.0f} degrees.")
        else:
            miss = [j for j in (h, k, a) if j not in centre]
            warnings.append(f"{leg} knee angle not given: {', '.join(miss)} not placed in 3D.")
    ball = None
    if "ball" in centre:
        ball = {"m": float(centre["ball"][2]), "range_m": band(samples["ball"][:, 2])}
        if ball["m"] < -0.1 or ball["m"] > 4.0:
            warnings.append(f"Ball height {ball['m']:.2f} m is not believable for a kick; check the cameras.")
    else:
        warnings.append("Ball height not given: ball not placed in 3D.")
    return {"lengths": lengths, "knee_angles": knees, "ball_height": ball, "warnings": warnings,
            "range_note": f"{low:.0f}-{high:.0f}% from pixel marks only (sigma), {int(draws)} draws, seed {seed}; camera error not included"}


def project_skeleton(points, joints, cameras, view):
    """The 3D joints and the original marks, in one view's pixels: {"projected": {joint: [x, y]}, "marks": {...}}.

    A view with no camera has no projection ({}), but its marks are still returned.
    """
    projected = {}
    c = (cameras or {}).get(view)
    if c:
        cam = camera_from_json(c)
        for n, p in (points or {}).items():
            xy = cam.project(np.array(p, dtype=float)[None])[0]
            if np.all(np.isfinite(xy)):
                projected[n] = [float(xy[0]), float(xy[1])]
    marks = {n: [float(m["xy"][0]), float(m["xy"][1])] for n, m in ((joints or {}).get(view) or {}).items() if m.get("xy") is not None}
    return {"projected": projected, "marks": marks}


def keypoint_arrays(pixels, size):
    """Fixed-slot arrays for the keypoint visualiser: (xy (K,2), confidence (K,), names (K,), ids (K,)).

    A joint that is not placed gets (0, 0) and confidence 0, which the visualiser skips.
    """
    xy = np.zeros((len(JOINT_ORDER), 2), dtype=np.float32)
    conf = np.zeros(len(JOINT_ORDER), dtype=np.float32)
    for i, n in enumerate(JOINT_ORDER):
        p = (pixels or {}).get(n)
        if p is not None and 0 <= p[0] < size[0] and 0 <= p[1] < size[1]:
            xy[i], conf[i] = p, 1.0
    return xy, conf, np.array(JOINT_ORDER, dtype=object), np.arange(len(JOINT_ORDER))
