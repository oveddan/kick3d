"""One robust fit of the whole kick: marks (per view and frame) -> 3D skeleton at the 7 marked frames, smooth in between.

  uv run -q python experiments/first_kick/sequence/fit.py --models argon,sol,astra --decisions on --out scene/kick.json
  uv run -q python experiments/first_kick/sequence/fit.py --contact-only --out experiments/first_kick/sequence/kick_contact_only.json      # format proof from the 5-model contact consensus
Options: --raw DIR (default experiments/first_kick/sequence/raw)  --models  --decisions on|off  --draws N (motion sd, default 24)  --no-time (no per-view time offset)

Steps: (1) per view/frame/joint, combine the models' upright+rotated answers (mean; both kept as weak observations when they disagree strongly),
then the frozen voting rule of experiments/first_kick/consensus/ (median, drop beyond max(3 MAD, 12 grid units); 2 voters: mean with larger sigma, strongly disagreeing
voters stay as two weak observations; 1 voter: larger sigma). (2) One least-squares fit with a robust loss: reprojection in every usable view,
shared bone lengths (soft adult priors for 1.78 m, left = right), smooth motion (second differences, looser for the kicking leg and ball),
feet/hands/body above ground, ball its own track with a break at contact and meeting the kicking boot at contact, optional per-view time
offset (live is the reference). Marks whose residual stays above REJECT sigma are dropped and listed (view, frame, joint). (3) Dense playback by a
cubic spline through the 7 frames (ball: two splines, split at contact). Joints without enough evidence are null, never invented.
Status: seen = >= 2 views agree at that marked frame; estimated = 1 view only, or no view but both neighbouring marked frames have it, or
interpolated between marked frames."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seqcommon import *
sys.path.insert(0, str(ROOT / "pipeline"))
import decide
from cameras import cam_from_json

JOINTS = ["head", "neck", "reach_sho", "reach_elb", "reach_wri", "other_sho", "other_elb", "other_wri", "kick_hip", "kick_knee", "kick_ank",
          "kick_toe", "trail_hip", "trail_knee", "trail_ank", "trail_toe"]
JOINTS = JOINTS[:]  # 16 body joints; ball is index 16
NJ = len(JOINTS) + 1
JI = {n: i for i, n in enumerate(JOINTS)}; JI["ball"] = len(JOINTS)
ALL = JOINTS + ["ball"]
# bone classes: name -> (prior mean m, sd m, [(a, b), ...])
BONECLASS = {
    "head_neck": (0.20, 0.04, [("head", "neck")]),
    "neck_sho": (0.19, 0.03, [("neck", "reach_sho"), ("neck", "other_sho")]),
    "upper_arm": (0.32, 0.03, [("reach_sho", "reach_elb"), ("other_sho", "other_elb")]),
    "forearm": (0.26, 0.03, [("reach_elb", "reach_wri"), ("other_elb", "other_wri")]),
    "torso": (0.52, 0.05, [("neck", "kick_hip"), ("neck", "trail_hip")]),
    "hip_w": (0.17, 0.03, [("kick_hip", "trail_hip")]),
    "thigh": (0.43, 0.03, [("kick_hip", "kick_knee"), ("trail_hip", "trail_knee")]),
    "shin": (0.42, 0.03, [("kick_knee", "kick_ank"), ("trail_knee", "trail_ank")]),
    "foot": (0.20, 0.03, [("kick_ank", "kick_toe"), ("trail_ank", "trail_toe")]),
}
CLASSES = list(BONECLASS)
# --hip-prior (off by default, so a default run reproduces scene/kick.json v1): the distance between the hip joint centres gets an anatomical prior instead
# of the loose 17 +- 3 cm. Why: with the loose prior the fit settles at 15.2 cm, narrow for an adult (17-20 cm). The marks
# cannot settle it: triangulated from >= 3 views without any bone prior the width is 16.4 cm (median of 25 frames, IQR 14.7-19.9), and the models' hip marks
# disagree between views (wider than the fit in live by x1.45, narrower in front by x0.90). The hip outline marked by eye where he faces the camera is
# 31-36 cm; hip joint centres sit at about half the outline width (17-18 cm). Hence 17.5 cm, sd 1 cm.
HIP_PRIOR = (0.175, 0.010)
BONES = [(a, b, CLASSES.index(c)) for c, (_, _, bl) in BONECLASS.items() for a, b in bl]
SIG_BONE = 0.03        # m, how strictly a bone keeps its length at each marked frame
SIG_ACC = {"default": 0.20, "kick_hip": 0.25, "kick_knee": 0.35, "kick_ank": 0.60, "kick_toe": 0.60, "ball": 0.40}  # m, second difference over 4 frames
ZMIN = {"ball": 0.10, "kick_toe": 0.0, "trail_toe": 0.0, "kick_ank": 0.05, "trail_ank": 0.05, "reach_wri": 0.02, "other_wri": 0.02, "kick_knee": 0.15,
        "trail_knee": 0.15, "kick_hip": 0.25, "trail_hip": 0.25, "neck": 0.10, "head": 0.10, "reach_sho": 0.08, "other_sho": 0.08, "reach_elb": 0.04, "other_elb": 0.04}
SIG_Z = 0.03
# Anatomy: the shoulder line (reach -> other shoulder) and the hip line (kick -> trail hip) never point more than 90 degrees apart once the reach arm and the
# trailing leg are on the same side of his body (as at contact): the torso does not twist further. Penalised when cos(angle) between the shoulder line and
# the reversed hip line drops below TWIST_MIN, sd TWIST_SIG. This decides which way round the shoulders lie in depth where live and side (30 degrees apart)
# cannot tell.
TWIST_MIN, TWIST_SIG = 0.0, 0.1
# After landing (from LAND_AT, frames) he lies, sits and kneels: back, hips, shoulders, elbows and knees touch the grass, so the joint-centre floors drop to about
# the thickness of the body part under them (nothing may go below the ground).
LAND_AT = 12.0
ZMIN_LYING = {"ball": 0.10, "kick_toe": 0.0, "trail_toe": 0.0, "kick_ank": 0.04, "trail_ank": 0.04, "reach_wri": 0.02, "other_wri": 0.02, "kick_knee": 0.05,
              "trail_knee": 0.05, "kick_hip": 0.08, "trail_hip": 0.08, "neck": 0.08, "head": 0.08, "reach_sho": 0.06, "other_sho": 0.06, "reach_elb": 0.03, "other_elb": 0.03}


def zmin_at(name, t):
    return (ZMIN_LYING if t >= LAND_AT else ZMIN).get(name, 0.05)
BALL_R, SIG_CONTACT = 0.12, 0.06   # ball centre to the kicking boot segment at contact
DT_SIGMA, DT_MAX = 1.0, 3.0        # frames
DT_PRIOR, DT_PRIOR_SIGMA = {}, 0.3  # optional prior mean per view (frames), e.g. the ball track's offsets (experiments/ball/ball_track/fit_report.json); empty = centred on 0 with DT_SIGMA
MAX_NFEV = int(__import__("os").environ.get("FIT_NFEV", "60"))   # solver evaluations per round (env FIT_NFEV)
REJECT = 4.0                       # normalised residual (sigma units, 2D norm) above which a mark is dropped
F_SCALE = 2.0
FPS = 60.0
MIN_SIGMA = 3.0                    # px
# voting constants, in grid units of the crop (1000 across), as in experiments/first_kick/consensus/combine.py
FLOOR, DROP_FLOOR, GAP_STRONG, DISAGREE2 = 10.0, 12.0, 60.0, 40.0
CAL_FILE = SEQ / "motion_calibration.json"
# early-batch crops that do not show him (checked by eye on experiments/first_kick/sequence/early/crops): front -60, the box holds Haiti players and a teammate, not him
EARLY_SKIP = {("front", -60)}
# Dense kicking-leg marks placed by eye (experiments/first_kick/marks/bicycle/foot_dense.json, see that file's note): every frame -10..+6 in all four views. For these joints and frames
# they REPLACE the model marks (a joint left out there was hidden or unreadable, so it gets no mark at all). Smeared boots carry an elongated uncertainty.
DENSE_FILE = ROOT / "experiments/first_kick/marks/bicycle/foot_dense.json"
# every dense-mark file used (same format); trail_dense.json: the trailing leg -21..-4 in live, side and front
DENSE_FILES = (DENSE_FILE, ROOT / "experiments/first_kick/marks/bicycle/trail_dense.json", ROOT / "experiments/first_kick/marks/bicycle/arms_early_dense.json",
               ROOT / "experiments/first_kick/marks/bicycle/legs_early_dense.json", ROOT / "experiments/first_kick/marks/bicycle/legs_late_dense.json",
               ROOT / "experiments/first_kick/marks/bicycle/body_cross_dense.json")   # *_early_* only with --early, *_late_* only with --late   # arms_early: live/side arms -90..-40 (used with --early)
DENSE_NOTE = ("kicking leg -10..+6: foot_dense.json; trailing leg -21..-4: trail_dense.json; arms -90..-40: arms_early_dense.json; both legs -80..-37 (the quick step): "
              "legs_early_dense.json; legs at +21..+39 and +87..+93: legs_late_dense.json; whole body from the cross (-117) to -88: body_cross_dense.json; all in experiments/first_kick/marks/bicycle/")
DENSE_JOINTS = ("head", "neck", "kick_hip", "trail_hip", "kick_knee", "kick_ank", "kick_toe", "trail_knee", "trail_ank", "trail_toe", "reach_sho", "reach_elb", "reach_wri", "other_sho", "other_elb", "other_wri")
# The kick is a whip: near contact the kicking leg may bend its path much faster than elsewhere. Smoothing sigma multiplied by these factors at knots inside
# WHIP_WINDOW (frames), so the spline can follow the swing instead of cutting the corner. Elsewhere unchanged.
WHIP = {"kick_knee": 1.5, "kick_ank": 2.0, "kick_toe": 2.0}
WHIP_WINDOW = (-6.0, 3.0)
# Feet seen planted by eye before the jump (live and side, every frame, experiments/first_kick/marks/bicycle/legs_early_dense.json): between consecutive knots inside the interval the
# ankle and toe may move only SIG_PLANT m per frame (1 sd), so marking noise does not make a planted boot wander. Swinging feet keep the normal smoothing.
PLANTED = {"kick_ank": [(-117.0, -96.0), (-58.0, -45.0)], "kick_toe": [(-117.0, -96.0), (-58.0, -45.0)], "trail_ank": [(-117.0, -91.0), (-66.0, -56.0)],
           "trail_toe": [(-117.0, -91.0), (-66.0, -56.0)]}   # -117..-96/-91: from the cross he waits with both boots still; his right (kicking) boot edges outward from about -95 (body_cross_dense.json; names exchanged 2026-12-18, see EARLY_LEG_FLIP_FROM)   # ends 2 frames before each boot is seen to move, so it can start smoothly
SIG_PLANT = 0.012
# ...and the foot that steps (the quick step, about -71..-60: his right = kicking boot goes back and across to his left, behind the planted left boot; before it, -78..-71, the left boot shifts in) keeps looser smoothing, so
# the spline can follow a step that lasts about 10 frames instead of averaging it away (sigma multiplied by the factor at knots inside the window).
SWING = {"kick_knee": [(-76.0, -57.0, 2.0)], "kick_ank": [(-76.0, -57.0, 2.5)], "kick_toe": [(-76.0, -57.0, 2.5)],
         "trail_knee": [(-78.0, -66.0, 2.0)], "trail_ank": [(-78.0, -66.0, 2.5)], "trail_toe": [(-78.0, -66.0, 2.5)]}


class Sigma(float):
    """A mark's uncertainty (px, 1 sd). A plain float is round. An elongated one (a motion-blurred boot) carries its 2x2 covariance C and whitening matrix W
    (sigma_along along the blur direction angle_deg, image coordinates, sigma_across across it); its float value is the geometric mean, used wherever one
    number is needed (voting, ray intersection, inlier tests)."""
    def __new__(cls, along, across, angle_deg):
        s = super().__new__(cls, float(np.sqrt(along * across)))
        a = np.radians(angle_deg); u = np.array([np.cos(a), np.sin(a)]); n = np.array([-u[1], u[0]])
        s.C = along ** 2 * np.outer(u, u) + across ** 2 * np.outer(n, n); s.W = np.vstack([u / along, n / across]); s.spec = (along, across, angle_deg)
        return s


_REAL = None


def real_time(v, k):
    """Real time (frames, live clock) shown by view frame contact+k: experiments/ball/ball_track/cameras.json "real_offset" (front repeats a frame before -50 and low before -48,
    so their frame k shows about k+1 there; side/front/low also carry the ball track's sub-frame offsets). Falls back to k. The per-view time offset fitted
    here (dt, prior 0) is then only a residual on top of this clock."""
    global _REAL
    if _REAL is None:
        _REAL = {}
        f = ROOT / "experiments/ball/ball_track/cameras.json"
        if f.exists():
            for vv, rows in json.load(open(f))["views"].items():
                for kk, e in rows.items():
                    if e.get("real_offset") is not None: _REAL[(vv, int(kk))] = float(e["real_offset"])
    return LATE_REAL.get((v, int(k)), _REAL.get((v, int(k)), float(k)))


LATE_REAL = {}   # late batch: answers carry the wanted moment; the picture actually used shows real_offset (experiments/first_kick/sequence/late/moments.json)


def whitener(sg):
    return sg.W if isinstance(sg, Sigma) else np.eye(2) / float(sg)


def perturb(rng, xy, sg):
    return np.asarray(xy, float) + (rng.multivariate_normal(np.zeros(2), sg.C) if isinstance(sg, Sigma) else rng.normal(0, sg, 2))


def load_dense(cams, path=DENSE_FILE):
    """Dense foot marks -> ({(view, k, joint): [(xy, sigma)]}, set of (view, k, joint) they cover). Adds the per-frame cameras of experiments/ball/ball_track/cameras.json (same method as
    experiments/first_kick/sequence/cameras.json, checked on the paint) for frames that have no camera yet. The covered set is every view x frame x joint of the file's range,
    marked or not, so that model marks there are replaced even where the joint was left out as hidden."""
    if not Path(path).exists(): return {}, set()
    d = json.load(open(path)); bc = json.load(open(ROOT / "experiments/ball/ball_track/cameras.json"))["views"]; obs = {}
    cover = ({(v, int(k), j) for v, k in d["cover"] for j in d["joints"]} if "cover" in d else
             {(v, k, j) for v in d.get("views", VIEWS) for k in d["offsets"] for j in d["joints"]})   # "cover": explicit [view, offset] pairs whose model leg marks are replaced
    for m in d["marks"]:
        v, k, j = m["view"], int(m["offset"]), m["joint"]
        if (v, k) not in cams:
            e = bc.get(v, {}).get(str(k))
            if e is None or not e.get("ok", False): continue
            cams[(v, k)] = cam_from_json(e["camera"])
        sg = Sigma(m["sigma_along"], m["sigma_across"], m["angle_deg"]) if "sigma_along" in m else max(float(m["sigma"]), MIN_SIGMA)
        obs.setdefault((v, k, j), []).append((np.array(m["xy"], float), sg))
    return obs, cover


def merge_dense(obs, dense, cover):
    out = {key: lst for key, lst in obs.items() if key not in cover}; out.update(dense); return out


# =============================================================== marks -> observations
def vote(voters, side):
    """voters {name: xy px} (a model's two variants already merged unless they disagree strongly). Returns (list of (xy, sigma), dropped names)."""
    s = side / 1000.0; floor = max(MIN_SIGMA, FLOOR * s)
    names = list(voters); p = np.array([voters[n] for n in names], float)
    if len(names) >= 3:
        med = np.median(p, 0); d = np.linalg.norm(p - med, axis=1); mad = float(np.median(d))
        keep = d <= max(3 * mad, DROP_FLOOR * s)
        if keep.sum() >= 3:
            xy = np.median(p[keep], 0); rms = float(np.sqrt(np.mean(np.linalg.norm(p[keep] - xy, axis=1) ** 2)))
            return [(xy, max(floor, rms / np.sqrt(2)))], [n for n, k in zip(names, keep) if not k]
        dropped = [n for n, k in zip(names, keep) if not k]; p = p[keep]; names = [n for n, k in zip(names, keep) if k]
    else:
        dropped = []
    if len(names) == 2:
        d = float(np.linalg.norm(p[0] - p[1]))
        if d <= DISAGREE2 * s: return [(p.mean(0), max(1.5 * floor, d / 2))], dropped
        return [(q, max(2 * floor, d / 2)) for q in p], dropped   # disagree strongly: two weak observations, the fit decides
    if len(names) == 1: return [(p[0], 2.5 * floor)], dropped
    return [], dropped


def observations(raw, boxes, factors=None):
    """raw {(view, k, joint): {model: {rot: xy px}}}. -> obs {(view, k, joint): [(xy, sigma)]}, votes_dropped [(view, k, joint, who)]."""
    obs, dropped = {}, []
    for (v, k, j), models in raw.items():
        side = boxes[v][str(k)][2]; s = side / 1000.0; voters = {}
        for m, vr in models.items():
            pts = list(vr.values())
            if len(pts) == 2 and np.linalg.norm(np.subtract(pts[0], pts[1])) > GAP_STRONG * s:
                for r, q in vr.items(): voters[f"{m}:{r}"] = q
            elif pts: voters[m] = np.mean(pts, axis=0)
        o, d = vote(voters, side)
        f = (factors or {}).get((v, k, j), 1.0)
        if o: obs[(v, k, j)] = [(xy, sg * f) for xy, sg in o]
        dropped += [(v, k, j, n) for n in d]
    return obs, dropped


def load_raw(raw_dir, models):
    raw = {}
    for f in Path(raw_dir).glob("*.json"):
        d = json.load(open(f))
        m = f.stem.split("__")[0]
        if m not in models or "points" not in d: continue
        for j, p in d["points"].items():
            if p.get("xy_frame") is not None and j in JI:
                raw.setdefault((d["view"], d["offset"], j), {}).setdefault(m, {})[d["rot"]] = p["xy_frame"]
    return raw


# =============================================================== identity swaps (kick/trail legs, reach/other arms)
LEG_PAIRS = [("kick_hip", "trail_hip"), ("kick_knee", "trail_knee"), ("kick_ank", "trail_ank"), ("kick_toe", "trail_toe")]
ARM_PAIRS = [("reach_sho", "other_sho"), ("reach_elb", "other_elb"), ("reach_wri", "other_wri")]
LEG_NAMES = {a: b for x, y in LEG_PAIRS for a, b in ((x, y), (y, x))}
LATE_LEG_FLIP_FROM = 44   # see main(): leg labels of the late batch exchanged from this frame on
ARM_NAMES = {a: b for x, y in ARM_PAIRS for a, b in ((x, y), (y, x))}
# Arm identity from +30: at +27..+29 both hands are raised; the reach (right) hand, image-right in side, stays up through +31..+45 while the other comes down to
# the grass, but the late model answers (and the chain) give the raised hand the other label from +30 on. Exchanged here; with it the shoulder line keeps
# its side against the hips (TWIST) through +30..+93 instead of turning 180 degrees at +34. Env FIT_ARM_FLIP overrides ("" = off).
LATE_ARM_FLIP_FROM = (lambda e: float(e) if e else None)(__import__("os").environ.get("FIT_ARM_FLIP", "30"))
EARLY_LEG_FLIP = True
# Left/right fix (2026-12-18): he kicks with his RIGHT foot, so kick_* is his right leg and reach_* his LEFT arm in every frame. The early batch's leg labels
# are exchanged (EARLY_LEG_FLIP) only from EARLY_LEG_FLIP_FROM on (he has turned out of his back-to-camera stance there); before it, with his back to live
# and side, the models' own labels already put kick on his right. Arm labels of model answers up to EARLY_ARM_FLIP_TO (frames) are exchanged: the chain
# from contact keeps "reach" on the image-right arm through his turn at -36..-32, which is his right arm (sleeve patch) up to -36 and his left from -32.
EARLY_LEG_FLIP_FROM = -62
EARLY_ARM_FLIP_TO = (lambda e: float(e) if e else None)(__import__("os").environ.get("FIT_EARLY_ARM_FLIP", "-36"))
SWAP_RATIO, SWAP_MARGIN = 0.7, 0.03   # swap a model answer's labels when that fits the prediction at < 70% of the cost and by > 3% of the crop side per joint


def resolve_swaps(raw, cams, boxes):
    """Models may label the two legs (or arms) the wrong way round, above all when he is still standing. Identity is clear at contact (5-model consensus marks,
    `experiments/first_kick/marks/bicycle/joints_consensus.json`: used here ONLY as the identity anchor at contact). From there, frame by frame outward (towards -36 and towards +12),
    each model answer (model, variant) in each view is compared with the previous resolved 3D skeleton, extrapolated in time and projected into that view; the
    labelling that fits better is kept, the other is swapped (arm and leg groups separately). The 3D of each frame comes from the resolved answers, so the
    choice is consistent across views and continuous in time. Returns (new raw, list of swaps)."""
    raw = {key: {m: dict(vr) for m, vr in ms.items()} for key, ms in raw.items()}; swaps = []
    by = {}
    for (v, k, j), ms in raw.items():
        for m, vr in ms.items():
            for rot, xy in vr.items(): by.setdefault((v, k), {}).setdefault((m, rot), {})[j] = np.asarray(xy, float)
    ks = sorted({k for (_, k) in by}); cons = json.load(open(ROOT / "experiments/first_kick/marks/bicycle/joints_consensus.json"))

    def decide(v, k, ref, groups, anchor=False):
        side = boxes[v][str(k)][2]
        for (m, rot), pts in by.get((v, k), {}).items():
            for gname, pairs in groups.items():
                keep = swap = 0.0; n = 0
                for a, b in pairs:
                    if anchor:   # contact: only the first name of the pair has a reference (consensus has no 'other' arm)
                        ra = ref.get(a)
                        if ra is None: continue
                        if a in pts: keep += np.linalg.norm(pts[a] - ra); n += 1
                        if b in pts: swap += np.linalg.norm(pts[b] - ra)
                        if a in pts and b not in pts: swap += 0.0
                        continue
                    ra, rb = ref.get(a), ref.get(b)
                    if ra is None or rb is None: continue
                    for ja, jb, r1, r2 in ((a, b, ra, rb),):
                        if a in pts and b in pts: keep += np.linalg.norm(pts[a] - ra) + np.linalg.norm(pts[b] - rb); swap += np.linalg.norm(pts[a] - rb) + np.linalg.norm(pts[b] - ra); n += 2
                        elif a in pts: keep += np.linalg.norm(pts[a] - ra); swap += np.linalg.norm(pts[a] - rb); n += 1
                        elif b in pts: keep += np.linalg.norm(pts[b] - rb); swap += np.linalg.norm(pts[b] - ra); n += 1
                if n >= 2 and swap < SWAP_RATIO * keep and (keep - swap) / n > SWAP_MARGIN * side:
                    for a, b in pairs:
                        pa, pb = pts.get(a), pts.get(b)
                        pts.pop(a, None); pts.pop(b, None)
                        if pb is not None: pts[a] = pb
                        if pa is not None: pts[b] = pa
                        ea, eb = raw.get((v, k, a), {}).get(m, {}), raw.get((v, k, b), {}).get(m, {})
                        xa, xb = ea.get(rot), eb.get(rot)
                        if xa is not None: ea.pop(rot); raw.setdefault((v, k, b), {}).setdefault(m, {})[rot] = xa
                        if xb is not None: eb.pop(rot); raw.setdefault((v, k, a), {}).setdefault(m, {})[rot] = xb
                    swaps.append(dict(view=v, offset=k, model=m, variant=rot, group=gname, cost_keep_px=round(keep / n, 1), cost_swap_px=round(swap / n, 1)))

    def triangulate(k):
        sub = {(v, kk, j): ms for (v, kk, j), ms in raw.items() if kk == k and (v, k) in cams}
        obs, _ = observations(sub, boxes); items = {}
        for (v, kk, j), lst in obs.items():
            for xy, sg in lst: items.setdefault(j, []).append((cams[(v, k)], np.asarray(xy, float), sg))
        return {j: ray_point(it) for j, it in items.items() if len({id(c) for c, _, _ in it}) >= 2}

    groups = {"legs": LEG_PAIRS, "arms": ARM_PAIRS}
    if 0 in ks:
        for v in VIEWS:
            if (v, 0) in cams and v in cons:
                ref = {j: np.array(e["xy"], float) for j, e in cons[v].items() if j in JI}
                decide(v, 0, ref, groups, anchor=True)
    hist0 = {0: triangulate(0)} if 0 in ks else {}
    for chain in ([k for k in ks if k > 0], [k for k in sorted(ks, key=lambda x: -x) if k < 0]):
        hist = [(0, hist0.get(0, {}))]
        for k in chain:
            (k1, P1) = hist[-1]; pred = {j: p.copy() for j, p in P1.items()}
            if len(hist) >= 2:
                (k2, P2) = hist[-2]
                for j, p in P1.items():
                    if j in P2: pred[j] = p + (p - P2[j]) * min(abs((k - k1) / (k1 - k2)), 1.5 if abs(k - k1) <= 2 else 0.5) * np.sign((k - k1) / (k1 - k2))   # damped over long gaps (he rolls)
            for v in VIEWS:
                if (v, k) not in cams: continue
                ref = {j: cams[(v, k)].project(p[None])[0] for j, p in pred.items()}
                ref = {j: r for j, r in ref.items() if np.isfinite(r).all()}
                decide(v, k, ref, groups)
            P = triangulate(k); merged = dict(P1); merged.update(P); hist.append((k, merged))
    return raw, swaps


# =============================================================== cameras
def load_cameras(path=SEQ / "cameras.json", max_line_rms=4.0, min_lines=2):
    """{(view, k): Camera}, dropping view/frame pairs whose pitch lines do not land on the paint."""
    data = json.load(open(path))["views"]; cams, dropped = {}, []
    for v in VIEWS:
        for k in OFFSETS:
            if (v, k) in NOSHOT: dropped.append((v, k)); continue
            e = data[v][str(k)]; ck = e["check"]
            if ck["line_rms_px"] is None or ck["line_rms_px"] > max_line_rms or len(ck["per_line_rms"]) < min_lines: dropped.append((v, k)); continue
            cams[(v, k)] = cam_from_json(e["camera"])
    return cams, dropped


# =============================================================== splines (linear in the knot values)
def track_weights(t, knots, brk=None, nu=0):
    """Weights (len(t), n_knots) of a not-a-knot cubic spline through the knot values, evaluated at times t (frames); nu = derivative order.
    brk: time of a break (ball contact): two separate splines, left and right of it."""
    t = np.atleast_1d(np.asarray(t, float)); n = len(knots); W = np.zeros((len(t), n))
    segs = [(0, n - 1)]
    if brk is not None and brk in knots and 0 < list(knots).index(brk) < n - 1:
        b = list(knots).index(brk); segs = [(0, b), (b, n - 1)]
    for si, (lo, hi) in enumerate(segs):
        m = (t < brk) if (len(segs) == 2 and si == 0) else (t >= brk) if len(segs) == 2 else np.ones(len(t), bool)
        if not m.any(): continue
        if hi == lo: W[m, lo] += 1.0 if nu == 0 else 0.0; continue
        sp = CubicSpline(np.asarray(knots[lo:hi + 1], float), np.eye(hi - lo + 1), bc_type="not-a-knot", extrapolate=True)
        W[np.ix_(m, range(lo, hi + 1))] = sp(t[m], nu) if nu else sp(t[m])
    return W


class Problem:
    def __init__(self, obs, cams, ks, time_offsets=True):
        self.obs, self.cams, self.ks = obs, cams, list(ks); self.nk = len(self.ks); self.knots = np.array(self.ks, float)
        self.brk = 0.0 if 0 in self.ks else None
        self.time = time_offsets and self.nk >= 2
        self.free_views = [v for v in VIEWS if v != "live"] if self.time else []
        self.dt_index = {v: i for i, v in enumerate(self.free_views)}
        self.sigma_acc = np.array([SIG_ACC.get(n, SIG_ACC["default"]) for n in ALL])
        self.zmin = np.array([[zmin_at(n, k) for n in ALL] for k in self.ks])
        self.bonea = np.array([JI[a] for a, b, c in BONES]); self.boneb = np.array([JI[b] for a, b, c in BONES]); self.bonec = np.array([c for a, b, c in BONES])
        self.Lm = np.array([BONECLASS[c][0] for c in CLASSES]); self.Ls = np.array([BONECLASS[c][1] for c in CLASSES])
        self.sacc = self.smooth_sigma()
        self.plant = [(i, JI[n]) for n, iv in PLANTED.items() for i in range(self.nk - 1) for a, b in iv if a <= self.knots[i] and self.knots[i + 1] <= b]
        self.build_obs_arrays(obs)

    def smooth_sigma(self):
        """(nk-2, NJ) sigma of the scaled second difference at each inner knot. Knots closer than 2 frames (dense marks) get sigma * sqrt(2 / spacing), so the
        smoothing per unit time stays what it was at 2-frame spacing; inside WHIP_WINDOW the kicking leg's sigma is multiplied by WHIP."""
        if self.nk < 3: return np.zeros((0, NJ))
        k = self.knots; sp = (k[2:] - k[:-2]) / 2; s = np.tile(self.sigma_acc, (self.nk - 2, 1)) / np.sqrt(np.minimum(1.0, sp / 2.0))[:, None]
        inw = (k[1:-1] >= WHIP_WINDOW[0]) & (k[1:-1] <= WHIP_WINDOW[1])
        for n, f in WHIP.items(): s[inw, JI[n]] *= f
        for n, iv in SWING.items():
            for a, b, f in iv: s[(k[1:-1] >= a) & (k[1:-1] <= b), JI[n]] *= f
        return s

    def build_obs_arrays(self, obs):
        self.groups = {}  # (view, k) -> (joint indices, xy, sigma, keys)
        for (v, k, j), lst in obs.items():
            if (v, k) not in self.cams or k not in self.ks: continue
            for xy, sg in lst: self.groups.setdefault((v, k), []).append((JI[j], np.asarray(xy, float), sg, (v, k, j)))
        self.glist = sorted(self.groups)
        self.gj = [np.array([a[0] for a in self.groups[g]]) for g in self.glist]
        self.gxy = [np.array([a[1] for a in self.groups[g]]) for g in self.glist]
        self.gsg = [np.array([float(a[2]) for a in self.groups[g]]) for g in self.glist]
        self.gW = [np.array([whitener(a[2]) for a in self.groups[g]]) for g in self.glist]
        self.gkeys = [[a[3] for a in self.groups[g]] for g in self.glist]
        self.gk = np.array([real_time(g[0], g[1]) for g in self.glist], float)   # the real time each view frame shows (live clock)
        self.gv = [g[0] for g in self.glist]
        self.n_obs = sum(len(x) for x in self.gj)

    # parameter vector: X (nk, NJ, 3) | L (9) | dt (free views)
    def split(self, x):
        n = self.nk * NJ * 3
        return x[:n].reshape(self.nk, NJ, 3), x[n:n + len(CLASSES)], x[n + len(CLASSES):]

    def pack(self, X, L, dt): return np.concatenate([X.ravel(), L, dt])

    def positions_at(self, X, t):
        """positions (len(t), NJ, 3) at times t: joints through the whole spline, ball through the broken one."""
        if self.nk == 1: return np.repeat(X, len(np.atleast_1d(t)), axis=0)
        Wj = track_weights(t, self.knots); Wb = track_weights(t, self.knots, self.brk)
        P = np.einsum("tk,kjc->tjc", Wj, X)
        P[:, -1] = np.einsum("tk,kc->tc", Wb, X[:, -1]); return P

    def residuals(self, x, detail=False):
        X, L, dt = self.split(x); r = []
        tt = self.gk + np.array([dt[self.dt_index[v]] if v in self.dt_index else 0.0 for v in self.gv]) if len(self.glist) else np.zeros(0)
        if len(self.glist):
            if self.nk == 1: Wj = Wb = np.ones((len(tt), 1))
            else: Wj, Wb = track_weights(tt, self.knots), track_weights(tt, self.knots, self.brk)
            Pj = np.einsum("gk,kjc->gjc", Wj, X[:, :-1]); Pb = np.einsum("gk,kc->gc", Wb, X[:, -1])
        rep = []
        for i, g in enumerate(self.glist):
            P = np.concatenate([Pj[i], Pb[i][None]]); pr = self.cams[g].project(P[self.gj[i]])
            e = np.einsum("nij,nj->ni", self.gW[i], np.nan_to_num(pr - self.gxy[i], nan=1e3)); rep.append(e)
        r.append(np.concatenate(rep).ravel() if rep else np.zeros(0))
        d = np.linalg.norm(X[:, self.bonea] - X[:, self.boneb], axis=2); r.append(((d - L[self.bonec]) / SIG_BONE).ravel())
        r.append(((L - self.Lm) / self.Ls))
        if self.nk >= 3:
            h = self.knots[2:] - self.knots[1:-1]; h0 = self.knots[1:-1] - self.knots[:-2]
            # second derivative at the middle knot (non-uniform spacing), expressed as the second difference of a 4-frame spacing: a * 16
            sd = (X[2:] - X[1:-1] * (1 + h / h0)[:, None, None] + X[:-2] * (h / h0)[:, None, None]) * (32.0 / (h * (h + h0)))[:, None, None]
            sd = sd / self.sacc[:, :, None]
            if self.brk is not None:
                ib = self.ks.index(0)
                if 1 <= ib <= self.nk - 2: sd[ib - 1, -1] = 0.0   # no smoothing across the strike
            r.append(sd.ravel())
        r.append((np.maximum(0.0, self.zmin - X[:, :, 2]) / SIG_Z).ravel())
        if self.plant: r.append(np.concatenate([(X[i + 1, j] - X[i, j]) / (SIG_PLANT * np.sqrt(self.knots[i + 1] - self.knots[i])) for i, j in self.plant]))
        S = X[:, JI["reach_sho"]] - X[:, JI["other_sho"]]; H = X[:, JI["trail_hip"]] - X[:, JI["kick_hip"]]
        c = np.sum(S * H, 1) / (np.linalg.norm(S, axis=1) * np.linalg.norm(H, axis=1) + 1e-9); r.append(np.maximum(0.0, TWIST_MIN - c) / TWIST_SIG)
        if self.brk is not None:
            i0 = self.ks.index(0); a, b, ball = X[i0, JI["kick_ank"]], X[i0, JI["kick_toe"]], X[i0, -1]
            ab = b - a; u = np.clip(((ball - a) @ ab) / (ab @ ab + 1e-9), 0, 1); r.append(np.array([(np.linalg.norm(ball - (a + u * ab)) - BALL_R) / SIG_CONTACT]))
        if self.time: r.append((dt - np.array([DT_PRIOR.get(v, 0.0) for v in self.free_views])) / (DT_PRIOR_SIGMA if DT_PRIOR else DT_SIGMA))
        return np.concatenate(r)

    def sparsity(self):
        """Which parameters each residual depends on (mirrors `residuals`, same order): lets least_squares difference whole groups of columns at once."""
        from scipy.sparse import coo_matrix
        nk = self.nk; n = nk * NJ * 3; nL = len(CLASSES); nd = len(self.free_views); xc = lambda ik, j: [(ik * NJ + j) * 3 + c for c in range(3)]; rows = []
        for i, g in enumerate(self.glist):
            for jj in self.gj[i]:
                cols = [c for ik in range(nk) for c in xc(ik, jj)]
                if g[0] in self.dt_index: cols.append(n + nL + self.dt_index[g[0]])
                rows += [cols, cols]
        for ik in range(nk):
            for b in range(len(self.bonea)): rows.append(xc(ik, self.bonea[b]) + xc(ik, self.boneb[b]) + [n + self.bonec[b]])
        for c in range(nL): rows.append([n + c])
        if nk >= 3:
            for i in range(nk - 2):
                for j in range(NJ):
                    for c in range(3): rows.append([(ik * NJ + j) * 3 + c for ik in (i, i + 1, i + 2)])
        for ik in range(nk):
            for j in range(NJ): rows.append([(ik * NJ + j) * 3 + 2])
        for i, j in self.plant:
            for c in range(3): rows.append([(i * NJ + j) * 3 + c, ((i + 1) * NJ + j) * 3 + c])
        for ik in range(nk): rows.append([c for n in ("reach_sho", "other_sho", "trail_hip", "kick_hip") for c in xc(ik, JI[n])])
        if self.brk is not None:
            i0 = self.ks.index(0); rows.append(xc(i0, JI["kick_ank"]) + xc(i0, JI["kick_toe"]) + xc(i0, NJ - 1))
        for i in range(nd): rows.append([n + nL + i])
        r_ = [r for r, cols in enumerate(rows) for _ in cols]; c_ = [c for cols in rows for c in cols]
        return coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(rows), n + nL + nd)).tocsr()

    def init(self):
        X = np.full((self.nk, NJ, 3), np.nan)
        for ik, k in enumerate(self.ks):
            for jn in ALL:
                items = [(self.cams[(v, kk)], np.asarray(xy, float), sg) for (v, kk, j), lst in self.obs.items() if kk == k and j == jn and (v, kk) in self.cams for xy, sg in lst]
                if len(items) >= 2: X[ik, JI[jn]] = ray_point(items)
        for ik, k in enumerate(self.ks):  # single-view and unobserved joints
            have = X[ik][~np.isnan(X[ik]).any(1)]
            for jn in ALL:
                if not np.isnan(X[ik, JI[jn]]).any(): continue
                items = [(self.cams[(v, kk)], np.asarray(xy, float), sg) for (v, kk, j), lst in self.obs.items() if kk == k and j == jn and (v, kk) in self.cams for xy, sg in lst]
                if items and len(have):
                    cam, xy, _ = items[0]; d = cam.rays(xy[None])[0]; c = have.mean(0)
                    X[ik, JI[jn]] = cam.position + d * max(float((c - cam.position) @ d), 1.0)
        # a joint seen in one view only is placed on its ray at the body's depth; if that lands far from the body (a ray nearly through the camera, a
        # wrong man), start it instead from the same joint at the nearest frame where it sits with the body (else the body centre), so the fit can move it
        far = np.zeros((self.nk, NJ), bool); cen = np.full((self.nk, 3), np.nan)
        for ik in range(self.nk):
            ok = ~np.isnan(X[ik]).any(1)
            if ok.sum() >= 3: cen[ik] = np.median(X[ik, ok], 0); far[ik] = ok & (np.linalg.norm(X[ik] - cen[ik], axis=1) > 2.5)
        for ik, jj in zip(*np.nonzero(far)):
            good = [i2 for i2 in sorted(range(self.nk), key=lambda i2: abs(i2 - ik)) if not far[i2, jj] and not np.isnan(X[i2, jj]).any() and not np.isnan(cen[i2]).any()]
            X[ik, jj] = (X[good[0], jj] - cen[good[0]] + cen[ik]) if good else cen[ik]
        allx = X[~np.isnan(X).any(2)]
        c = allx.mean(0) if len(allx) else np.array([10.0, 0.0, 1.0])
        for ik in range(self.nk):
            for jn in ALL:
                if np.isnan(X[ik, JI[jn]]).any():
                    near = [X[i2, JI[jn]] for i2 in sorted(range(self.nk), key=lambda i2: abs(i2 - ik)) if not np.isnan(X[i2, JI[jn]]).any()]
                    X[ik, JI[jn]] = near[0] if near else c
        return self.pack(X, self.Lm.copy(), np.zeros(len(self.free_views)))


def ray_point(items, tries=True):
    """Robust ray intersection: best pair by inliers, then least squares over the inliers. items [(cam, xy, sigma)]."""
    rays = [(c.position, c.rays(xy[None])[0], c, xy, sg) for c, xy, sg in items]
    def lsq(sel):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for o, d, *_ in sel: M = np.eye(3) - np.outer(d, d); A += M; b += M @ o
        return np.linalg.lstsq(A, b, rcond=None)[0]
    import itertools
    best, bs = None, None
    for a, b in itertools.combinations(range(len(rays)), 2):
        p = lsq([rays[a], rays[b]]); inl, err = [], 0.0
        for i, (o, d, c, xy, sg) in enumerate(rays):
            e = np.linalg.norm(c.project(p[None])[0] - xy) / sg
            if np.isfinite(e) and e < 5: inl.append(i); err += e
        sc = (len(inl), -err)
        if bs is None or sc > bs: best, bs = inl, sc
    if not best or len(best) < 2: return lsq(rays)
    return lsq([rays[i] for i in best])


def solve(prob, x0=None, max_nfev=60, verbose=0, return_jac=False):
    x0 = prob.init() if x0 is None else x0
    nfree = len(prob.free_views); lo = np.full(len(x0), -np.inf); hi = np.full(len(x0), np.inf)
    if nfree: lo[-nfree:], hi[-nfree:] = -DT_MAX, DT_MAX
    S = prob.sparsity(); assert S.shape[0] == len(prob.residuals(x0)), "sparsity pattern out of step with the residuals"
    fit = least_squares(prob.residuals, x0, bounds=(lo, hi), loss="soft_l1", f_scale=F_SCALE, x_scale="jac", max_nfev=max_nfev, verbose=verbose, jac_sparsity=S, tr_solver="lsmr")
    return (fit.x, fit.jac) if return_jac else fit.x


def reject_loop(prob, rounds=2, max_nfev=60):
    x = solve(prob, max_nfev=max_nfev); rejected = []
    for _ in range(rounds):
        X, L, dt = prob.split(x); bad = []
        tt = prob.gk + np.array([dt[prob.dt_index[v]] if v in prob.dt_index else 0.0 for v in prob.gv])
        for i, g in enumerate(prob.glist):
            P = prob.positions_at(X, [tt[i]])[0]; e = np.linalg.norm(np.einsum("nij,nj->ni", prob.gW[i], np.nan_to_num(prob.cams[g].project(P[prob.gj[i]]) - prob.gxy[i], nan=1e3)), axis=1)
            for kk, ee, ref in zip(prob.gkeys[i], e, prob.gxy[i]):
                if ee > REJECT: bad.append((kk, float(ee), float(ee * prob.gsg[i][list(prob.gkeys[i]).index(kk)])))
        if not bad: break
        # remove the single observation that was rejected (identified by key and position in the group)
        removed = []
        for i, g in enumerate(prob.glist):
            P = prob.positions_at(X, [tt[i]])[0]; e = np.linalg.norm(np.einsum("nij,nj->ni", prob.gW[i], np.nan_to_num(prob.cams[g].project(P[prob.gj[i]]) - prob.gxy[i], nan=1e3)), axis=1)
            for kk, ee, xy in zip(prob.gkeys[i], e, prob.gxy[i]):
                if ee > REJECT: removed.append((kk, xy, float(ee), float(ee * prob.gsg[i][prob.gkeys[i].index(kk)])))
        newobs = {k2: list(v2) for k2, v2 in prob.obs.items()}
        for kk, xy, ee, px in removed:
            newobs[kk] = [(a, s) for a, s in newobs[kk] if not np.allclose(a, xy)]
            if not newobs[kk]: del newobs[kk]
            rejected.append(dict(view=kk[0], offset=kk[1], joint=kk[2], residual_sigma=round(ee, 1), residual_px=round(px, 1)))
        prob = Problem(newobs, prob.cams, prob.ks, prob.time)
        x = solve(prob, x0=x if len(x) == len(prob.init()) else None, max_nfev=max_nfev)
    return prob, x, rejected


# =============================================================== result
def evaluate(prob, x, frames):
    """positions, velocities (m/s), accelerations (m/s^2) at the given frame offsets. Ball: broken spline."""
    X, L, dt = prob.split(x); h = 1.0 / FPS; out = {}
    if prob.nk == 1:
        P = np.repeat(X, len(frames), 0); return P, np.zeros_like(P), np.zeros_like(P)
    res = []
    for nu in (0, 1, 2):
        Wj = track_weights(frames, prob.knots, None, nu); Wb = track_weights(frames, prob.knots, prob.brk, nu)
        P = np.einsum("tk,kjc->tjc", Wj, X); P[:, -1] = np.einsum("tk,kc->tc", Wb, X[:, -1]); res.append(P / h ** nu)
    return res


def status_table(prob, x, obs_final):
    """per marked frame and joint: 'seen' / 'estimated' / None."""
    st = {}
    nv = {}
    for (v, k, j), lst in obs_final.items():
        if (v, k) in prob.cams and lst: nv.setdefault((k, j), set()).add(v)
    for ik, k in enumerate(prob.ks):
        for j in ALL:
            n = len(nv.get((k, j), ()))
            st[(k, j)] = "seen" if n >= 2 else "estimated" if n == 1 else None
    for ik, k in enumerate(prob.ks):
        for j in ALL:
            if st[(k, j)] is None and 0 < ik < prob.nk - 1 and st[(prob.ks[ik - 1], j)] and st[(prob.ks[ik + 1], j)]: st[(k, j)] = "estimated"
    for ik, k in enumerate(prob.ks):   # knots with no mark for this joint (e.g. frames marked only for the kicking leg): bridged by observed knots on both sides
        for j in ALL:
            if st[(k, j)] is None:
                lo = [kk for kk in prob.ks[:ik] if (kk, j) in nv]; hi = [kk for kk in prob.ks[ik + 1:] if (kk, j) in nv]
                if lo and hi: st[(k, j)] = "estimated"
    return st


def calibration():
    return json.load(open(CAL_FILE)) if CAL_FILE.exists() else {"inflate": {"fast": {"speed": 1.0, "accel": 1.0}, "slow": {"speed": 1.0, "accel": 1.0}}, "no_accel": [], "calibrated": False}


PLANT_ANKLE_Z, PLANT_TOE_Z, PLANT_SPEED, MIN_PLANT_FRAMES = 0.15, 0.12, 1.5, 4.0   # a foot is "planted": ankle and toe at ground height and still (m, m, m/s, frames)
GRID = 0.25                                                                       # frames, resolution of the take-off search


def planted_mask(Pg, step=GRID):
    """True where at least one foot is planted: ankle and toe at ground height and still. 'Still' is judged over +-4 frames (displacement of the ankle between
    t-4 and t+4 below 8/60 s * PLANT_SPEED), so that the few-centimetre noise of marks 4 frames apart does not read as movement."""
    h = int(round(4 / step)); n = len(Pg); pl = np.zeros(n, bool)
    for leg in ("kick", "trail"):
        a, t = JI[f"{leg}_ank"], JI[f"{leg}_toe"]
        lo, hi = np.clip(np.arange(n) - h, 0, n - 1), np.clip(np.arange(n) + h, 0, n - 1)
        span = np.maximum(hi - lo, 1) * step / FPS
        pl |= (Pg[:, a, 2] < PLANT_ANKLE_Z) & (Pg[:, t, 2] < PLANT_TOE_Z) & (np.linalg.norm(Pg[hi, a] - Pg[lo, a], axis=1) / span < PLANT_SPEED)
    return pl


def last_planted(pl, step=GRID):
    """Index of the last moment (before contact) at which a foot is planted, i.e. take-off; None if never planted for at least MIN_PLANT_FRAMES, or still planted at the
    end of the window. Earlier gaps (steps of the run-up) do not matter: only the last planted moment counts."""
    idx = np.flatnonzero(pl)
    if len(idx) * step < MIN_PLANT_FRAMES or idx[-1] >= len(pl) - 1: return None
    return int(idx[-1])


def hip_mid(P):
    return (P[..., JI["kick_hip"], :] + P[..., JI["trail_hip"], :]) / 2


def derived(prob, x, frames):
    """Hip midpoint motion at the integer frames, and the take-off estimate. No flight is assumed anywhere in the fit: take-off is read off the fitted curve
    as the last moment before contact at which at least one foot is planted (ankle and toe at ground height, still). None if not found."""
    P, V, A = evaluate(prob, x, frames); hm, hv = hip_mid(P), hip_mid(V)
    body = dict(xyz=hm, speed=np.linalg.norm(hv, axis=1), up=hv[:, 2], height=hm[:, 2])
    if prob.nk < 4: return body, None
    g = np.arange(prob.ks[0], min(0, prob.ks[-1]) + 1e-9, GRID); Pg, Vg, _ = evaluate(prob, x, g); hvg = hip_mid(Vg)
    i = last_planted(planted_mask(Pg))
    if i is None: return body, None
    return body, dict(offset=float(g[i]), speed=float(np.linalg.norm(hvg[i])), up_speed=float(hvg[i, 2]), height=float(hip_mid(Pg)[i, 2]))


# =============================================================== first visible sign of the jump
COMMIT_THR = dict(lift=0.10, lean=10.0, hip=0.08, arm=0.20, drop=0.08, turn=30.0)   # m, degrees, m, m, m, degrees: departure from the baseline needed for each sign
COMMIT_SUSTAIN, COMMIT_SUPPORT, COMMIT_WINDOW, COMMIT_BASE = 4.0, 2, 8.0, 6.0   # frames a departure must last; signs needed; max spread of supporting signs; first 6 frames set the way he faces
# His normal movement: everything he does from the start of the fit until NORMAL_END (waiting for the cross, the quick step at about -70..-60, small shifts).
# A sign must leave the median of that stretch by more than the largest deviation seen in it (as well as its threshold and 2 sd), and only counts after it.
NORMAL_END = -45.0
SIGN_NAMES = dict(lift="trailing-leg lift (ankle height)", lean="backward lean of the torso", hip="hip rise (hip midpoint height)", arm="arm swing (wrists relative to the neck)",
                  drop="hips start to drop (hip midpoint height falls)", turn="starts to turn his back to goal (hips rotate away from the goal)",
                  step="last change of running direction (hip midpoint heading), towards where he meets the ball",
                  quick_step="quick step: the kicking (right) boot steps back and across to his left while the other (left) boot stays planted (part of his normal movement, not counted as a sign of the jump)")
GOAL_XY = np.array([0.0, 0.0])   # centre of the goal line (pitch coordinates of the cameras)
COMMIT_PERSIST = dict(drop=False)  # the drop is followed by the rise of the jump, so it need not persist up to contact
STEP_TURN, STEP_SPEED, STEP_BEFORE = 45.0, 0.6, -12.0   # degrees of heading change within 4 frames, m/s minimum hip speed, only before this frame


def commit_signals(Pg):
    """Four signals over a grid of positions Pg (n, NJ, 3): trailing ankle height, torso lean from vertical (degrees), hip-midpoint height, wrist distance from the neck."""
    hm = hip_mid(Pg); d = Pg[:, JI["neck"]] - hm; lean = np.degrees(np.arccos(np.clip(d[:, 2] / (np.linalg.norm(d, axis=1) + 1e-9), -1, 1)))
    arm = np.linalg.norm(Pg[:, JI["reach_wri"]] - Pg[:, JI["neck"]], axis=1) + np.linalg.norm(Pg[:, JI["other_wri"]] - Pg[:, JI["neck"]], axis=1)
    n0 = max(1, int(COMMIT_BASE / GRID)); hl = Pg[:, JI["kick_hip"], :2] - Pg[:, JI["trail_hip"], :2]; f = np.stack([-hl[:, 1], hl[:, 0]], 1)
    toes = sum(Pg[:n0, JI[f"{l}_toe"], :2] - Pg[:n0, JI[f"{l}_ank"], :2] for l in ("kick", "trail"))
    if np.sum(f[:n0] * toes) < 0: f = -f   # the hip-line normal that points the way his feet point at the start = the way he faces
    gd = GOAL_XY[None] - hm[:, :2]; cosang = np.sum(f * gd, 1) / (np.linalg.norm(f, axis=1) * np.linalg.norm(gd, axis=1) + 1e-9)
    turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))   # 0 = facing the goal, 180 = back to goal
    return dict(lift=Pg[:, JI["trail_ank"], 2], lean=lean, hip=hm[:, 2], arm=arm, drop=hm[:, 2], turn=turn)


COMMIT_DIR = dict(lift=1, lean=1, hip=1, arm=0, drop=-1, turn=1)   # +1: only a rise counts (a dip while loading does not), -1: only a fall, 0: any change


def last_step(Pg, g):
    """Last moment before STEP_BEFORE at which the hip midpoint's ground heading turns by more than STEP_TURN degrees within 4 frames while moving faster
    than STEP_SPEED: his last change of running direction. None if there is none."""
    hm = hip_mid(Pg)[:, :2]; v = np.gradient(hm, g, axis=0) * FPS; sp = np.linalg.norm(v, axis=1); hd = np.unwrap(np.arctan2(v[:, 1], v[:, 0])); h = int(round(4 / GRID)); last = None
    for i in range(len(g) - h):
        if g[i + h] > STEP_BEFORE: break
        if sp[i] > STEP_SPEED and sp[i + h] > STEP_SPEED and abs(np.degrees(hd[i + h] - hd[i])) > STEP_TURN: last = float(g[i + h // 2])
    return last


QUICK_WIN, QUICK_FRAC, QUICK_MIN = (-76.0, -56.0), 0.5, 1.5   # frames searched for the peak (the step seen at about -70..-60; the trailing boot steps again at about -53..-44, not this); the step = the stretch around the peak above half the peak speed; m/s


def quick_step(Pg, g):
    """The quick step before the jump: for each boot, the fastest moment of its ankle over the ground inside QUICK_WIN, and the unbroken stretch around it
    where the ankle moves faster than half that peak speed (and faster than QUICK_MIN). The boot that travels furthest in its stretch is the one that steps.
    Returns dict(start, end, peak speed m/s, distance m, boot) or None."""
    best = None
    for leg in ("kick", "trail"):
        a = Pg[:, JI[f"{leg}_ank"], :2]; v = np.linalg.norm(np.gradient(a, g, axis=0), axis=1) * FPS
        inw = np.flatnonzero((g >= QUICK_WIN[0]) & (g <= QUICK_WIN[1]))
        if not len(inw): continue
        ip = inw[np.argmax(v[inw])]; thr = max(QUICK_MIN, QUICK_FRAC * v[ip])
        if v[ip] <= thr: continue
        i0 = ip; i1 = ip
        while i0 > 0 and v[i0 - 1] > thr: i0 -= 1
        while i1 < len(g) - 1 and v[i1 + 1] > thr: i1 += 1
        dist = float(np.linalg.norm(a[i1] - a[i0]))
        if best is None or dist > best["distance"]: best = dict(start=float(g[i0]), end=float(g[i1]), peak=float(v[ip]), distance=dist, boot=leg)
    return best


def first_departure(sig, g, thr, sd=None, scale=1.0, sustain=COMMIT_SUSTAIN, direction=0, persist=True):
    """Earliest time after his normal movement (g <= NORMAL_END) from which the signal stays away from that stretch's median by more than max(threshold, 2 sd,
    largest deviation within the stretch) for `sustain` frames and never falls back below half of that afterwards (up to contact). None if there is no such time."""
    nm = g <= max(NORMAL_END, g[0] + COMMIT_BASE); base = np.median(sig[nm]); dev = (np.abs(sig - base) if direction == 0 else np.maximum(direction * (sig - base), 0))
    need = np.maximum(thr * scale, 2 * sd) if sd is not None else np.full(len(sig), thr * scale); need = np.maximum(need, dev[nm].max()); ok = dev > need; hold = max(1, int(sustain / GRID))
    for i in range(len(g) - hold):
        if nm[i]: continue
        if ok[i:i + hold].all() and (not persist or (dev[i:] > 0.5 * need[i:]).all()): return float(g[i])
    return None


def commit_from(base_sig, g, sample_sigs=None, scale=1.0, sustain=COMMIT_SUSTAIN):
    """The first visible sign of the jump: the earliest sign that is backed by another sign within COMMIT_WINDOW frames. Returns (offset, {sign: offset}) or (None, signs)."""
    sd = {k: (np.std([s[k] for s in sample_sigs], axis=0) if sample_sigs else None) for k in base_sig}
    signs = {k: first_departure(base_sig[k], g, COMMIT_THR[k], sd[k], scale, sustain, COMMIT_DIR[k], COMMIT_PERSIST.get(k, True)) for k in base_sig}; found = sorted(v for v in signs.values() if v is not None)
    for v in found:
        if sum(1 for w in found if v <= w <= v + COMMIT_WINDOW) >= COMMIT_SUPPORT: return v, signs
    return None, signs


def commit_estimate(prob, x, sampler=None, draws=60, sens=True):
    """Commit offset from the fitted curve, its sd and per-sign sds from posterior draws, and how much it moves when thresholds change. Never 'the moment he decided'.
    Each sign is first checked on its own; only signs the data supports (found in at least half of the posterior draws, sd at most 6 frames) take part."""
    g = np.arange(prob.ks[0], min(0, prob.ks[-1]) + 1e-9, GRID); base = commit_signals(evaluate(prob, x, g)[0])
    samples = [commit_signals(evaluate(prob, xs, g)[0]) for xs in sampler(draws)] if sampler is not None else None
    _, raw_signs = commit_from(base, g, samples); res = dict(signs=[], all_signs={}, what="first visible sign of the jump (not the moment he decided)")
    keep = []
    for k, v in raw_signs.items():
        if v is None: res["all_signs"][k] = None; continue
        ds = [first_departure(sm[k], g, COMMIT_THR[k], np.std([s[k] for s in samples], axis=0), 1.0, COMMIT_SUSTAIN, COMMIT_DIR[k], COMMIT_PERSIST.get(k, True)) for sm in samples] if samples else []; ds = [d for d in ds if d is not None]
        sd = float(np.std(ds)) if len(ds) > 2 else None; res["all_signs"][k] = dict(offset=v, found_in=len(ds), draws=len(samples or []), sd=sd)
        if samples and (len(ds) < 0.5 * len(samples) or sd is None or sd > 6.0): continue   # not supported by the data
        keep.append(k); res["signs"].append(dict(name=SIGN_NAMES[k], key=k, offset=v, offset_sd=sd))
    sub = lambda d: {k: d[k] for k in keep}
    off, _ = commit_from(sub(base), g, [sub(sm) for sm in samples] if samples else None)
    if off is None: return None
    res["offset"] = off
    dets = [commit_from(sub(sm), g, [sub(s2) for s2 in samples])[0] for sm in samples] if samples else []; dets = [d for d in dets if d is not None]
    res["offset_sd"] = float(np.std(dets)) if len(dets) >= 0.5 * len(samples or [0]) and len(dets) > 2 else None
    st = last_step(evaluate(prob, x, g)[0], g)
    if st is not None and samples is not None:
        ss = [last_step(evaluate(prob, xs, g)[0], g) for xs in sampler(min(draws, 30))]; ss = [a for a in ss if a is not None]
        res["all_signs"]["step"] = dict(offset=st, found_in=len(ss), draws=min(draws, 30), sd=(float(np.std(ss)) if len(ss) > 2 else None))
        if len(ss) >= 15 and np.std(ss) <= 6.0: res["signs"].append(dict(name=SIGN_NAMES["step"], key="step", offset=st, offset_sd=float(np.std(ss))))
    qs = quick_step(evaluate(prob, x, g)[0], g)
    if qs is not None and samples is not None:
        qd = [quick_step(evaluate(prob, xs, g)[0], g) for xs in sampler(min(draws, 30))]; qd = [q for q in qd if q is not None and q["boot"] == qs["boot"]]
        sd0 = float(np.std([q["start"] for q in qd])) if len(qd) > 2 else None; sd1 = float(np.std([q["end"] for q in qd])) if len(qd) > 2 else None
        res["all_signs"]["quick_step"] = dict(offset=qs["start"], end=qs["end"], boot=qs["boot"], peak_speed=qs["peak"], distance=qs["distance"], found_in=len(qd), draws=min(draws, 30), sd=sd0, end_sd=sd1)
        if len(qd) >= 15 and sd0 is not None and sd0 <= 3.0 and sd1 <= 3.0 and qs["distance"] >= 0.2:   # holds up: most draws find it with the same boot, timing within 3 frames, at least 20 cm
            res["signs"].append(dict(name=SIGN_NAMES["quick_step"], key="quick_step", offset=qs["start"], offset_sd=sd0, end=qs["end"], end_sd=sd1, separate=True))
    res["signs"].sort(key=lambda d: d["offset"]); res["baseline_frames"] = [float(g[0]), float(max(NORMAL_END, g[0] + COMMIT_BASE))]
    if sens:
        sb = sub(base); ssm = [sub(sm) for sm in samples] if samples else None
        grid = {f"thresholds x{sc}": commit_from(sb, g, ssm, scale=sc)[0] for sc in (0.5, 0.75, 1.0, 1.5, 2.0)}; grid.update({f"sustain {su} frames": commit_from(sb, g, ssm, sustain=su)[0] for su in (2.0, 4.0, 6.0)})
        v = [a for a in grid.values() if a is not None]; res["sensitivity"] = dict(results=grid, range_frames=(float(max(v) - min(v)) if v else None))
    return res


def gravity_check(prob, x, takeoff):
    """Sanity only: hip midpoint height from take-off to contact against ballistic flight. Reports the effective g from a parabola fitted to the fitted
    curve, and the rms gap to the ballistic curve through the take-off state with g = 9.81. He rotates and pushes with the planted foot, so a gap is expected."""
    if takeoff is None or takeoff["offset"] >= -2: return None
    t = np.arange(takeoff["offset"], 0 + 1e-9, 0.5); P, V, _ = evaluate(prob, x, t); z = hip_mid(P)[:, 2]; tau = (t - t[0]) / FPS
    c = np.polyfit(tau, z, 2); ball = takeoff["height"] + takeoff["up_speed"] * tau - 0.5 * 9.81 * tau ** 2
    return dict(g_effective=float(-2 * c[0]), g_ballistic=9.81, rms_gap_cm_to_ballistic=float(np.sqrt(np.mean((z - ball) ** 2)) * 100), window_frames=[float(t[0]), 0.0])


def posterior_sampler(jac, x, seed=0):
    """Gaussian (linearised) posterior of the parameters: covariance = pinv(J^T J), residuals are in sigma units."""
    JtJ = (jac.T @ jac).toarray(); cov = np.linalg.pinv(JtJ, rcond=1e-9, hermitian=True); w, V = np.linalg.eigh((cov + cov.T) / 2); w = np.clip(w, 0, None)
    rng = np.random.default_rng(seed); A = V * np.sqrt(w)
    return lambda n: x[None, :] + (A @ rng.standard_normal((len(x), n))).T


def stats_of(prob, x, frames):
    P, V, Ac = evaluate(prob, x, frames); b, t = derived(prob, x, frames)
    return np.linalg.norm(V, axis=2), np.linalg.norm(Ac, axis=2), np.stack([b["speed"], b["up"], b["height"]], 1), t


def monte_carlo(prob, x, jac, draws, frames, seed=0, refits=4):
    """sds of speed, acceleration, hip-midpoint motion and take-off. Cheap: draws from the linearised posterior. Checked against a few real refits
    (marks perturbed by their sigmas, warm start): where the refits spread more than the linearisation says, the sds are scaled up by that ratio."""
    sample = posterior_sampler(jac, x, seed); S, A, B, T, PP = [], [], [], [], []
    for xs in sample(draws):
        s_, a_, b_, t_ = stats_of(prob, xs, frames); S.append(s_); A.append(a_); B.append(b_); T.append(t_); PP.append(evaluate(prob, xs, frames)[0])
    S, A, B = np.array(S), np.array(A), np.array(B); ratio = {}; rng = np.random.default_rng(seed + 1); RS, RA, RB, RT = [], [], [], []
    for d in range(refits):
        o2 = {key: [(perturb(rng, xy, sg), sg) for xy, sg in lst] for key, lst in prob.obs.items()}
        p2 = Problem(o2, prob.cams, prob.ks, prob.time)
        try: xd = solve(p2, x0=x.copy(), max_nfev=8)
        except Exception: continue
        s_, a_, b_, t_ = stats_of(p2, xd, frames); RS.append(s_); RA.append(a_); RB.append(b_); RT.append(t_)
    scale = dict(speed=1.0, accel=1.0, body=1.0, refits=len(RS))
    if len(RS) >= 3:
        for name, lin, ref in (("speed", S, np.array(RS)), ("accel", A, np.array(RA)), ("body", B, np.array(RB))):
            sl, sr = lin.std(0).ravel(), ref.std(0).ravel(); m = sl > 1e-9
            scale[name] = float(max(1.0, np.median(sr[m] / sl[m]))) if m.any() else 1.0
    PP = np.array(PP); psd = np.sqrt(((PP - PP.mean(0)) ** 2).sum(-1).mean(0)) * scale["body"]   # (frames, NJ) 3D position sd (m, root of summed variances)
    return S, A, B, T, scale, psd


def build(obs, cams, ks, draws, time_offsets=True, rounds=2, seed=0, rejected_votes=None, cam_dropped=(), verbose=True):
    t0 = time.time(); prob = Problem(obs, cams, ks, time_offsets)
    prob, x, rejected = reject_loop(prob, rounds, max_nfev=MAX_NFEV)
    x, jac = solve(prob, x0=x, max_nfev=3, return_jac=True)
    X, L, dt = prob.split(x); frames = np.arange(min(min(prob.ks), min(OFFSETS)), max(max(prob.ks), max(OFFSETS)) + 1)
    P, V, Ac = evaluate(prob, x, frames); st = status_table(prob, x, prob.obs)
    body, takeoff = derived(prob, x, frames); grav = gravity_check(prob, x, takeoff); commit = None
    if verbose: print(f"fit done in {time.time() - t0:.0f}s; bone lengths {dict(zip(CLASSES, np.round(L, 3)))}; time offsets {dict(zip(prob.free_views, np.round(dt, 2)))}")
    sdS = sdA = sdB = None; takeoff_sd = None; mcs = None; psd = None
    if draws:
        S, A, B, T, mcs, psd = monte_carlo(prob, x, jac, draws, frames, seed)
        commit = commit_estimate(prob, x, posterior_sampler(jac, x, seed + 7), draws)
        sdS, sdA, sdB = S.std(0) * mcs["speed"], A.std(0) * mcs["accel"], B.std(0) * mcs["body"]
        ok = [t for t in T if t is not None]
        if takeoff is not None and len(ok) >= max(3, 0.5 * len(T)):
            takeoff_sd = {k: float(np.std([t[k] for t in ok])) * mcs["body"] for k in ("offset", "speed", "up_speed")}
        if verbose: print(f"motion sd from {len(S)} refits, {time.time() - t0:.0f}s")
    return dict(commit=commit, mc_scale=(mcs if draws else None), prob=prob, x=x, P=P, V=V, A=Ac, sdS=sdS, sdA=sdA, body=body, sdB=sdB, psd=psd, takeoff=takeoff, takeoff_sd=takeoff_sd, gravity=grav, status=st, rejected=rejected, L=L, dt=dict(zip(prob.free_views, dt.tolist())),
                votes_dropped=rejected_votes or [], cam_dropped=list(cam_dropped), frames=frames)


def load_ball_track():
    """experiments/ball/ball_track/ball.json (another agent's real ball track), if it exists. Accepts a list or {frames|track|ball: [...]} whose entries are {offset, xyz|position|pos} or
    [offset, x, y, z]. Returns ({offset: [x, y, z]}, events or None)."""
    f = ROOT / "experiments/ball/ball_track/ball.json"
    if not f.exists(): return None, None
    d = json.load(open(f)); lst = d if isinstance(d, list) else next((d[k] for k in ("frames", "track", "ball", "samples") if isinstance(d.get(k), list)), [])
    tr = {}
    for e in lst:
        try:
            if isinstance(e, dict):
                o = e.get("offset", e.get("f", e.get("frame"))); p = next((e[k] for k in ("xyz", "position", "pos", "ball") if isinstance(e.get(k), list)), None)
            else: o, p = e[0], e[1:4]
            if o is not None and p is not None and len(p) == 3 and all(x is not None for x in p): tr[int(round(float(o)))] = [float(x) for x in p]
        except Exception: continue
    return (tr or None), (d.get("events") if isinstance(d, dict) else None)


def output(res, cams_json, ball_track=None, ball_events=None):
    prob = res["prob"]; ks = prob.ks; frames = res["frames"]; cal = calibration(); st = res["status"]
    out = {"fps": 60, "units": "m", "note": "approximate reconstruction", "bones": sorted({tuple(sorted((a, b))) for a, b, _ in BONES}),
           "frames": [], "cameras": cams_json}
    out["bones"] = [list(b) for b in out["bones"]]
    for fi, f in enumerate(frames):
        f = int(f); knot = f in ks; key = f in res.get("key_frames", ks); joints = {}; motion = {}
        for j in JOINTS:
            ji = JI[j]
            if knot: s = st[(f, j)]
            else:
                lo = max([k for k in ks if k < f], default=None); hi = min([k for k in ks if k > f], default=None)
                s = "estimated" if lo is not None and hi is not None and st[(lo, j)] and st[(hi, j)] else None
            if s is None: joints[j] = None; continue
            p = res["P"][fi, ji].copy(); p[2] = max(p[2], zmin_at(j, f))
            joints[j] = {"xyz": [round(float(a), 4) for a in p], "status": s}
            if res.get("psd") is not None: joints[j]["sd"] = round(float(res["psd"][fi, ji]) * SAFETY, 3)   # 3D position sd (m), with the same safety factor as the motion sds
            motion[j] = motion_entry(res, fi, ji, j, cal, f)
        ball = None
        if knot: sb = st[(f, "ball")]
        else:
            lo = max([k for k in ks if k < f], default=None); hi = min([k for k in ks if k > f], default=None)
            sb = "estimated" if lo is not None and hi is not None and st[(lo, "ball")] and st[(hi, "ball")] else None
        if ball_track is not None:   # the real ball track replaces the ball fitted from marks
            ball = ball_track.get(f); sb = "seen" if ball is not None else None
        elif sb and knot:            # no ball track yet: the ball only at the marked frames
            p = res["P"][fi, -1]; ball = [round(float(a), 4) for a in p]; motion["ball"] = motion_entry(res, fi, JI["ball"], "ball", cal, f)
        else: sb = None
        out["frames"].append({"offset": f, "t": round(f / FPS, 5), "key": key, "joints": joints, "ball": ball, "ball_status": sb, "motion": {k: v for k, v in motion.items() if v},
                              "body": body_entry(res, fi, joints, cal)})
    if ball_track is not None:   # extend the timeline to the end of the ball track; no body marks there, so body joints are null (nothing frozen or invented)
        have = {fr["offset"] for fr in out["frames"]}
        for f in sorted(set(ball_track) - have):
            out["frames"].append({"offset": f, "t": round(f / FPS, 5), "key": False, "joints": {j: None for j in JOINTS}, "ball": ball_track[f], "ball_status": "seen", "motion": {}, "body": None})
        out["frames"].sort(key=lambda fr: fr["offset"])
        if ball_events: out["ball_events"] = ball_events
    steady_status(out["frames"])
    tk = res["takeoff"]; tsd = res["takeoff_sd"]
    out["takeoff"] = None if tk is None or tsd is None else {"offset": round(tk["offset"], 2), "offset_sd": round(tsd["offset"] * SAFETY, 2), "speed": round(tk["speed"], 2), "speed_sd": round(tsd["speed"] * SAFETY, 2),
                                                           "up_speed": round(tk["up_speed"], 2), "up_speed_sd": round(tsd["up_speed"] * SAFETY, 2),
                                                           "how": "last moment before contact at which at least one foot is planted (ankle < 15 cm, toe < 12 cm, ankle moves < 1.5 m/s on average over +-4 frames); speeds are the hip midpoint's"}
    cm = res["commit"]
    out["commit"] = None if cm is None else {"offset": round(cm["offset"], 2), "offset_sd": None if cm["offset_sd"] is None else round(cm["offset_sd"] * SAFETY, 2), "what": cm["what"],
                                             "signs": [dict({"name": sg["name"], "key": sg["key"], "offset": round(sg["offset"], 2), "offset_sd": None if sg["offset_sd"] is None else round(sg["offset_sd"] * SAFETY, 2)},
                                                            **({"end": round(sg["end"], 2), "end_sd": round(sg["end_sd"] * SAFETY, 2), "separate": True} if sg.get("separate") else {})) for sg in cm["signs"]],
                                             "baseline_frames": cm.get("baseline_frames"),
                                             "how": "earliest sustained departure from his normal movement (the fit's start to frame -45: waiting for the cross and the quick step; a sign must exceed the largest deviation seen there, its threshold and 2 sd) in trailing-leg lift, backward lean, hip rise, arm swing, hip drop or turn away from goal, backed by a second sign within 8 frames. The last change of running direction and the quick step (marked separate) are listed but do not count. Visible signs only, not the moment he decided; a sign is listed only when most posterior draws find it and its sd is at most 6 frames"}
    out["body_note"] = "body = hip midpoint, a stand-in for the centre of mass (not the true centre of mass)"
    return out


STEADY_FILL, STEADY_DROP = 8, 3   # frames


def steady_status(frames, fill=STEADY_FILL, drop=STEADY_DROP):
    """'estimated' means hidden from the cameras for a sustained stretch, not 'this frame was not marked': a joint seen on both sides of a gap of at most
    `fill` frames counts as seen through it, and a lone 'seen' blip of at most `drop` frames inside an estimated stretch counts as estimated (same rule as
    scene/build.py steady_status, so limbs do not flicker between solid and pale in playback)."""
    frames = sorted(frames, key=lambda f: f["offset"]); names = {n for f in frames for n in (f.get("joints") or {})}
    for n in names:
        js = [f["joints"].get(n) for f in frames]; idx = [i for i, j in enumerate(js) if j]
        for want, limit in (("estimated", fill), ("seen", drop)):
            i = 0
            while i < len(idx):
                k = i
                while k < len(idx) and js[idx[k]].get("status") == want: k += 1
                if k > i:
                    if i > 0 and k < len(idx) and (k - i) <= limit:
                        for q in idx[i:k]: js[q]["status"] = "seen" if want == "estimated" else "estimated"
                    i = k
                else: i += 1


def body_entry(res, fi, joints, cal):
    if res["prob"].nk < 3 or joints.get("kick_hip") is None or joints.get("trail_hip") is None: return None
    b = res["body"]; ci = {q: v * SAFETY for q, v in cal["inflate"]["slow"].items()}; e = {"xyz": [round(float(a), 4) for a in b["xyz"][fi]], "speed": round(float(b["speed"][fi]), 2),
                                                                                       "up_speed": round(float(b["up"][fi]), 2), "height": round(float(b["height"][fi]), 3), "what": "hip midpoint"}
    if res["sdB"] is not None:
        e["speed_sd"] = round(float(res["sdB"][fi, 0]) * ci["speed"], 2); e["up_speed_sd"] = round(float(res["sdB"][fi, 1]) * ci["speed"], 2); e["height_sd"] = round(float(res["sdB"][fi, 2]), 3)
    return e


SAFETY = 1.5   # extra margin on every motion sd on top of the synthetic calibration (the test is easier than real marks)
FAST = {"kick_knee", "kick_ank", "kick_toe", "ball"}


def motion_entry(res, fi, ji, name, cal, f):
    if res["prob"].nk < 3: return None   # one or two marked frames: no motion to speak of
    cls = "fast" if name in FAST else "slow"; ci = {q: v * SAFETY for q, v in cal["inflate"][cls].items()}
    sp = float(np.linalg.norm(res["V"][fi, ji])); e = {"speed": round(sp, 2)}
    if res["sdS"] is not None: e["speed_sd"] = round(float(res["sdS"][fi, ji]) * ci["speed"], 2)
    nk = sum(1 for k in res["prob"].ks if res["status"][(k, name)])
    if name in cal["no_accel"] or nk < 5 or (name == "ball" and f == 0): return e   # acceleration omitted: not trustworthy / undefined at the strike
    e["accel"] = round(float(np.linalg.norm(res["A"][fi, ji])), 1)
    if res["sdA"] is not None:
        e["accel_sd"] = round(float(res["sdA"][fi, ji]) * ci["accel"], 1)
        if e["accel_sd"] > e["accel"]: return {k: v for k, v in e.items() if not k.startswith("accel")}   # uncertainty larger than the value: not informative, omitted
    return e


def cameras_list(cams, anchor):
    out = []
    for v in VIEWS:
        c = cams.get((v, 0)) or next(c for (vv, _), c in cams.items() if vv == v)
        d = float(np.linalg.norm(anchor - c.position)); z = c.rotation[2]
        out.append({"name": v, "position": [round(float(a), 3) for a in c.position], "look": [round(float(a), 3) for a in c.position + z * d],
                    "fov": round(float(np.degrees(2 * np.arctan(c.size[1] / 2 / c.focal))), 3)})
    return out


# =============================================================== main
def contact_only_obs():
    j = json.load(open(ROOT / "experiments/first_kick/marks/bicycle/joints_consensus.json")); obs = {}
    for v in VIEWS:
        for n, e in j[v].items():
            if n in JI: obs[(v, 0, n)] = [(np.array(e["xy"], float), max(float(e["sigma"]), MIN_SIGMA))]
    return obs


def compare_contact(res, boxes_unused=None):
    """The 5-model contact consensus used only as a check of the contact frame: px difference between its marks and the fitted skeleton's projection."""
    prob = res["prob"]
    if 0 not in prob.ks: return None
    j = json.load(open(ROOT / "experiments/first_kick/marks/bicycle/joints_consensus.json")); X, L, dt = prob.split(res["x"]); ik = prob.ks.index(0); d = []
    for v in VIEWS:
        if (v, 0) not in prob.cams: continue
        for n, e in j[v].items():
            if n not in JI: continue
            p = prob.cams[(v, 0)].project(X[ik, JI[n]][None])[0]; d.append((v, n, float(np.linalg.norm(p - np.array(e["xy"]))), float(e["sigma"])))
    arr = np.array([x[2] for x in d]); far = [x for x in d if x[2] > 3 * max(x[3], MIN_SIGMA)]
    return dict(n=len(d), median_px=float(np.median(arr)), p90_px=float(np.percentile(arr, 90)), beyond_3_sigma=[(v, n, round(a, 1)) for v, n, a, s in far])


def main():
    ap = argparse.ArgumentParser(); a = ap.add_argument
    a("--raw", default=str(SEQ / "raw")); a("--models", default="argon,sol,astra"); a("--decisions", default="off", choices=["on", "off"])
    a("--draws", type=int, default=60); a("--out", default=str(ROOT / "scene/kick.json")); a("--contact-only", action="store_true"); a("--no-time", action="store_true")
    a("--hip-prior", action="store_true", help="anatomical prior on the hip joint distance, HIP_PRIOR (off by default)")
    a("--no-dense", action="store_true", help="ignore the dense marks (experiments/first_kick/marks/bicycle/*_dense.json)"); a("--dense", default=",".join(str(f) for f in DENSE_FILES))
    a("--decisions-dir", default=str(SEQ / "raw_decisions")); a("--early", default=None, help="folder of early-batch answers (experiments/first_kick/sequence/early/raw): adds frames -90 .. -40"); a("--late", default=None, help="folder of late-batch answers (experiments/first_kick/sequence/late/raw): adds +15 .. +93"); a("--report", default=None)
    args = ap.parse_args()
    if args.hip_prior: BONECLASS["hip_w"] = (HIP_PRIOR[0], HIP_PRIOR[1], BONECLASS["hip_w"][2])
    cams, cam_dropped = load_cameras(); boxes = load_players(); votes_dropped = []; swaps = []
    if args.contact_only: obs = contact_only_obs()
    else:
        raw = load_raw(args.raw, args.models.split(","))
        factors = decide.hidden_factors(args.decisions_dir, [m for m in decide.DMODELS]) if args.decisions == "on" else None
        if args.early:   # the early batch: its answers, cameras (paint-checked) and player boxes join the others
            early_raw = {key: m for key, m in load_raw(args.early, args.models.split(",")).items() if (key[0], key[1]) not in EARLY_SKIP}; raw.update(early_raw); ec = json.load(open(SEQ / "early/cameras_early.json"))["views"]
            for v, rows in ec.items():
                for k, e in rows.items():
                    ck = e["check"]
                    if ck["line_rms_px"] is not None and ck["line_rms_px"] <= 4.0 and len(ck["per_line_rms"]) >= 2: cams[(v, int(k))] = cam_from_json(e["camera"])
            for v, d in json.load(open(SEQ / "early/players_early.json")).items(): boxes.setdefault(v, {}).update(d)
        if args.late:   # the late batch (+15 .. +93): answers keyed by moment, its cameras and boxes, and the real time of each picture
            mom = json.load(open(SEQ / "late/moments.json")); lc = json.load(open(SEQ / "late/cameras_late.json"))["views"]
            for v, rows in mom.items():
                for w, e in rows.items(): LATE_REAL[(v, int(w))] = float(e["real_offset"])
            raw.update({key: m for key, m in load_raw(args.late, args.models.split(",")).items() if key[2] != "ball"})   # the ball comes from experiments/ball/ball_track/ball.json
            for v, rows in lc.items():
                for w, e in rows.items():
                    if e["check"].get("ok"): cams[(v, int(w))] = cam_from_json(e["camera"])
            for v, d in json.load(open(SEQ / "late/players_late.json")).items(): boxes.setdefault(v, {}).update(d)
        swaps = []
        if "--no-swaps" not in sys.argv: raw, swaps = resolve_swaps(raw, cams, boxes)
        if args.early and EARLY_LEG_FLIP:   # the early batch's leg labels (hips; knees, ankles, toes where no dense marks replace them) are the other way round
            # from the dense leg marks traced back from -21 and from the arms: with them the thighs crossed (hip line against knee line, cos -0.9 at -46..-41)
            raw = {(v, k, (LEG_NAMES.get(j, j) if (v, k, j) in early_raw and k >= EARLY_LEG_FLIP_FROM else j)): m for (v, k, j), m in raw.items()}
            swaps.append(dict(rule=f"early batch ({EARLY_LEG_FLIP_FROM:g}..-40): kick/trail leg labels exchanged (identity of the dense leg marks); before {EARLY_LEG_FLIP_FROM:g} the models' labels are kept (kick = his right)"))
        if EARLY_ARM_FLIP_TO is not None:   # see EARLY_ARM_FLIP_TO
            raw = {(v, k, (ARM_NAMES.get(j, j) if k <= EARLY_ARM_FLIP_TO else j)): m for (v, k, j), m in raw.items()}
            swaps.append(dict(rule=f"reach/other arm labels exchanged up to {EARLY_ARM_FLIP_TO:g} (reach = his left arm throughout)"))
        if args.late and LATE_ARM_FLIP_FROM is not None:
            raw = {(v, k, (ARM_NAMES.get(j, j) if k >= LATE_ARM_FLIP_FROM else j)): m for (v, k, j), m in raw.items()}
            swaps.append(dict(rule=f"reach/other arm labels exchanged from +{LATE_ARM_FLIP_FROM:g} on"))
        if args.late:   # leg identity after +42: checked by eye frame by frame in side and live (the raised boot stays the raised one through +41..+45, the
            # legs never cross), the chain above takes the other labelling from +45 on, so the model's kick/trail labels there are exchanged (all views)
            flipped = {}
            for (v, k, j), m in raw.items():
                if k >= LATE_LEG_FLIP_FROM and j in LEG_NAMES: flipped[(v, k, LEG_NAMES[j])] = m
                else: flipped.setdefault((v, k, j), m)
            raw = flipped; swaps.append(dict(rule=f"kick/trail leg labels exchanged from +{LATE_LEG_FLIP_FROM:g} on (identity followed by eye)"))
        obs, votes_dropped = observations(raw, boxes, factors)
    key_frames = sorted({k for (_, k, _) in obs}) if not args.contact_only else [0]
    dense_n = 0
    if not args.contact_only and not args.no_dense:
        dense, cover = {}, set()
        for f in args.dense.split(","):
            if ("early" in Path(f).name and not args.early) or ("late" in Path(f).name and not args.late): continue   # corrections join only with their batch
            d1, c1 = load_dense(cams, f); dense.update(d1); cover |= c1
        obs = merge_dense(obs, dense, cover); dense_n = sum(len(v) for v in dense.values())
        print(f"dense marks: {dense_n} replace the model marks of {sorted({j for _, _, j in cover})} at frames {min(k for _, k, _ in cover)}..{max(k for _, k, _ in cover)}")
    ks = sorted({k for (_, k, _) in obs}) if not args.contact_only else [0]
    print(f"{len(obs)} (view, frame, joint) marks, {sum(len(v) for v in obs.values())} observations, key frames {ks}, views dropped by the line check {cam_dropped}")
    res = build(obs, cams, ks, 0 if args.contact_only else args.draws, not args.no_time, rejected_votes=votes_dropped, cam_dropped=cam_dropped)
    res["key_frames"] = key_frames
    anchor = res["P"][list(res["frames"]).index(0 if 0 in ks else ks[0]), JI["kick_hip"]]
    bt, be = load_ball_track(); out = output(res, cameras_list(cams, anchor), bt, be)
    out["note"] = "approximate reconstruction: " + ("contact frame only, 5-model consensus" if args.contact_only else f"models {args.models}, decisions {args.decisions}, identity swaps resolved: {len(swaps)}"
                                                    + (f", {dense_n} dense marks placed by eye replace the model marks (" + DENSE_NOTE + ")" if dense_n else ""))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(out))
    rep = dict(hip_prior=(list(HIP_PRIOR) if args.hip_prior else None), dense_foot_marks=dense_n, dense_rejected=[r for r in res["rejected"] if r["joint"] in DENSE_JOINTS and (r["view"], r["offset"], r["joint"]) in cover] if dense_n else [], whip=dict(factors=WHIP, window=WHIP_WINDOW), identity_swaps=swaps, ball_track=(None if bt is None else [min(bt), max(bt)]), mc_scale=res["mc_scale"], rejected_by_fit=res["rejected"], dropped_by_vote=[list(x) for x in res["votes_dropped"]], views_dropped_by_line_check=res["cam_dropped"],
               bone_lengths=dict(zip(CLASSES, res["L"].round(3).tolist())), time_offsets_frames=res["dt"], contact_check=compare_contact(res), commit=res["commit"], takeoff=res["takeoff"], takeoff_sd=res["takeoff_sd"], gravity_check=res["gravity"])
    nstat = {s: sum(1 for fr in out["frames"] if fr["key"] for j in fr["joints"].values() if j and j["status"] == s) for s in ("seen", "estimated")}
    nstat["null"] = sum(1 for fr in out["frames"] if fr["key"] for j in fr["joints"].values() if j is None)
    rep["key_frame_joint_status"] = nstat
    rp = Path(args.report) if args.report else Path(args.out).with_suffix(".report.json")
    rp.write_text(json.dumps(rep, indent=1, default=float))
    print("rejected by the fit:", len(res["rejected"]), "| dropped by vote:", len(res["votes_dropped"]), "| status at marked frames:", nstat)
    for r in res["rejected"]: print("  rejected", r)
    print("contact check vs 5-model consensus:", rep["contact_check"]); print("wrote", args.out, rp)


if __name__ == "__main__":
    main()
