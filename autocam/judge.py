"""Self-check of an automatic camera, using nothing from the hand cameras. Limits are meant to have been set on the four development frames only; there is no run history, so that cannot be verified.
The left-out test uses the MEDIAN miss over the markings, so single markings can be missed by far more than LIMITS["loo"] (see loo_worst_px)."""
import cv2, numpy as np
from assign import S, resolve, sane
from common import feature_rms
from pitchcam.ptz import image_kd
SIGMA = 1.5           # px, assumed error of one marking as a whole
LIMITS = dict(P=.75, goal=.7, n=5, loo=6.0, sd=.08)


def spread(cam, feats, kd_free):
    """Expected position error (m, 1 sd, and as a share of the distance to the goal-area) if every marking were off by SIGMA."""
    x0 = np.r_[S.rot_x(cam), cam.position, image_kd(cam)]; n = 8 if kd_free else 7
    r = lambda x: S.feat_res(S.make(x[:4], x[7], x[4:7]), feats)     # noqa: E731
    h = np.array([1e-4] * 4 + [1e-2] * 3 + [1e-4]); J = np.column_stack([(r(x0 + h * (np.arange(8) == i)) - r(x0 - h * (np.arange(8) == i))) / (2 * h[i]) for i in range(n)])
    prior = np.diag([0] * 7 + [1 / .03 ** 2])[:n, :n]                # the lens bend is bounded, so it is not unknown without limit
    C = np.linalg.pinv(J.T @ J / SIGMA ** 2 + prior); sd = float(np.sqrt(np.trace(C[4:7, 4:7]))); return sd, sd / float(np.linalg.norm(cam.position - [8, 0, 0]))


def leave_one_out(cam, feats):
    """Remove one marking, solve again from the same start, measure how far the removed one is missed (px rms). Its pixels were found with all markings in."""
    out = {}
    for n in feats:
        rest = {k: v for k, v in feats.items() if k != n}
        if len(rest) < 4: continue
        c = resolve(rest, cam, .05 if len(rest) >= 6 else 0.0); out[n] = float(min(feature_rms(c, n, feats[n]), 999)) if sane(c) else 999.0
    return out


def judge(r):
    if r is None: return dict(accepted=False, why=["no camera found"])
    f, cam, q = r["feats"], r["cam"], r["check"]; why = []
    if r["stage"] != "snapped" or len(f) < LIMITS["n"]: return dict(accepted=False, why=[f"only {len(f)} markings confirmed on real paint"], n=len(f))
    sd, rel = spread(cam, f, len(f) >= 6); loo = leave_one_out(cam, f); m = float(np.median(list(loo.values()))) if loo else 999.0
    if q["P"] < LIMITS["P"]: why.append(f"only {q['P']:.0%} of the visible template is on paint")
    if q["goal"] is not None and q["goal"] < LIMITS["goal"]: why.append(f"goal frame {q['goal']:.0%} matched")
    if m > LIMITS["loo"]: why.append(f"left-out marking missed by {m:.1f} px")
    if rel > LIMITS["sd"]: why.append(f"too few constraints: position known only to {rel:.0%} of the distance")
    return dict(accepted=not why, why=why, n=len(f), goal_checked=q["goal"] is not None, loo_median_px=round(m, 2), loo_worst_px=round(max(loo.values()), 2) if loo else None, loo={k: round(v, 2) for k, v in loo.items()}, sd_m=round(sd, 2), sd_rel=round(rel, 4))
