"""A clock in the picture that has nothing to do with the player, the ball or the body fit: just before the kick the electronic boards fade from one advert to the next.
The same fade is seen in the live shot and in both slow replays. Its shape in the live shot, stretched by 1/speed, must lie on its shape in the slow shot.

    uv run -q --with numpy --with scipy --with opencv-python-headless python checks/slowmo/boards.py        # -> boards.json

Plain (letter-free) board patches are followed with the solved cameras (rotation and zoom only, so nothing here uses camera position). A patch's colour is written as start + a (end - start); a runs 0 -> 1.
"""
import json, sys
sys.dont_write_bytecode = True
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT / "ronaldo/auto")); import lib as L  # noqa: E402
V = json.loads((ROOT / "ronaldo/cam2/cameras_v2.json").read_text())["views"]
CAM = {s: {int(e["frame"]): e["camera"] for e in V[s]["frames"].values() if e.get("camera")} for s in ("live", "high_wide", "behind", "side_slow", "pitch_level")}
KICK = {"live": 430.55, "high_wide": 1175.61, "behind": 1458.19, "side_slow": 2703.46, "pitch_level": 3159.73}
# KICK (from the ball fit) and an assumed 1/3 choose the before/after windows in curves(), so which patches count, and are the starting point of compare(). The speed itself is free.
# Tried with 1/3 replaced by 0.30 and 0.36, and pitch level's KICK moved by 3 pictures: the speeds move by at most 0.001 (reviews/2026-12-22/prs/triage-44.md).
RANGE = {"live": (405, 445), "high_wide": (1150, 1190), "behind": (1432, 1475), "side_slow": (2656, 2722), "pitch_level": (3118, 3186)}


def scan(shot, half=7):
    """Every grid patch: colour against time -> keep those that change from one steady colour to another and track cleanly."""
    a, b = RANGE[shot]; fr = [f for f in range(a, b + 1) if f in CAM[shot]]; vid = L.Video(); im = {f: vid.get(f) for f in fr}; ref = fr[len(fr) // 2]; out = []
    gx, gy = np.meshgrid(np.arange(-900, 2900, 12), np.arange(-300, 1080, 8 if shot != 'pitch_level' else 4)); P = np.c_[gx.ravel(), gy.ravel()].astype(float); C = np.full((len(fr), len(P), 3), np.nan); D = np.full((len(fr), len(P)), np.nan)
    for i, f in enumerate(fr):
        q = L.carry(CAM[shot][ref], CAM[shot][f], P); ok = (q[:, 0] > half + 1) & (q[:, 0] < 1919 - half) & (q[:, 1] > half + 1) & (q[:, 1] < 1079 - half) & ~((q[:, 0] > 1650) & (q[:, 1] < 150)); x = im[f].astype(np.float32); m = cv2.blur(x, (2 * half + 1, 7)); v = cv2.blur((x ** 2), (2 * half + 1, 7)) - m ** 2; j = np.round(q[ok]).astype(int)
        C[i, ok] = m[j[:, 1], j[:, 0]]; D[i, ok] = np.sqrt(np.maximum(v[j[:, 1], j[:, 0]].sum(1), 0))
    return np.array(fr), P, C, D


def curves(shot):
    fr, P, C, D = scan(shot); r = 1 / 3 if shot in ("side_slow", "pitch_level") else 1; t = (fr - KICK[shot]) * r; keep = []; pre, post = t < (-11.5 if r == 1 else -10), t > (2.5 if r == 1 else 1.5)
    for k in range(C.shape[1]):
        c = C[:, k]; g = np.isfinite(c[:, 0])
        if (g & pre).sum() < 4 or (g & post).sum() < 4 or g.sum() < .7 * len(g): continue
        c0, c1 = np.median(c[g & pre], 0), np.median(c[g & post], 0); d = c1 - c0; n = np.linalg.norm(d)
        if n < 60 or np.nanmedian(D[:, k]) > (14 if r == 1 else 20): continue                                  # a real change, on a plain patch
        s0 = np.linalg.norm(c[g & pre] - c0, axis=1).max(); s1 = np.linalg.norm(c[g & post] - c1, axis=1).max()
        if max(s0, s1) > (.15 if r == 1 else .22) * n: continue                                                 # steady before and after: nobody walks past
        a = (c - c0) @ d / n ** 2; off = np.linalg.norm(c - c0 - a[:, None] * d, axis=1) / n
        if np.nanmax(off) > .35 or np.nanmax(np.abs(np.diff(a[g]))) > (.35 if r == 1 else .2): continue
        keep.append((P[k], a, c0, c1))
    return fr, keep


def fade(x, c, w, p, A, B):
    """Straight fade of width w about c, bent by a power (camera and board gamma)."""
    return A + B * np.clip((x - c) / w + .5, 0, 1) ** p


def one(fr, a):
    ok = np.isfinite(a); f = lambda q: (fade(fr[ok], *q) - a[ok]) / .03   # noqa: E731
    best = None
    for w in (8, 12, 24, 36, 48):
        for c in np.percentile(fr, (35, 45, 55)):
            r = least_squares(f, [c, w, 1., 0., 1.], loss="soft_l1", bounds=([fr[0], 2, .3, -.3, .5], [fr[-1], 90, 3, .3, 1.5]))
            if best is None or r.cost < best.cost: best = r
    return best


def red(K): return [k[1] for k in K if k[3][2] > 150 and k[3][1] < 75 and k[3][0] < 110 and k[2][1] > 1.2 * k[2][2]]      # green advert -> red advert: the one colour change seen in all three shots, so camera and board gamma act alike


def compare(KK):
    """Speed of shot B against real-time shot A from the shape of the green-to-red fade: B(f) = A(c + (f - f0) * speed). Spread: resampling patches of both."""
    rng = np.random.default_rng(0); out = {}
    for A in ("live", "high_wide"):
        for B in ("live", "high_wide", "pitch_level"):
            if A == B or B not in KK or A not in KK: continue
            (fa, a), (fb, b) = KK[A], KK[B]; q = []
            for i in range(201):
                x = [np.nanmedian(np.array(y)[rng.integers(0, len(y), len(y)) if i else slice(None)], 0) for y in (a, b)]; pa = one(fa, x[0]).x; g = np.isfinite(x[1])
                r = least_squares(lambda z: (z[2] + z[3] * np.clip((((fb[g] - KICK[B]) * z[0] + z[1]) - pa[0]) / pa[1] + .5, 0, 1) ** pa[2] - x[1][g]) / .03, [1 / 3 if B == "pitch_level" else 1, KICK[A], 0, 1], loss="soft_l1"); q.append(r.x)
            q = np.array(q); out[f"{B} against {A}"] = dict(speed=float(q[0, 0]), speed_sd=float(q[1:, 0].std()), contact_frame_in_A=float(q[0, 1]), contact_frame_sd=float(q[1:, 1].std()), patches=[len(a), len(b)]); print(B, "against", A, out[f"{B} against {A}"], flush=True)
    return out


def main():
    R = {}; KK = {}
    for s in RANGE:
        fr, K = curves(s)
        if not K: print(s, "no usable patch"); R[s] = dict(patches=0); continue
        if len(red(K)) >= 5: KK[s] = (fr, red(K)); R.setdefault('_red', {})[s] = dict(frames=fr.tolist(), curve=np.round(np.nanmedian(red(K), 0), 4).tolist())
        cols = np.array([np.r_[q[2], q[3]] for q in K]); q = []
        for k in K: b = one(fr, k[1]); q.append([b.x[0], b.x[1], b.x[2], np.sqrt(2 * b.cost / len(fr)) * .03])
        q = np.array(q); med = np.nanmedian([k[1] for k in K], 0); b = one(fr, med); grp = {}
        for k, z in zip(K, q): grp.setdefault(tuple((np.r_[k[2], k[3]] // 60).astype(int).tolist()), []).append(z)
        R[s] = dict(patches=len(K), start=float(b.x[0] - b.x[1] / 2), end=float(b.x[0] + b.x[1] / 2), width=float(b.x[1]), power=float(b.x[2]), rms=float(np.sqrt(np.nanmean((fade(fr, *b.x) - med) ** 2))), patch_width=np.percentile(q[:, 1], (16, 50, 84)).tolist(), patch_centre=np.percentile(q[:, 0], (16, 50, 84)).tolist(),
                    by_colour={str(g): dict(n=len(z), bgr=np.median([np.r_[k[2], k[3]] for k in K if tuple((np.r_[k[2], k[3]] // 60).astype(int).tolist()) == g], 0).round().tolist(), centre=np.median(z, 0)[0], width=np.median(z, 0)[1], power=np.median(z, 0)[2]) for g, z in grp.items() if len(z) >= 3}, frames=fr.tolist(), curve=np.round(med, 4).tolist())
        print(s, {k: v for k, v in R[s].items() if k not in ("frames", "curve")}, flush=True)
    R["compare"] = compare(KK); (HERE / "boards.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__": main()
