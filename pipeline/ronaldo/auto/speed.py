"""How fast does each replay run, and at what fraction of a frame is the ball struck? Offline, from the ball's flight.

    uv run -q python pipeline/ronaldo/auto/speed.py          # writes pipeline/ronaldo/auto/speed.json

The ball is seen in every kept shot. BALL holds its rough position by eye in some frames before and after contact; each is moved onto
the centre of the bright blob. One 3D flight is then fitted to all shots at once with the solved cameras: a contact point, a velocity
in, a velocity out, gravity 9.81, ordinary air drag and a small constant swerve per arc (held near zero, sd 4 m/s2). Each shot also gets its own clock:
    real time from contact (s) = (frame - contact_frame) * rate / 25          rate 1 = real time, 0.5 = half speed
Live play is rate 1 by definition; as a check it is also left free, so that gravity alone sets the clock.
Nothing about Ronaldo's body, and no label of the test set, is used.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parents[2] / "video/Nt8198a0acA/source.f616.mp4"
FPS = 25.0
CONTACT = {"live": 431, "high_wide": 1176, "behind": 1458, "side_slow": 2704, "pitch_level": 3160}
SHOTS = list(CONTACT)
BALL = {
    "live": {422: (1076, 310), 426: (1050, 356), 428: (1034, 388), 429: (1024, 406), 430: (1016, 426), 432: (962, 410), 433: (928, 392),
             434: (890, 378), 436: (820, 352), 438: (756, 338), 440: (696, 332), 442: (636, 340), 444: (576, 352)},
    "high_wide": {1168: (1266, 281), 1171: (1279, 323), 1174: (1289, 377), 1175: (1295, 396), 1177: (1206, 388), 1178: (1141, 377),
                  1179: (1071, 370), 1181: (951, 357), 1183: (832, 351), 1185: (733, 357), 1187: (647, 367), 1190: (551, 401)},
    "behind": {1446: (818, 266), 1451: (794, 288), 1455: (810, 320), 1456: (820, 330), 1457: (830, 340), 1459: (806, 360), 1460: (768, 372),
               1462: (684, 404), 1464: (604, 444), 1466: (526, 498), 1468: (462, 562), 1470: (428, 640)},
    "side_slow": {2664: (1002, 369), 2674: (1148, 365), 2684: (1256, 357), 2692: (1283, 353), 2698: (1233, 380), 2702: (1156, 411),
                  2706: (1256, 403), 2708: (1375, 380), 2710: (1490, 365), 2714: (1751, 326)},
    "pitch_level": {3140: (1008, 376), 3146: (1017, 394), 3150: (1032, 409), 3154: (1056, 427), 3157: (1080, 445), 3159: (1095, 457),
                    3161: (1056, 451), 3162: (1023, 445), 3163: (993, 442), 3165: (933, 436), 3167: (876, 430), 3169: (816, 427),
                    3172: (729, 421), 3176: (615, 418), 3182: (444, 421)},
}
DRAG = 0.5 * 1.2 * 0.038 * 0.25 / 0.43      # 1/m: air 1.2 kg/m3, ball 0.038 m2 and 0.43 kg, drag coefficient 0.25 (assumed)


def refine(img, p, r):
    """Centre of the bright blob nearest p (white ball on darker ground), or None."""
    x, y = map(int, p)
    x0, y0 = max(0, x - r), max(0, y - r)
    g = img[y0:y + r + 1, x0:x + r + 1].min(axis=2).astype(float)
    lo, hi = np.median(g), np.percentile(g, 99)
    if hi - lo < 35:
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats((g > lo + 0.45 * (hi - lo)).astype(np.uint8), connectivity=8)
    best = [(np.hypot(*(cen[i] + [x0, y0] - p)), i) for i in range(1, n) if st[i, 4] >= 20]
    return None if not best or min(best)[0] > r * 0.7 else cen[min(best)[1]] + [x0, y0]


def project(cam, X):
    c = np.array(cam["rotation"]) @ (X - np.array(cam["position"]))
    xy = c[:2] / c[2]
    return cam["focal"] * xy * (1 + cam.get("k1", 0) * (xy @ xy)) + [960, 540]


def fly(P, v, t, drag=DRAG, swerve=0.0, n=8):
    """Position after time t (may be negative) from P with velocity v: gravity + drag, RK4."""
    s, h = np.r_[P, v], t / n
    f = lambda s: np.r_[s[3:], -drag * np.linalg.norm(s[3:]) * s[3:] - [0, 0, 9.81] + swerve]   # noqa: E731
    for _ in range(n):
        a = f(s); b = f(s + h / 2 * a); c = f(s + h / 2 * b); d = f(s + h * c)
        s = s + h / 6 * (a + 2 * b + 2 * c + d)
    return s[:3]


def fit(obs, cams, shots, live_free=False, drag=DRAG, side="both", swerve=4.0, fixed=None):
    """-> dict with per-shot rate, contact_frame and residuals."""
    obs = [o for o in obs if o[0] in shots and (side == "both" or (o[1] > CONTACT[o[0]]) == (side == "after"))]
    fixed = fixed or {}
    free = [s for s in shots if (s != "live" or live_free) and s not in fixed]
    def unpack(x):
        rate = {"live": 1.0, **fixed, **{s: x[9 + i] for i, s in enumerate(free)}}
        c0 = {s: CONTACT[s] + x[9 + len(free) + i] for i, s in enumerate(shots)}
        return x[:3], x[3:6], x[6:9], rate, c0, x[-6:-3], x[-3:]
    def raw(x):
        P, vi, vo, rate, c0, ai, ao = unpack(x)
        out = []
        for s, f, uv in obs:
            t = (f - c0[s]) * rate[s] / FPS
            out.append(project(cams[s][f], fly(P, vo if f > CONTACT[s] else vi, t, drag, ao if f > CONTACT[s] else ai)) - uv)
        return np.array(out)
    guess = {"side_slow": 0.4, "pitch_level": 0.6}
    x0 = np.r_[[11.4, -2.0, 2.3], [0, 5, -4], [-18, 4, 3], [guess.get(s, 1.0) for s in free], [0.0] * len(shots), [0.0] * 6]
    r = least_squares(lambda x: np.r_[raw(x).ravel() / 2.0, x[-6:] / max(swerve, 1e-3)], x0, loss="soft_l1", x_scale=np.r_[[1] * 3, [5] * 6, [.2] * len(free), [.5] * len(shots), [3] * 6], max_nfev=300)
    P, vi, vo, rate, c0, ai, ao = unpack(r.x)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * max(1.0, 2 * r.cost / max(1, 2 * len(obs) - len(r.x)))
    sd = np.sqrt(np.maximum(np.diag(cov), 0))
    e = np.linalg.norm(raw(r.x), axis=1)
    return {"point": P.round(3).tolist(), "v_in": vi.round(2).tolist(), "v_out": vo.round(2).tolist(), "swerve_in": ai.round(1).tolist(), "swerve_out": ao.round(1).tolist(), "speed_out_ms": round(float(np.linalg.norm(vo)), 1),
            "rate": {s: round(float(rate[s]), 4) for s in shots}, "rate_sd": {s: round(float(sd[9 + i]), 4) for i, s in enumerate(free)},
            "contact_frame": {s: round(float(c0[s]), 3) for s in shots}, "contact_sd": {s: round(float(sd[9 + len(free) + i]), 3) for i, s in enumerate(shots)},
            "median_px": {s: round(float(np.median([a for a, o in zip(e, obs) if o[0] == s])), 2) for s in shots if any(o[0] == s for o in obs)},
            "residual_px": {f"{s}_{f}": round(float(a), 1) for a, (s, f, _) in zip(e, obs)}}


def main():
    V = json.loads((HERE.parent / "cameras.json").read_text())["views"]
    cams = {s: {int(e["frame"]): e["camera"] for e in V[s]["frames"].values() if e.get("camera")} for s in SHOTS}
    cap = cv2.VideoCapture(str(VIDEO)); obs, missed = [], []
    for s in SHOTS:
        for f, p in BALL[s].items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); q = refine(cap.read()[1], np.array(p, float), 34 if s == "side_slow" else 14)
            if q is None or f not in cams[s]:
                missed.append(f"{s}_{f}"); continue
            obs.append((s, f, q))
    main_fit = fit(obs, cams, SHOTS)
    snapped = {s: 1.0 if abs(r - 1) < 0.05 else 1 / 3 if abs(r - 1 / 3) < 0.02 else r for s, r in main_fit["rate"].items() if s != "live"}
    adopted = fit(obs, cams, SHOTS, fixed=snapped)     # 25 fps, or 75 pictures a second shown at 25: the plain values the free fit lands on
    checks = {"live_rate_free": fit(obs, cams, SHOTS, live_free=True), "no_drag": fit(obs, cams, SHOTS, drag=0.0), "no_swerve": fit(obs, cams, SHOTS, swerve=0.0), "after_contact_only": fit(obs, cams, SHOTS, side="after"),
              "before_contact_only": fit(obs, cams, SHOTS, side="before")}
    for s in SHOTS[1:]:
        checks[f"without_{s}"] = fit(obs, cams, [a for a in SHOTS if a != s])
    for s in SHOTS[1:]:
        checks[f"live_and_{s}_only"] = fit(obs, cams, ["live", s])
    out = {"note": "real seconds from contact = (frame - contact_frame) * rate / 25", "adopted": adopted, "free_fit": main_fit, "checks": checks, "blob_not_found": missed,
           "ball_px": {f"{s}_{f}": np.round(q, 1).tolist() for s, f, q in obs}}
    (HERE / "speed.json").write_text(json.dumps(out, indent=1))
    for n, r in {"adopted": adopted, "all shots": main_fit, **checks}.items():
        print(n, "| rate", r["rate"], "| contact", r["contact_frame"], "| px", r["median_px"], "| v out", r["speed_out_ms"])
    print("sd", main_fit["rate_sd"], main_fit["contact_sd"]); print("not found:", missed)
    print("contact sd", adopted["contact_sd"]); print("worst", sorted(adopted["residual_px"].items(), key=lambda a: -a[1])[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
