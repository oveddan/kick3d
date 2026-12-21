"""Frame-exact replay stills for the synced player, plus a manifest with each frame's crop and solved camera.

    uv run python demo/make_frames.py

Range: from the cross itself (the "cross" event in ball/ball.json, the frame the crosser's boot meets the ball; -110 until it exists) to +95, on the
live view's clock (60 fps). For every angle and every offset, the source frame comes from ball/time_maps.json
(in-goal and low are slowed by repeated frames); live, side and front are 1:1. Offsets the map does not cover are
used only where the mapping is a plain shift (live, side, front, low before -48). Frames across a cut are left out,
so the page shows "not filmed from here" there.

Crops follow the action smoothly: wide during the cross, him from about -45 to +12, then the ball into the goal.
The in-goal camera is locked off and shown whole. Output 800x450 JPEG.

Manifest demo/frames/frames.js (window.REPLAY), per view and offset: source frame, crop box (source pixels), and
the camera (ball/cameras.json, else sequence/cameras.json, else null: no overlay is drawn without a solved camera).
Also writes full contact frames (demo/frames/full/<view>.jpg) used under the line drawings.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "frames"
VIDEO = ROOT / "video" / "pulisic-bicycle-kick.mp4"
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654, "goal": 3912}   # journal 2026-12-16, section 1
HI = 95
TIGHT = {"live": 768, "side": 768, "front": 1024, "low": 1600, "goal": 1920}
OUT_W, OUT_H = 768, 432
QUALITY = 64
OVERLAY_OK = ("good", "weak")      # camera verdicts (ball/cameras.json) allowed to draw an overlay


def load(p):
    return json.loads((ROOT / p).read_text())


def cross_offset(ball) -> float:
    for e in ball.get("events", []):
        if e.get("type") == "cross":
            return float(e["offset"])
    return -110.0


def project(cam, X):
    R = np.array(cam["rotation"]); c = R @ (np.asarray(X, float) - np.array(cam["position"]))
    if c[2] < 0.05:
        return None
    xy = c[:2] / c[2]; r2 = float(xy @ xy)
    return cam["focal"] * xy * (1 + cam.get("k1", 0) * r2 + cam.get("k2", 0) * r2 * r2) + np.array([960.0, 540.0])


def smooth(series: dict[int, np.ndarray], keys, k=6):
    out = {}
    for o in keys:
        near = [series[q] for q in range(o - k, o + k + 1) if q in series]
        out[o] = np.mean(near, axis=0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "full").mkdir(exist_ok=True)
    ball = load("ball/ball.json")
    tmap = load("ball/time_maps.json")
    bcams = load("ball/cameras.json")["views"]
    scams = load("sequence/cameras.json")["views"]
    players = load("sequence/players.json")
    kick = load("scene/kick.json") if (ROOT / "scene/kick.json").exists() else None
    LO = int(np.floor(cross_offset(ball)))   # playback starts at the cross itself
    ball_xyz = {round(f["offset"]): f["xyz"] for f in ball["frames"]}
    body, body_all = {}, {}
    if kick:
        for f in kick["frames"]:
            js = [j["xyz"] for j in f["joints"].values() if j]
            if js:
                body[f["offset"]] = np.mean(js, axis=0)
                body_all[f["offset"]] = js
    cap = cv2.VideoCapture(str(VIDEO))
    manifest = {"fps": 60, "range": [LO, HI], "contact_frame": CONTACT, "size": [OUT_W, OUT_H], "views": {}}

    for view, c0 in CONTACT.items():
        m = {int(k): int(v) for k, v in tmap.get(view, {}).items()}
        mk = sorted(m)
        shift = (m[mk[0]] - mk[0]) if m else 0

        def src_k(o):     # the view's own offset (frames from its contact frame) showing moment o
            # ball/cameras.json knows the real moment of every view frame, repeated frames included
            real = {int(k): q["real_offset"] for k, q in bcams.get(view, {}).items() if q.get("real_offset") is not None}
            if real:
                k = min(real, key=lambda k: (abs(real[k] - o), k))
                if abs(real[k] - o) <= 1.1:
                    return k
                if o < min(real.values()) or o > max(real.values()):
                    return None
            if o in m:
                return m[o]
            if m and mk[0] < o < mk[-1]:      # a gap in the map is a repeated picture: show the one before it
                return m[max(q for q in mk if q < o)]
            if view in ("live", "side", "front") or (view == "low" and o < mk[0]):
                return o + shift
            return None
        # read the frames, then keep the contiguous shot around contact
        ks = {o: src_k(o) for o in range(LO, HI + 1)}
        ks = {o: k for o, k in ks.items() if k is not None}
        imgs = {}
        need = sorted(set(ks.values()))
        cap.set(cv2.CAP_PROP_POS_FRAMES, c0 + need[0])
        for k in range(need[0], need[-1] + 1):
            ok, f = cap.read()
            if ok and k in set(need):
                imgs[k] = f
        small = {k: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(float) for k, f in imgs.items()}
        have = sorted(small)          # some view frames are skipped when a picture is repeated
        start = min(range(len(have)), key=lambda i: abs(have[i]))
        keep = {have[start]}
        for d in (-1, 1):
            i = start
            while 0 <= i + d < len(have):
                if np.abs(small[have[i + d]] - small[have[i]]).mean() > 28:
                    break
                i += d
                keep.add(have[i])
        ks = {o: k for o, k in ks.items() if k in keep}

        # cameras by the view's own offset
        # gate: a frame's camera is used (overlay, crop that follows him) only if its own paint check passed
        # (ball/cameras.json "verdict" good or weak, ball/perframe_cameras.py); other frames get no overlay
        cam_of = {}
        for k, v in bcams.get(view, {}).items():
            if v.get("verdict", "good" if v.get("ok") else "fail") in OVERLAY_OK:
                cam_of[int(k)] = v["camera"]
        for k, v in scams.get(view, {}).items():
            if str(k) not in bcams.get(view, {}):
                cam_of.setdefault(int(k), v["camera"])

        # where to look: ball during the cross and after the strike, him in between
        tight = TIGHT[view]
        trk = {int(k): np.array([b[0] + b[2] / 2, b[1] + b[2] / 2], float) for k, b in players.get(view, {}).items()}
        centre, width = {}, {}
        for o, k in ks.items():
            cam = cam_of.get(k)
            him = None
            if o in body and cam:
                him = project(cam, body[o])
            if him is None and trk:
                near = min(trk, key=lambda q: abs(q - o))
                if abs(near - o) <= 8:
                    him = trk[near]
            bp = project(cam, ball_xyz[o]) if (cam and o in ball_xyz) else None
            if -45 <= o <= 12 and him is not None:
                centre[o], width[o] = him, tight
            elif o > 12 and bp is not None:
                centre[o], width[o] = bp, min(1920, tight * 1.6)
            elif o < -45:
                centre[o], width[o] = (bp if bp is not None else np.array([960.0, 540.0])), 1920
            else:
                centre[o], width[o] = (bp if bp is not None else (him if him is not None else np.array([960.0, 540.0]))), min(1920, tight * 1.6)
            # whatever matters is in the picture: his whole body and the ball, with a margin
            pts = []
            if cam is not None:
                if o in body_all:
                    pts += [q for q in (project(cam, X) for X in body_all[o]) if q is not None]
                if bp is not None and (o >= -45 or o in body_all):
                    pts.append(bp)
            if pts:
                P_ = np.array(pts); lo_, hi_ = P_.min(0), P_.max(0)
                need = max((hi_[0] - lo_[0]) * 1.4 + 120, ((hi_[1] - lo_[1]) * 1.4 + 120) * 16 / 9)
                centre[o] = (lo_ + hi_) / 2
                width[o] = min(1920.0, max(need, tight if o in body_all else min(1920, tight * 1.6)))
            if view == "goal":
                centre[o], width[o] = np.array([960.0, 540.0]), 1920
        okeys = sorted(ks)
        cs = smooth(centre, okeys, 7)
        # widen early and narrow late: the widest need within a few frames, then a light average
        wmax = {o: np.array([max(width[q] for q in range(o - 7, o + 8) if q in width)]) for o in okeys}
        ws = smooth(wmax, okeys, 4)

        vdir = OUT / view
        vdir.mkdir(exist_ok=True)
        for f in vdir.glob("*.jpg"):
            f.unlink()
        frames = {}
        for o in okeys:
            k = ks[o]
            cw = int(round(min(1920, float(ws[o][0])) / 16) * 16)
            ch = cw * 9 // 16
            x = int(round(np.clip(cs[o][0] - cw / 2, 0, 1920 - cw)))
            y = int(round(np.clip(cs[o][1] - ch / 2, 0, 1080 - ch)))
            img = cv2.resize(imgs[k][y:y + ch, x:x + cw], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(vdir / f"{o:+d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
            cam = cam_of.get(k)
            frames[o] = {"src": c0 + k, "crop": [x, y, cw, ch],
                         "cam": None if cam is None else {
                             "focal": round(cam["focal"], 2), "R": [round(v, 7) for row in cam["rotation"] for v in row],
                             "pos": [round(v, 4) for v in cam["position"]], "k1": round(cam.get("k1", 0.0), 5)}}
            if o == 0:
                cv2.imwrite(str(OUT / "full" / f"{view}.jpg"), cv2.resize(imgs[k], (1280, 720), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
        manifest["views"][view] = {"first": okeys[0], "last": okeys[-1], "frames": frames}
        print(f"{view}: {okeys[0]} to {okeys[-1]} ({len(okeys)} frames), cameras for {sum(1 for f in frames.values() if f['cam'])}")
    (OUT / "frames.js").write_text("// generated by demo/make_frames.py; do not edit\nwindow.REPLAY = "
                                   + json.dumps(manifest, separators=(",", ":")) + ";\n")
    total = sum(p.stat().st_size for p in OUT.rglob("*.jpg"))
    print(f"range {LO}..{HI}; total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
