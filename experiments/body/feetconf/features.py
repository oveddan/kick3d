"""Per-picture foot features for both clips -> features.json. Everything comes from one picture and its own shot (the model's answer, the outlines, the crop, the camera verdict and his size in pixels).
No other shot's foot, no knowledge of which shot is a slow replay. (Pulisic's size in pixels, which only scales the features, uses his height and hip from the triangulated body.) Left/right are the model's own names ('side'); 'fed' = the side the fits use (marks and errors go by 'fed').

    U="uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python"; $U experiments/body/feetconf/features.py"""
import json, sys, os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "2")
sys.dont_write_bytecode = True
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "pipeline/ronaldo/feet")); import feetlib as Q  # noqa: E402
TF, C, K, FK, I = Q.TF, Q.TF.C, Q.TF.K, Q.TF.FK, Q.TF.I
SIDES = ("left", "right"); OUT = HERE / "features.json"


def stamp(*py):
    """Fingerprint of everything a stored result here depends on: both clips' inputs, the marks, and features.py plus the named scripts of this folder."""
    B = Path(FK.HERE); return Q.stamp(ROOT / "experiments/ball/ball_track/cameras.json", ROOT / "scene/kick.json", B / "out_kick/index.json", B / "tri_kick/body.json", *sorted((B / "out_kick/raw").glob("*.json")), *sorted((ROOT / "experiments/first_kick/marks/bicycle").glob("*.json")), *(HERE / f"{n}.py" for n in ("features", *py)))


def person(raw, e):
    """All 70 joints of the answer in full-frame pixels, and the same joints from its own 3D skeleton put through its own camera."""
    m, _ = K.read_person(raw, np.array(e["sent"], float) / 2, 0); nm = [C.norm_name(n) for n in m["names"]]; X = m["kp3"] + m["t"]; w = np.array(e["sent"], float)
    rp = m["f"] * X[:, :2] / X[:, 2:] + w / 2; g = lambda n: nm.index(n); return K.to_frame(m["kp2"], e), K.to_frame(rp, e), X, g   # noqa: E731


def ronaldo():
    P = Q.loaded(); out = []
    for p in P:
        e = p["e"]; raw = json.loads((TF.root(e["shot"]) / "raw" / f"{e['id']}.json").read_text()); im = cv2.imread(str(TF.HERE / "crops" / f"{e['id']}.jpg"), 0); m = cv2.imread(str(TF.HERE / "crops" / f"{e['id']}_mask.png"), 0) > 127
        s = json.loads((TF.HERE / "seg" / f"{e['id']}.json").read_text()); x0, y0 = e["crop"][:2]; rx, ry = s["region"][:2]; oth = np.zeros(m.shape, bool); inst = []
        for q in s["instances"]:
            z = np.zeros(m.shape, np.uint8); cv2.fillPoly(z, [np.array(g, np.int32) + [rx - x0, ry - y0] for g in q["polygons"] if len(g) > 2], 1); inst.append(z > 0)
        own = max(range(len(inst)), key=lambda i: (inst[i] & m).sum()) if inst else -1
        for i, z in enumerate(inst):
            if i != own: oth |= z
        out.append(dict(clip="ronaldo", shot=e["shot"], id=e["id"], frame=e["frame"], key=e["frame"], t=p["t"], H=p["H"], verdict=e["verdict"], crop=e["crop"], raw=person(raw, e), im=im, own=m, oth=oth & ~m, seg_conf=e["seg_conf"], usable=p["usable"], flip=0))
    return out


def pulisic():
    D = FK.load(); B = Path(FK.HERE) / "out_kick"; rep = json.loads((B / "segmask_report.json").read_text()); out = []
    for v, vn in enumerate(FK.VIEWS):
        for i, o in enumerate(D["offs"]):
            e = D["ents"][vn, o]; raw = json.loads((B / "raw" / f"{e['id']}.json").read_text()); r = rep[e["id"]]
            out.append(dict(clip="pulisic", shot=vn, id=e["id"], frame=e["frame"], key=o, t=o / 60., H=float(D["H"][i, v]), verdict=e["verdict"], crop=e["crop"], raw=person(raw, e), im=cv2.imread(str(B / "crops" / f"{e['id']}.jpg"), 0),
                own=cv2.imread(str(B / "crops" / f"{e['id']}_mask.png"), 0) > 127, oth=None, seg_conf=r["confidences"][r["chosen"]], usable=True, flip=int(vn in D["tri"][str(o)]["lr_flipped_views"]["legs"])))
    return out


def patch(im, c, r, n=48):
    M = np.array([[r * 2 / n, 0, c[0] - r], [0, r * 2 / n, c[1] - r]]); return cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def blur(im, c, H, d):
    """Patch of 0.24 H around the foot, resampled to 48 px so that both clips are on the scale of his body. d: motion direction."""
    p = patch(im, c, .12 * H); gx, gy = cv2.Sobel(p, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(p, cv2.CV_32F, 0, 1) / 8; S = np.array([[(gx * gx).mean(), (gx * gy).mean()], [(gx * gy).mean(), (gy * gy).mean()]]); w, V = np.linalg.eigh(S)
    sd = p.std() + 2; u = d / (np.linalg.norm(d) + 1e-9); n = np.array([-u[1], u[0]]); z = p - p.mean(); F = np.fft.fft2(z, (96, 96)); ac = np.fft.fftshift(np.fft.ifft2(abs(F) ** 2).real); ac /= ac.max() + 1e-9
    a = np.arctan2(V[1, 0], V[0, 0]); L = next((k for k in range(1, 24) if ac[int(round(48 + k * np.sin(a))), int(round(48 + k * np.cos(a)))] < .5), 24)
    ang = abs(np.degrees(np.arccos(min(1, abs(u @ V[:, 0])))))
    return dict(aniso=float((w[1] - w[0]) / (w[1] + w[0] + 1e-6)), sharp=float(np.sqrt(w.sum()) / sd), grad_along=float(np.sqrt(max(u @ S @ u, 0)) / sd), along_across=float(np.log((u @ S @ u + .05) / (n @ S @ n + .05))), streak=L / 48 * .24, streak_vs_motion_deg=float(ang), contrast=float(sd))


def signed(mask):
    """Distance to the outline in px, positive outside."""
    if not mask.any(): return np.full(mask.shape, 1e3, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def main():
    pics = ronaldo() + pulisic(); rows = []; shots = {}
    for p in pics: shots.setdefault((p["clip"], p["shot"]), []).append(p)
    rep = []
    for (clip, shot), ps in shots.items():
        ps.sort(key=lambda p: p["frame"]); J = []
        for p in ps:
            k2, rp, X, g = p["raw"]; p["xy"] = {(s, j): k2[g(f"{s}_{n}")] for s in SIDES for j, n in dict(ankle="ankle", toe="big_toe_tip", heel="heel", small="small_toe_tip", knee="knee", hip="hip").items()}
            p["hipm"] = (p["xy"]["left", "hip"] + p["xy"]["right", "hip"]) / 2; p["x3"] = {(s, j): X[g(f"{s}_{n}")] for s in SIDES for j, n in dict(ankle="ankle", toe="big_toe_tip", knee="knee").items()}
            rep.append(np.linalg.norm(k2 - rp, axis=1).max())
        sh = np.array([[np.linalg.norm(p["xy"][s, "knee"] - p["xy"][s, "ankle"]) / p["H"] for s in SIDES] for p in ps]); ft = np.array([[np.linalg.norm(p["xy"][s, "toe"] - p["xy"][s, "ankle"]) / p["H"] for s in SIDES] for p in ps]); msh, mft = np.median(sh), np.median(ft)

        def pair(p, q):
            """Which foot of picture q continues which foot of p, by the smaller total step (names are not trusted)."""
            d = lambda a, b: sum(np.linalg.norm(p["xy"][a, j] - q["xy"][b, j]) for j in ("ankle", "toe", "knee"))     # noqa: E731
            return {"left": "right", "right": "left"} if d("left", "right") + d("right", "left") < .8 * (d("left", "left") + d("right", "right")) else {"left": "left", "right": "right"}
        for i, p in enumerate(ps):
            nb = [ps[k] if 0 <= k < len(ps) else None for k in (i - 1, i + 1)]; mp = [pair(p, q) if q else None for q in nb]; H = p["H"]; x0, y0 = p["crop"][:2]; so = signed(p["own"]); sx = signed(p["oth"]) if p["oth"] is not None else None; h, w = so.shape
            at = lambda D, u: float(D[int(np.clip(round(u[1] - y0), 0, h - 1)), int(np.clip(round(u[0] - x0), 0, w - 1))])   # noqa: E731
            for si, s in enumerate(SIDES):
                o = SIDES[1 - si]; a, t = p["xy"][s, "ankle"], p["xy"][s, "toe"]; fl = np.linalg.norm(t - a); mid = (a + t) / 2; f = {}
                step = [((q["xy"][m[s], "ankle"] + q["xy"][m[s], "toe"]) / 2 - mid) / abs(q["frame"] - p["frame"]) * np.sign(q["frame"] - p["frame"]) if q else None for q, m in zip(nb, mp)]; ok = [z for z in step if z is not None]; d = np.mean(ok, axis=0)
                b = blur(p["im"], mid - [x0, y0], H, d); f.update(b)
                hs = [(q["hipm"] - p["hipm"]) / (q["frame"] - p["frame"]) for q in nb if q]; f["swing_speed"] = float(np.mean([np.linalg.norm(z - y) for z, y in zip(ok, hs)]) / H)
                f["name_swap_neighbour"] = int(any(m and m[s] != s for m in mp)); f["player_px"] = H; f["log_H"] = float(np.log(H)); f["verdict_weak"] = int(p["verdict"] != "good"); f["seg_conf"] = p["seg_conf"]
                f["feet_apart"] = float(np.linalg.norm(mid - (p["xy"][o, "ankle"] + p["xy"][o, "toe"]) / 2) / H); f["feet_apart_footlen"] = float(f["feet_apart"] / mft)
                A, B_, C_, D_ = p["xy"]["left", "knee"], p["xy"]["left", "ankle"], p["xy"]["right", "knee"], p["xy"]["right", "ankle"]; cr = lambda u, v, z: (v[0] - u[0]) * (z[1] - u[1]) - (v[1] - u[1]) * (z[0] - u[0])   # noqa: E731
                f["shanks_cross"] = int(cr(A, B_, C_) * cr(A, B_, D_) < 0 and cr(C_, D_, A) * cr(C_, D_, B_) < 0); f["shank_ratio"] = float(sh[i, si] / msh); f["foot_ratio"] = float(ft[i, si] / mft); f["limb_odd"] = float(abs(np.log(sh[i, si] / msh)) + abs(np.log(max(ft[i, si], .01) / mft)))
                v3 = p["x3"][s, "toe"] - p["x3"][s, "ankle"]; f["foot_foreshort"] = float(abs(v3[2]) / np.linalg.norm(v3)); v3 = p["x3"][s, "ankle"] - p["x3"][s, "knee"]; f["shank_foreshort"] = float(abs(v3[2]) / np.linalg.norm(v3))
                heel, sm = p["xy"][s, "heel"], p["xy"][s, "small"]; f["foot_spread"] = float(np.linalg.norm(t - sm) / H)
                f["leg_outside"] = float(np.mean([at(so, a + k * (t - a)) > 1 for k in np.linspace(0, 1.2, 13)]))
                for j, u in (("ankle", a), ("toe", t)):
                    r = dict(f); vs = [((q["xy"][m[s], j] - u) / (q["frame"] - p["frame"])) if q else None for q, m in zip(nb, mp)]; ok = [z for z in vs if z is not None]; r["speed"] = float(np.mean([np.linalg.norm(z) for z in ok]) / H); r["speed_px"] = r["speed"] * H
                    r["jerk"] = float(np.linalg.norm(vs[1] - vs[0]) / H) if len(ok) == 2 else None; r["zigzag"] = float(np.linalg.norm(vs[1] - vs[0]) / (np.linalg.norm(vs[1]) + np.linalg.norm(vs[0]) + .01 * H)) if len(ok) == 2 else None
                    r["outside_own"] = at(so, u) / H; r["edge_dist"] = abs(r["outside_own"]); r["to_other"] = max(-.3, min(at(sx, u) / H, .5)) if sx is not None else None; r["other_near"] = int(r["to_other"] < .03) if sx is not None else None
                    r["model_2d_3d_px"] = float(np.linalg.norm(p["raw"][0][p["raw"][3](f"{s}_{'ankle' if j == 'ankle' else 'big_toe_tip'}")] - p["raw"][1][p["raw"][3](f"{s}_{'ankle' if j == 'ankle' else 'big_toe_tip'}")]))
                    rows.append(dict(clip=clip, shot=shot, id=p["id"], key=p["key"], t=round(p["t"], 4), side=s, fed_pulisic=(o if p["flip"] else s), joint=j, xy=[round(float(z), 2) for z in u], ankle=[round(float(z), 2) for z in a], H=round(H, 1), usable=p["usable"], verdict=p["verdict"], **{"f": {k: (None if z is None else round(float(z), 4)) for k, z in r.items()}}))
    OUT.write_text(json.dumps(dict(note=__doc__, stamp=stamp(), rows=rows))); print(len(rows), "rows; 2D against own 3D through own camera, largest px over all joints and pictures:", max(rep), "median", np.median(rep))
    for k in rows[0]["f"]: print(k, {c: np.round(np.nanpercentile([r["f"][k] if r["f"][k] is not None else np.nan for r in rows if (r["clip"], r["shot"]) == c], (10, 50, 90)), 3).tolist() for c in shots})


if __name__ == "__main__": main()
