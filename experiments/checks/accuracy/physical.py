"""4. Checks nothing in the pipeline was told about: bone lengths before they are forced, contacts with the grass, boot to ball."""
from acc import *

LIMBS = [(n, [(I[a], I[b]) for a, b in C.BONES[n]]) for n in ("upper_arm", "forearm", "thigh", "shank", "foot", "shoulder_width", "hip_width")]


def bones(X):
    out = {}
    for n, ps in LIMBS:
        L = [np.linalg.norm(X[:, a] - X[:, b], axis=-1) * 100 for a, b in ps]; L = [q[np.isfinite(q)] for q in L]; allv = np.concatenate([q - np.median(q) for q in L])
        out[n] = dict(median_cm=[round(float(np.median(q)), 1) for q in L], sd_cm=round(float(allv.std()), 1), robust_sd_cm=round(float(1.4826 * np.median(abs(allv))), 1), sd_pct=round(float(allv.std() / np.median(np.concatenate(L)) * 100), 1), p90_dev_cm=round(float(np.percentile(abs(allv), 90)), 1), n=int(len(allv)))
    return out


def seg(b, a, t): u = np.clip((b - a) @ (t - a) / ((t - a) @ (t - a)), 0, 1); return float(np.linalg.norm(b - a - u * (t - a)) * 100)
def hgt(X, js, m): q = X[m][:, js, 2] * 100; q = q[np.isfinite(q)]; return dict(mean=round(float(q.mean()), 1), low=round(float(q.min()), 1), high=round(float(q.max()), 1), n=len(q)) if len(q) else None
def slide(X, j, m): q = X[m][:, j, :2] * 100; q = q[np.isfinite(q).all(1)]; return round(float(np.linalg.norm(q - q.mean(0), axis=1).max()), 1) if len(q) else None


def main():
    P, use = ronaldo(); at, Xa = TF.start(P, use); F = TF.Fit(P, use).run(at, Xa); t = np.arange(-.46, .4601, .02); Xf = F.at(t); Xk = tracks_ronaldo(F).tri(t)[0]; Xr = tracks_ronaldo(F, np.ones(F.on.shape, bool)).tri(t)[0]
    D = FK.load(); Q = FK.fit(D); o = np.array(D["offs"]); Pk = tracks_pulisic(D, Q["on"]).tri(o / 60.)[0]; Pr = tracks_pulisic(D, np.isfinite(D["U"]).all(-1)).tri(o / 60.)[0]; ref = C.load_reference(); H = np.array([[ref[k][n] for n in C.OURS] for k in o])
    out = {"bones": {"ronaldo": {"all 2D": bones(Xr), "kept 2D": bones(Xk)}, "pulisic": {"all 2D": bones(Pr), "kept 2D": bones(Pk), "hand-marked body": bones(H)}}}
    w = [I["left_wrist"], I["right_wrist"]]; m = (t >= .33) & (t <= .40); hand = w[int(np.nanmean(Xf[m][:, w, 2], axis=0).argmin())]; f = (t >= -.4301) & (t <= -.3299); tt = I["right_toe"]
    out["contact"] = {"ronaldo": {nm: {"planted right toe, -430..-330 ms": hgt(X, [tt], f), "same foot's ankle": hgt(X, [RA], f), "slide of planted toe": slide(X, tt, f), f"planted hand ({C.OURS[hand]}), +330..+400 ms": hgt(X, [hand], m), "slide of planted hand": slide(X, hand, m)} for nm, X in (("fit", Xf), ("per moment, kept 2D", Xk))}}
    f = (o >= -20) & (o <= -14); m = (o >= 16) & (o <= 20); hand = w[int(Q["X"][m][:, w, 2].mean(0).argmin())]; g = o >= 28; body = [I[n] for n in ("left_hip", "right_hip", "left_shoulder", "right_shoulder")]
    out["contact"]["pulisic"] = {nm: {"planted right toe, -20..-14": hgt(X, [tt], f), "same foot's ankle": hgt(X, [RA], f), "slide of planted toe": slide(X, tt, f), f"planted hand ({C.OURS[hand]}), +16..+20": hgt(X, [hand], m), "slide of planted hand": slide(X, hand, m), "hips and shoulders, on his back, +28..+30": hgt(X, body, g)} for nm, X in (("fit", Q["X"]), ("per moment, kept 2D", Pk), ("hand-marked body", H))}
    b = np.array(json.loads((ROOT / "pipeline/ronaldo/auto/speed.json").read_text())["adopted"]["point"]); i0 = int(np.argmin(abs(t))); bp = json.loads((ROOT / "experiments/ball/ball_track/ball.json").read_text())["frames"]; bp = next(q for q in bp if q["offset"] == 0); c = np.array(bp["xyz"]); j0 = int(np.argmin(abs(o)))
    pack = lambda X, b: dict(to_boot_line_cm=round(seg(b, X[RA], X[RT]), 1), to_toe_cm=round(float(np.linalg.norm(b - X[RT]) * 100), 1), to_ankle_cm=round(float(np.linalg.norm(b - X[RA]) * 100), 1), toe_minus_ball_cm=((X[RT] - b) * 100).round(1).tolist())   # noqa: E731
    out["ball"] = {"expected_cm": "11-18 from the ball's centre to the ankle-toe line when the boot touches it (ball radius 11, boot half thickness 0-7)", "ronaldo": {"ball": b.tolist(), "fit": pack(Xf[i0], b), "per moment, kept 2D": pack(Xk[i0], b)}, "pulisic": {"ball": c.tolist(), "ball_sd_m": bp["sd"], "fit": pack(Q["X"][j0], c), "per moment, kept 2D": pack(Pk[j0], c), "hand-marked body": pack(H[j0], c)}}
    # NOT the boot and the ball moving together: the ball is held at its contact point and only the body is moved in time, to show what a wrong contact time would do to the distance above
    out["ronaldo_gap_if_contact_time_is_off_by_ms"] = {str(int(round(x * 1000))): round(seg(b, *F.at(x)[0][[RA, RT]]), 1) for x in np.arange(-.02, .0201, .005)}
    # hand-marked body against the automatic one (agreement only): how much is one constant shift?
    d = (Q["X"] - H) * 100; out["pulisic_vs_hand"] = dict(groups=by_group(np.linalg.norm(d, axis=-1)), median_offset_xyz_cm=np.median(d, axis=(0, 1)).round(1).tolist())
    save("physical", out); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
