"""TEST 2c. The stored pitch-level features include board lettering and players' legs. Keep only feature points with grass on
both sides, solve again without the box front line and arc, and use those two (real paint, never fitted) as the judge.
    uv run -q --with matplotlib python experiments/camera/flow/test_clean.py     -> clean.json, clean_cameras.json
"""
from test_lever import *  # noqa: F401,F403

GROUND = {"goal_line", "six_front", "six_right", "six_left", "box_front", "box_left", "box_right", "touch_left", "touch_right", "halfway", "arc", "centre_circle"}


def on_grass(im, p, off=9):
    """True where the picture is grass-coloured a little above AND below, or left AND right of, the point (paint on grass, not boards or legs)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV); g = (hsv[..., 0] >= 28) & (hsv[..., 0] <= 60) & (hsv[..., 1] > 90) & (hsv[..., 2] > 35)
    q = np.round(p).astype(int); x = np.clip(q[:, 0], 0, 1919); at = lambda dy, dx=0: g[np.clip(q[:, 1] + dy, 0, 1079), np.clip(x + dx, 0, 1919)]
    return (at(-off) & at(off)) | (at(0, -off * 2) & at(0, off * 2))


def clean(F, video, least=8, share=0.6):
    out, frac = {}, {}
    for k, f in F.items():
        out[k] = {}; im = video.get(k)
        for n, p in f.items():
            if n not in GROUND: out[k][n] = p; continue
            ok = on_grass(im, p); frac.setdefault(n, []).append(float(ok.mean()))
            if ok.sum() >= least and ok.mean() >= share: out[k][n] = p[ok]
    return out, {n: dict(frames=len(v), median_share_on_grass=round(float(np.median(v)), 2), frames_kept=sum(n in out[k] for k in out)) for n, v in frac.items()}


if __name__ == "__main__":
    out = {"share_on_grass": {}}; vid = Video(ROOT / "video/Nt8198a0acA/source.f616.mp4")
    for view in ("live", "high_wide", "pitch_level"):
        F0 = feats(view); C, sh = clean(F0, vid); out["share_on_grass"][view] = sh; print(view, json.dumps(sh))
    F = C; shot = "ronaldo_pitch_level"; s = SHOTS[shot]; cams, verdict = solved(shot); fr = sorted(cams); lever = json.loads((CACHE / "lever.json").read_text())["flow_lever_m"]
    good = [k for k in fr if verdict[k] == "good"]
    out["frames_called_good"] = dict(n=len(good), with_halfway_or_touch_on_grass=sum(bool({"halfway", "touch_left"} & set(F[k])) for k in good), used_features_left={k: sorted(F[k]) for k in good[::6]})
    judge = {"box_front", "arc"}; held = judge | {"crossbar"}
    nj = [k for k in fr if judge & set(F[k])]; print("frames with judge", nj)
    tr = {"stored_solve": cams}
    for name, L in (("near_lines_fixed", 0.0), ("near_lines_lever", lever), ("near_lines_free_lever", None)):
        c, piv, k2, l2 = lever_solve(fr, F, held, cams, L); tr[name] = c; out[name] = dict(pivot=piv.round(3).tolist(), kd=round(k2, 4), lever_m=round(l2, 3)); print(name, out[name])
    c, piv, k2, l2 = lever_solve(fr, F, {"crossbar"}, cams, lever); tr["all_clean_lever"] = c; out["all_clean_lever"] = dict(pivot=piv.round(3).tolist(), kd=round(k2, 4), lever_m=round(l2, 3)); print("all_clean", out["all_clean_lever"])
    # carry across 3132-3163 from the clean solves
    LG, LA = (Links(shot, s["video"], m, kd_of(cams[3131]), s["graphics"]) for m in ("grass", "all")); P = points(s["player"]); out["carry"] = {}
    for name in ("near_lines_lever", "all_clean_lever"):
        C0 = tr[name]; LG.kd = LA.kd = kd_of(C0[3131]); A, B = 3131, 3164
        f = carry_lever(LG, LA, C0[A], A, B - 1, lever, skips=(1, 5, 25)); g = carry_lever(LG, LA, C0[B], B, A + 1, lever, skips=(1, 5, 25)); d = {}
        for k in range(A + 1, B):
            if k not in f or k not in g: continue
            t = (k - A) / (B - A); d[k] = add(f[k], t * delta(f[k], g[k]), (1 - t) * f[k].position + t * g[k].position)
        e = carry_lever(LG, LA, C0[3130], 3130, 3120, lever, skips=(1, 5, 25)); tr["carried_from_" + name] = d | e
        out["carry"][name] = dict(lost_frames=B - A - 1 - len(d), forward_minus_backward_px=summary([px_err(f[k], g[k], P)[1] for k in d]), blend_minus_solve_px=summary([px_err(d[k], C0[k], P)[1] for k in d]))
        print(name, out["carry"][name])
    LG.save(); LA.save()

    def tab(ks):
        r = {}
        for n, t in tr.items():
            j, u = [], []
            for k in ks:
                if k not in t: continue
                e = ss.per_feature(t[k], F[k]); j += [e[x] for x in judge if x in e]; u.append(ss.rms_of({x: v for x, v in e.items() if x not in held}))
            r[n] = dict(near_lines_px=summary(u) if u else None, box_front_and_arc_px=summary(j) if j else None, n=len(j))
        return r
    out["table_gap_3132_3163"], out["table_all"], out["table_early"] = tab(range(3132, 3164)), tab(fr), tab(range(3120, 3130))
    for g in ("table_gap_3132_3163", "table_all", "table_early"): print(g); [print("   ", n, v) for n, v in out[g].items()]
    out["versus_stored_at_player_px"] = {n: summary([px_err(t[k], cams[k], P)[1] for k in t]) for n, t in tr.items() if n != "stored_solve"}; print(out["versus_stored_at_player_px"])
    J = lambda c: dict(position=c.position.tolist(), rotation=c.rotation.tolist(), focal=c.focal, k1=c.k1)
    (CACHE / "clean_cameras.json").write_text(json.dumps({n: {str(k): J(c) for k, c in sorted(t.items())} for n, t in tr.items() if n in ("all_clean_lever", "carried_from_all_clean_lever")}))
    (CACHE / "clean.json").write_text(json.dumps(out, indent=1))
