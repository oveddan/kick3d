"""TEST 2b. Pitch-level shot with a lens that sits ahead of the pan axis.
  1. the lever from flow alone (tracked grass and stands, no lines)
  2. carry with that lever through the weak frames, scored on the stored lines
  3. the line solve itself redone with position = pivot + lever * viewing direction (same features, same held-out ones)
    uv run -q --with matplotlib python experiments/camera/flow/test_lever.py     -> lever.json, lever_cameras.json
"""
from test_pitch_level import *  # noqa: F401,F403
from test_translation import pair
from scipy.optimize import least_squares


def lever_solve(frames, F, held, cams, lever=None):
    """Joint solve: shared pivot, kd (and lever if None), rotation + focal per frame. Returns cameras, pivot, kd, lever."""
    ff = [ss.thin(F[k], held) for k in frames]; n = len(frames); c0 = cams[frames[0]]; L0 = 0.0 if lever is None else lever
    x0 = np.concatenate([c0.position - L0 * np.mean([cams[k].rotation[2] for k in frames], 0), [kd_of(c0), L0]] + [np.r_[np.log(cams[k].focal), rotvec(cams[k].rotation)] for k in frames])

    def cam(x, i):
        L = x[4] if lever is None else lever; R = rodrigues(x[6 + 4 * i:9 + 4 * i]); f = np.exp(x[5 + 4 * i])
        return Camera(f, R, x[:3] + L * R[2], SIZE, x[3] * f * f / 1e6)
    feat_res = ss.feat_res; res = lambda x: np.concatenate([feat_res(cam(x, i), f) for i, f in enumerate(ff)])
    m = [len(feat_res(cams[k], f)) for k, f in zip(frames, ff)]; sp = np.zeros((sum(m), len(x0)), bool); r = 0
    for i, j in enumerate(m): sp[r:r + j, :5] = 1; sp[r:r + j, 5 + 4 * i:9 + 4 * i] = 1; r += j
    fit = least_squares(res, x0, x_scale="jac", loss="soft_l1", f_scale=1.0, jac_sparsity=sp, max_nfev=200)
    return {k: cam(fit.x, i) for i, k in enumerate(frames)}, fit.x[:3], float(fit.x[3]), float(fit.x[4]) if lever is None else lever


if __name__ == "__main__":
    shot = "ronaldo_pitch_level"; s = SHOTS[shot]; cams, verdict = solved(shot); F = feats("pitch_level"); held = set(ss.HOLDOUT["pitch_level"])
    kd = float(np.median([kd_of(c) for c in cams.values()])); LG, LA = (Links(shot, s["video"], m, kd, s["graphics"]) for m in ("grass", "all"))
    out = {}
    # 1 lever from flow: movement projected on the change of viewing direction
    num = den = 0; rows = []
    for a, b in [(3131, 3136), (3131, 3141), (3139, 3164), (3144, 3164), (3149, 3164), (3154, 3164), (3121, 3126), (3126, 3131)]:
        r = pair(LG, LA, cams[a], a, b, kd)
        if not r: continue
        x = relative(*LA.get(a, b), cams[a].focal, kd)[0]; dz = (rodrigues(x[:3]) @ cams[a].rotation)[2] - cams[a].rotation[2]; mv = np.array(r["move_m"])
        rows.append(dict(a=a, b=b, move_cm=(mv * 100).round(1).tolist(), turn_deg=round(float(np.degrees(np.linalg.norm(dz))), 2), lever_m=round(float(mv @ dz / (dz @ dz)), 2), across_cm=round(float(np.linalg.norm(mv - dz * (mv @ dz) / (dz @ dz)) * 100), 1)))
        num += mv @ dz; den += dz @ dz; print(rows[-1])
    lever = float(num / den); out["flow_lever_m"] = round(lever, 3); out["flow_lever_pairs"] = rows; print("lever from flow", lever)
    # 3 line solve
    fr = sorted(cams); tr = {"stored_solve": cams}
    for name, L in (("fixed_again", 0.0), ("flow_lever", lever), ("free_lever", None)):
        c, piv, k2, l2 = lever_solve(fr, F, held, cams, L); tr[name] = c
        out["solve_" + name] = dict(pivot=piv.round(3).tolist(), kd=round(k2, 4), lever_m=round(l2, 3)); print(name, out["solve_" + name])
    groups = {"all_3120_3195": fr, "early_3120_3129": range(3120, 3130), "gap_3132_3163": range(3132, 3164), "late_3165_3195": range(3165, 3196)}
    out["line_solve"] = {g: table(tr, F, held, ks) for g, ks in groups.items()}
    # 2 carry with the lever, from anchors of the stored solve and of the lever solve
    P = points(s["player"]); kw = dict(skips=(1, 5, 25)); out["carry"] = {}; A, B = 3131, 3164
    best = {}
    for name, C0 in (("anchors_stored_solve", cams), ("anchors_lever_solve", tr["flow_lever"])):
        LG.kd = LA.kd = kd_of(C0[A])
        f = carry_lever(LG, LA, C0[A], A, B - 1, lever, **kw); g = carry_lever(LG, LA, C0[B], B, A + 1, lever, **kw); d = {}
        for k in range(A + 1, B):
            if k in f and k in g:
                t = (k - A) / (B - A); d[k] = add(f[k], t * delta(f[k], g[k]), (1 - t) * f[k].position + t * g[k].position)
        e = carry_lever(LG, LA, C0[3130], 3130, 3120, lever, **kw)
        out["carry"][name] = dict(gap_3132_3163=table(dict(anchor_solve=C0, forward=f, backward=g, blend=d), F, held, range(A + 1, B)),
                                  early_3120_3129=table(dict(anchor_solve=C0, back_from_3130=e), F, held, range(3120, 3130)),
                                  forward_minus_backward_px={str(k): round(float(px_err(f[k], g[k], P)[1]), 2) for k in d},
                                  blend_minus_lever_solve_px=summary([px_err(d[k], tr["flow_lever"][k], P)[1] for k in d]) if d else None)
        best[name] = d | e
    out["lever_solve_minus_stored_px"] = summary([px_err(tr["flow_lever"][k], cams[k], P)[1] for k in fr])
    LG.save(); LA.save()
    J = lambda c: dict(position=c.position.tolist(), rotation=c.rotation.tolist(), focal=c.focal, k1=c.k1)
    (CACHE / "lever_cameras.json").write_text(json.dumps({n: {str(k): J(c) for k, c in sorted(t.items())} for n, t in dict(lever_solve=tr["flow_lever"], carried=best["anchors_lever_solve"], carried_from_stored=best["anchors_stored_solve"]).items()}))
    (CACHE / "lever.json").write_text(json.dumps(out, indent=1))
    for g, t in list(out["line_solve"].items()) + [(n + " " + g, t) for n, c in out["carry"].items() for g, t in c.items() if g[:3] in ("gap", "ear")]:
        print("#", g); [print("   ", k, v["frames"], "used", v["used_px"], "held", v["heldout_px"], v["verdicts"]) for k, v in t.items()]
    print({n: (c["forward_minus_backward_px"], c["blend_minus_lever_solve_px"]) for n, c in out["carry"].items()}, out["lever_solve_minus_stored_px"])
