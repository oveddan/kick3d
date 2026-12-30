"""TEST 2. Ronaldo pitch-level shot: carry from the good frames through the weak / fail ones, score on the stored lines.
Also TEST 1b: how much one or two visible lines help a carried camera (Ronaldo high wide / live, one direction only).
    uv run -q --with matplotlib python experiments/camera/flow/test_pitch_level.py     -> pitch_level.json
"""
import json
import sys

import numpy as np

from flow_camera import *  # noqa: F401,F403
from test_gaps import SHOTS, px_err, points, solved, summary
sys.path.insert(0, str(ROOT / "pipeline/ronaldo"))
from common import feature_residual  # noqa: E402  (pipeline/ronaldo/common.py)
import importlib.util
# solve_shots' own scoring rules, read only
spec = importlib.util.spec_from_file_location("solve_shots", ROOT / "pipeline/ronaldo/solve_shots.py"); ss = importlib.util.module_from_spec(spec); spec.loader.exec_module(ss)


def feats(shot):
    t = json.loads((ROOT / f"pipeline/ronaldo/work/{shot}_track.json").read_text())["frames"]
    return {int(k): {n: np.array(p, float) for n, p in v["features"].items()} for k, v in t.items()}


def score(cam, F, held):
    u = {n: p for n, p in F.items() if n not in held}; h = {n: p for n, p in F.items() if n in held}
    pu, ph = ss.per_feature(cam, u), ss.per_feature(cam, h); ru, rh = ss.rms_of(pu), ss.rms_of(ph)
    return ru, rh, ss.verdict(ru, len(u), rh, ss.spread(u), False), {**pu, **ph}


def line_res(F, names):
    names = [n for n in names if n in F]
    if not names: return None
    pts = {n: F[n][np.linspace(0, len(F[n]) - 1, min(60, len(F[n]))).astype(int)] for n in names}
    return lambda c: np.concatenate([feature_residual(c, n, p) / np.sqrt(len(p)) for n, p in pts.items()])


def table(tracks, F, held, ks):
    out = {}
    for m, t in tracks.items():
        r = [score(t[k], F[k], held) for k in ks if k in t]; h = [x[1] for x in r if x[1] is not None]
        out[m] = dict(frames=len(r), lost_frames=len(ks) - len(r), used_px=summary([x[0] for x in r]), heldout_px=summary(h), heldout_frames=len(h), verdicts={v: sum(x[2] == v for x in r) for v in ("good", "weak", "fail")})
    return out


def pitch_level(mode):
    shot = "ronaldo_pitch_level"; s = SHOTS[shot]; cams, verdict = solved(shot); F = feats("pitch_level"); held = set(ss.HOLDOUT["pitch_level"])
    L = Links(shot, s["video"], mode, float(np.median([kd_of(c) for c in cams.values()])), s["graphics"]); P = points(s["player"]); kw = dict(skips=(1, 5, 25))
    A, B = 3131, 3164
    f, g, d = carry_gap(L, cams[A], A, cams[B], B, **kw)
    early = {k: v[0] for k, v in carry(L, cams[3130], 3130, 3120, **kw).items()}
    from164 = {k: v[0] for k, v in carry(L, cams[B], B, 3120, **kw).items()}
    S = blend_cov(carry(L, cams[A], A, B - 1, **kw), carry(L, cams[B], B, A + 1, **kw), A, B); re = {}      # same cached links as carry_gap
    for k in d:
        lr = line_res(F[k], [n for n in F[k] if n not in held]); re[k] = reanchor(d[k], S[k], lr) if lr else d[k]
    ks = list(range(A + 1, B)); out = {}
    out["gap_3132_3163"] = table(dict(solved=cams, forward=f, backward=g, blend=d, blend_plus_lines=re), F, held, ks)
    out["early_3120_3129"] = table(dict(solved=cams, back_from_3130=early, back_from_3164=from164), F, held, range(3120, 3130))
    late = {k: v[0] for k, v in carry(L, cams[B], B, 3195, **kw).items()}
    out["check_good_3165_3195"] = table(dict(solved=cams, forward=late), F, held, range(3165, 3196))
    out["forward_minus_backward_px"] = {str(k): round(float(px_err(f[k], g[k], P)[1]), 2) for k in ks if k in f and k in g}
    out["blend_minus_solved_px"] = {str(k): round(float(px_err(d[k], cams[k], P)[1]), 2) for k in ks if k in d}
    out["links"] = {str(k): [len(L.get(k, k + 1)[0]), round(relative(*L.get(k, k + 1), cams[k].focal, L.kd)[2], 2)] for k in range(3120, 3195)}
    pf = {}
    for m, t in dict(solved=cams, blend=d).items():
        acc = {}
        for k in ks:
            if k not in t: continue
            for n, v in score(t[k], F[k], held)[3].items(): acc.setdefault(n, []).append(v)
        pf[m] = {n: round(float(np.median(v)), 2) for n, v in acc.items()}
    out["per_feature_median"] = pf
    L.save(); return out, dict(cams=cams, blend=d, early=early, F=F)


def few_lines(shot, view):
    s = SHOTS[shot]; cams, _ = solved(shot); F = feats(view); fr = sorted(cams); P = points(s["player"])
    L = Links(shot, s["video"], "grass", float(np.median([kd_of(c) for c in cams.values()])), s["graphics"]); a = fr[0]
    c = carry(L, cams[a], a, fr[-1], skips=(1,)); out = {}
    for name, names in {"flow_only": [], "one_line": ["goal_line"], "two_lines": ["goal_line", "box_front"]}.items():
        e = []
        for k in fr[1:]:
            if k not in c: continue
            lr = line_res(F[k], names) if names else None
            e.append(px_err(reanchor(*c[k], lr) if lr else c[k][0], cams[k], P)[1])
        out[name] = dict(frames=len(e), lost_frames=len(fr) - 1 - len(e), all=summary(e), last_20=summary(e[-20:]))
    return out


if __name__ == "__main__":
    out = {m: pitch_level(m)[0] for m in ("grass", "all")}
    out["few_lines"] = {v: few_lines("ronaldo_" + v, v) for v in ("live", "high_wide")}
    (CACHE / "pitch_level.json").write_text(json.dumps(out, indent=1))
    for m in ("grass", "all"):
        for g, t in out[m].items():
            if g[:3] in ("gap", "ear", "che"):
                print(m, g); [print("   ", k, v) for k, v in t.items()]
            else: print(m, g, t)
    print(json.dumps(out["few_lines"], indent=1))
