"""1. Two bodies from shots with no shot in common (Ronaldo): all ten 2-against-3 splits. Also the three camera pairs of Pulisic (each two pairs SHARE one camera)."""
import itertools
from concurrent.futures import ProcessPoolExecutor
from acc import *

TG = WIN


def one(job):
    ss, smooth = job; P, use = ronaldo(); u = [i for i in use if P[i]["s"] in ss]
    try: at, Xa = TF.start(P, u); F = TF.Fit(P, u, smooth=smooth).run(at, Xa)
    except Exception as e: return ss, None, repr(e), None, None
    n = np.zeros((len(TG), 16), int)                                                       # shots with a kept observation within 22 ms
    for s in ss:
        m = F.S == s
        for i, t in enumerate(TG): n[i] += (F.on[m & (abs(F.t0 - t) <= .022)]).any(0)
    return ss, F.at(TG), F.sd(TG), n, dict(kept=float(F.on.mean()), t=[float(max(F.t0[F.S == s].min() for s in ss)), float(min(F.t0[F.S == s].max() for s in ss))], v=np.linalg.norm(F.at(np.arange(-.1, .101, .005), 1)[:, [RA, RT]], axis=-1).max(0).tolist())


def angles(P, use, ss, X0):
    """Angle between the two lines of sight (0-90 deg) for the widest pair; and the weakest eigenvalue of sum(I - d d')."""
    d = []
    for s in ss: c = np.mean([P[i]["cam"]["position"] for i in use if P[i]["s"] == s], axis=0); v = X0 - c; d.append(v / np.linalg.norm(v))
    a = {f"{SHOTS[p]}+{SHOTS[q]}": float(np.degrees(np.arccos(min(1, abs(d[i] @ d[j]))))) for (i, p), (j, q) in itertools.combinations(enumerate(ss), 2)}
    M = sum(np.eye(3) - np.outer(v, v) for v in d); w, V = np.linalg.eigh(M); return a, float(w[0]), V[:, 0]


def main():
    P, use = ronaldo(); full = tuple(range(5)); splits = [(a, tuple(s for s in full if s not in a)) for a in itertools.combinations(full, 2)]
    sets = [full] + [x for sp in splits for x in sp]
    with ProcessPoolExecutor(12) as ex: R = {r[0]: r[1:] for r in ex.map(one, [(s, 1.) for s in sets])}
    F = R[full][0]; X0 = F[int(np.argmin(abs(TG))), [8, 9]].mean(0); rows = []; pool = {}
    for a, b in splits:
        if R[a][0] is None or R[b][0] is None: rows.append(dict(a=a, b=b, failed=str(R[a][1] or R[b][1]))); continue
        Xa, sa, na, ia = R[a]; Xb, sb, nb, ib = R[b]; lo, hi = max(ia["t"][0], ib["t"][0]) - .011, min(ia["t"][1], ib["t"][1]) + .011; m = (TG >= lo) & (TG <= hi); assert m.all(), (a, b, lo, hi); D = np.linalg.norm(Xa - Xb, axis=-1) * 100
        g = m[:, None] & (na >= 2) & (nb >= 2); Dg = np.where(g, D, np.nan)                 # both sides really see the joint twice: depth is measured, not filled in
        sw = {}
        for c, ch in zip(("legs", "arms"), TF.CH): e1 = np.linalg.norm(Xa[:, ch] - Xb[:, ch], axis=-1).mean(1); e2 = np.linalg.norm(Xa[:, ch] - Xb[:, TF.MIR[ch]], axis=-1).mean(1); sw[c] = float((e2 < e1)[m].mean())
        trans = np.median((Xa - Xb)[m], axis=(0, 1)); rel = (Xa - Xb) - np.median(Xa - Xb, axis=1, keepdims=True); aa, la, ua = angles(P, use, a, X0); ab, lb, ub = angles(P, use, b, X0)
        dd = (Xa - Xb)[m] * 100; along = abs(dd @ ua); perp = np.sqrt(np.maximum((dd ** 2).sum(-1) - along ** 2, 0)); nr = m & (abs(TG) <= .1)
        rows.append(dict(a=[SHOTS[s] for s in a], b=[SHOTS[s] for s in b], span_ms=[round(TG[0] * 1000), round(TG[-1] * 1000)], groups=by_group(D[m]), both_see_twice={**by_group(Dg), "share": float(g.sum() / (m.sum() * 16))}, near_contact=by_group(D[nr]), kick_foot_near=mp(D[nr][:, [RA, RT]]), swapped=sw,
            angle_pair=max(aa.values()), angles_a=aa, angles_b=ab, angle_three_widest=max(ab.values()), eig_a=la, eig_b=lb, along_weak_axis_of_pair=mp(along), across=mp(perp), common_shift_cm=(trans * 100).round(1).tolist(), after_removing_shift=by_group(np.linalg.norm(rel[m], axis=-1) * 100),
            pair_to_full=by_group(np.linalg.norm(Xa - F, axis=-1)[m] * 100), three_to_full=by_group(np.linalg.norm(Xb - F, axis=-1)[m] * 100), formal_sd_pair=mp(sa[m] * 100), formal_sd_three=mp(sb[m] * 100), kept=[ia["kept"], ib["kept"]], peak_ankle_toe=[ia["v"], ib["v"]]))
        pool[a] = D
    ok = [r for r in rows if "failed" not in r]; good = [s for s in sets[1:] if R[s][0] is not None]; dist = lambda f: by_group(np.concatenate([np.linalg.norm(R[s][0] - F, axis=-1) * 100 for s in good if f(s)]))   # noqa: E731
    side = SHOTS.index("side_slow"); q = lambda f: by_group(np.concatenate([v for k, v in pool.items() if f(k)]))   # noqa: E731
    out = dict(splits=rows, overall=q(lambda k: True), side_slow_in_pair=q(lambda k: side in k), side_slow_in_three=q(lambda k: side not in k), pair_angle_over_45=q(lambda k: next(r for r in ok if r["a"] == [SHOTS[s] for s in k])["angle_pair"] >= 45),
        pair_angle_under_45=q(lambda k: next(r for r in ok if r["a"] == [SHOTS[s] for s in k])["angle_pair"] < 45), n_splits=len(ok), failed=[r for r in rows if "failed" in r],
        per_side_to_full=dict(sets_with_side_slow=dist(lambda s: side in s), sets_without=dist(lambda s: side not in s), **{f"{n} shots {w}": dist(lambda s, n=n, w=w: len(s) == n and (side in s) == (w == "with")) for n in (2, 3) for w in ("with", "without")}))
    two = []                                                                                # equal sides: every pair against every other pair with no shot in common; three of the fifteen do without side_slow altogether
    for a, b in itertools.combinations(list(itertools.combinations(full, 2)), 2):
        if set(a) & set(b) or R[a][0] is None or R[b][0] is None: continue
        D = np.linalg.norm(R[a][0] - R[b][0], axis=-1) * 100
        q = lambda s: max(angles(P, use, s, X0)[0].values()); two.append(dict(a=[SHOTS[s] for s in a], b=[SHOTS[s] for s in b], angles=[q(a), q(b)], groups=by_group(D), D=D))   # noqa: E731
    pick = lambda f: by_group(np.concatenate([r["D"] for r in two if f(r)]))                # noqa: E731
    has = lambda r: "side_slow" in r["a"] + r["b"]; out["two_vs_two"] = dict(with_side_slow=pick(has), without_side_slow=pick(lambda r: not has(r)), smaller_angle_under_45=pick(lambda r: min(r["angles"]) < 45), both_over_45=pick(lambda r: min(r["angles"]) >= 45),   # noqa: E731
        splits=[{k: v for k, v in r.items() if k != "D"} for r in two])
    an = np.array([min(r["angles"]) for r in two]); md = [np.array([r["groups"][g][0] for r in two]) for g in ("head/shoulders/hips", "all")]
    from scipy.stats import spearmanr
    out["two_vs_two"]["spearman_angle"] = {g: [round(float(z), 2) for z in spearmanr(an, v)] for g, v in zip(("head/shoulders/hips", "all"), md)}
    if KEEP_PULISIC: out["pulisic_pairs"] = read("disjoint")["pulisic_pairs"]
    else:
        # Pulisic: no disjoint split exists with three cameras
        D = FK.load(); U = {}
        for v in range(3): u = np.isfinite(D["U"]).all(-1); u[:, v] = False; U[v] = FK.fit(D, use=u)["X"]
        full3 = FK.fit(D)["X"]
        pl = {f"without {T.VIEWS[a]} vs without {T.VIEWS[b]} (share {T.VIEWS[3 - a - b]})": by_group(np.linalg.norm(U[a] - U[b], axis=-1) * 100) for a, b in ((0, 1), (0, 2), (1, 2))}
        dv = []
        for v in range(3): d = full3[15, 8] - np.array(D["cams"][15, v]["position"]); dv.append(d / np.linalg.norm(d))
        out["pulisic_pairs"] = dict(compare=pl, overall=by_group(np.concatenate([np.linalg.norm(U[a] - U[b], axis=-1) for a, b in ((0, 1), (0, 2), (1, 2))]) * 100), angle={f"{T.VIEWS[a]}+{T.VIEWS[b]}": float(np.degrees(np.arccos(abs(dv[a] @ dv[b])))) for a, b in ((0, 1), (0, 2), (1, 2))})
    save("disjoint", out)
    for r in rows: print("+".join(r["a"]), "|", r.get("failed") or f"ang {r['angle_pair']:.0f}/{r['angle_three_widest']:.0f} eig {r['eig_a']:.2f}/{r['eig_b']:.2f} all {r['groups']['all']} twice {r['both_see_twice']['all']} share {r['both_see_twice']['share']:.2f} core {r['groups']['head/shoulders/hips']} toes {r['groups']['toes']} kickfoot {r['kick_foot_near']} swap {r['swapped']} shift {r['common_shift_cm']} rel {r['after_removing_shift']['all']} along/across {r['along_weak_axis_of_pair']} {r['across']} sd {r['formal_sd_pair']} span {r['span_ms']} v {r['peak_ankle_toe']}")
    for k in ("overall", "side_slow_in_pair", "side_slow_in_three", "pair_angle_over_45", "pair_angle_under_45", "per_side_to_full", "pulisic_pairs", "two_vs_two"): print(k, out[k])


if __name__ == "__main__": main()
