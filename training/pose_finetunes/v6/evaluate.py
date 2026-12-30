"""Measure runs A (v6), B (v6b), C (v7), D (v7one), E (v5again), F (v8, 15 joints) and G (v9, 19 joints) exactly as v5 was measured (training/pose_finetunes/v5/evaluate.py and sides.py, rules unchanged), beside v5, v3, v4, Pose COCO-17 and stock.
    export KICK3D_KEYHELPER=http://127.0.0.1:8797 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v6/evaluate.py ask A|B|C|D|E|F|G     hosted inference; answers are kept in <folder>/work and never asked twice
    $PY training/pose_finetunes/v6/evaluate.py score         no network -> <folder>/results.json for each run, fresh_clip.jpg, and table.json for all"""
import collections, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; V5 = ROOT / "training/pose_finetunes/v5"; argv, sys.argv = sys.argv, ["evaluate.py", "none"]
g = dict(__file__=str(V5 / "evaluate.py"), __name__="v5"); exec(compile((V5 / "evaluate.py").read_text().split("if __name__ ==")[0], "evaluate.py", "exec"), g); E, np, cv2, P, Q = g["E"], g["np"], g["cv2"], g["P"], g["Q"]
F = dict(v6=ROOT / "training/pose_finetunes/v6", v6b=ROOT / "training/pose_finetunes/v6b", v7=ROOT / "training/pose_finetunes/v7", v7one=ROOT / "training/pose_finetunes/v7_onestage", v5again=ROOT / "training/pose_finetunes/v5_repeat", v8=ROOT / "training/pose_finetunes/v8", v9=ROOT / "training/pose_finetunes/v9"); RUN = dict(A="v6", B="v6b", C="v7", D="v7one", E="v5again", F="v8", G="v9"); OLD = ("v5", "v3", "v4", "pose17", "stock")
E.ANS.update({m: f / "work/answers" for m, f in F.items()}, v4=E.ANS["coco17"], pose17=E.ANS["pose_coco17"]); E.HEAD.update({m: "nose" for m in (*F, "v4", "pose17")})
YA = dict({m: V5 / "work/yamal" / m for m in OLD}, **{m: f / "work/yamal" for m, f in F.items()}); J = [s + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left_", "right_")]; other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right")


def ask(m):
    one = E.asker(); E.asker = lambda: one; d = E.load(F[m] / "epochs.json"); d = d.get("parent", d); assert d["status"] == "finished", d["status"]; ids = [x["modelId"] for x in d["models"]]; print(ids); model = ids[0]
    E.HERE, E.W, E.CALLS, E.NEW, E.EPOCHS[m] = F[m], F[m] / "work", F[m] / "work/calls.json", m, "epochs.json"; E.ask()
    E.run("yamal_" + m, model, [(E.enc(cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png")))), YA[m] / (i + ".json")) for i in P])


def yamal(M, new):
    rows, found, half, sw, which, by = [], collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.defaultdict(lambda: [0, 0]); forgiven = collections.defaultdict(list); parts = collections.defaultdict(list)
    for i, p in P.items():
        c, z = np.array(p["crop"][:2]), p["scale"]; b = ((np.array(p["box"]).reshape(2, 2) - c) * z).ravel(); got = {m: E.pick(E.load(YA[m] / (i + ".json")), b) for m in M}; q = Q[i]["joints"]; H = Q[i]["tall"] * z
        for n, j in q.items():
            k = n.replace("big_toe", "toe")
            if j["conf"] < .5 or k.endswith("heel"): continue
            t = (np.array(j["xy"]) - c + .5) * z; rows.append(dict(id=i, joint=k, **{m: None if a is None or k not in a[1] else float(np.linalg.norm(a[1][k] - t) / H * 100) for m, a in got.items()}))
        view = "behind" if q["left_shoulder"]["xy"][0] < q["right_shoulder"]["xy"][0] else "front"
        for m, a in got.items():      # sides.py's rule
            if a is None: continue
            found[m] += 1; half[m] += a[0] > .5; t = {k: (np.array(q[k]["xy"]) - c + .5) * z for k in J if q[k]["conf"] >= .5}; e = lambda k, l: float(np.linalg.norm(a[1][l] - t[k]) / H * 100); u, v = [e(k, k) for k in t], [e(k, other(k)) for k in t]; s = sum(v) < .7 * sum(u)
            forgiven[m] += v if s else u; by[m, view][0] += s; by[m, view][1] += 1; sw[m] += s
            if s: which[m].append(i)
            for part, vit in (("ankle", "ankle"), ("toe", "big_toe")):      # the pair's names are exchanged when the whole picture is (forgiven), or when that alone fits the pair better (best of both)
                w = [[float(np.linalg.norm(a[1][l + part] - ((np.array(q[r + vit]["xy"]) - c + .5) * z)) / H * 100) if l + part in a[1] and q[r + vit]["conf"] >= .5 else None for r, l in (("left_", x), ("right_", y))] for x, y in (("left_", "right_"), ("right_", "left_"))]; ok = [k for k in (0, 1) if w[0][k] is not None and w[1][k] is not None]
                parts[m, part, "named"] += [w[0][k] for k in ok]; parts[m, part, "forgiven"] += [w[int(s)][k] for k in ok]; parts[m, part, "best_of_both"] += min(([v[k] for k in ok] for v in w), key=sum)
    out = dict(what="agreement with ViTPose, NOT truth; it favours every seven-clip run, whose labels came from the same model", pictures=len(P), found=dict(found), kicker_over_05=dict(half), exchanged={m: sw[m] for m in M}, exchanged_by_view={m: {v: "%d of %d" % tuple(by[m, v]) for v in ("behind", "front")} for m in M}, exchanged_which=dict(which), feet={m: {f'{p}_{k}': E.stats(parts[m, p, k]) for p in ('ankle', 'toe') for k in ('named', 'forgiven', 'best_of_both')} for m in M}, shoulders_to_ankles_forgiven={m: E.stats(forgiven[m]) for m in M})
    for k, js in g["GROUPS"].items(): r = [r for r in rows if r["joint"].split("_")[-1] in js]; out[k] = dict({m: E.stats([x[m] for x in r]) for m in M}, **{f"{a}_minus_{b}": E.paired(r, a, b) for a, b in [(new, o) for o in M if o != new]})
    return out


def score():
    new = [m for m in F if len(list((F[m] / "work/yamal").glob("*.json"))) == len(P)]; table = {}
    for m in new:
        rest = [x for x in new if x != m]; E.HERE, E.W, E.CALLS, E.TAG, E.NEW = F[m], F[m] / "work", F[m] / "work/calls.json", "", m; M = ("stock", m, *rest, "v5", "v3", "v4", "pose17"); out = E.measure(M); out["C"] = E.fresh(M); out["C_agreement_with_vitpose"] = y = yamal(M, m)
        out["head_note"] = "B head is not comparable: the nose slot holds the real nose in v5 and every later run, the head centre in v3, v4 and pose17"; med = lambda s: s.get("median") if s["n"] else None
        a, b, r, t = med(out["A"]["upright/ankle/all"][m]), med(out["B"]["shoulders_to_ankles"][m]), out["bunching"]["wrists_and_ankles"][m]["median"], med(out["A"]["upright/toe/all"][m]); w, s = y["exchanged"][m], med(y["shoulders_to_ankles"][m])
        out["pass_marks"] = {k: dict(value=v, met=ok) for k, v, ok in (("ankles <= 4.5", a, a <= 4.5), ("shoulders to ankles <= 6.6", b, b <= 6.6), ("reach 0.90-1.10", r, .9 <= r <= 1.1), ("toes < 27.6", t, None if t is None else t < 27.6), ("yamal exchanged <= 2", w, w <= 2), ("yamal shoulders to ankles <= 2.6", s, s <= 2.6))}; E.dump(F[m] / "results.json", out)
        print("\n##", m, out["pass_marks"])
        for k in ("ankle/all", "ankle/near", "toe/all"): print("A", k, {x: (med(out["A"]["upright/" + k][x]), out["A"]["upright/" + k][x]["n"]) for x in M})
        for k in ("shoulders_to_ankles", "ankles", "toes"): print("B", k, {x: (med(out["B"][k][x]), out["B"][k][x]["n"]) for x in M})
        print("missed", {k: len(v) for k, v in out["missed"].items()}); print("reach", {x: out["bunching"]["wrists_and_ankles"][x]["median"] for x in M}); print("C", out["C"]["counts"])
        for k in ("found", "kicker_over_05", "exchanged", "exchanged_by_view"): print("yamal", k, y[k])
        for k in (*g["GROUPS"], "shoulders_to_ankles_forgiven"): print("yamal", k, {x: (med(y[k][x]), y[k][x]["n"], y[k][x].get("over10")) for x in M})
        if m == new[-1]:
            for x in M: table[x] = dict(pulisic_ankles_hand=med(out["A"]["upright/ankle/all"][x]), pulisic_toes_hand=med(out["A"]["upright/toe/all"][x]), yamal_exchanged=y["exchanged"][x], by_view=y["exchanged_by_view"][x], **{k: med(v) for k, v in y["feet"][x].items()}, pulisic_shoulders_to_ankles=med(out["B"]["shoulders_to_ankles"][x]), reach=out["bunching"]["wrists_and_ankles"][x]["median"], yamal_shoulders_to_ankles=med(y["shoulders_to_ankles"][x]), yamal_forgiven=med(y["shoulders_to_ankles_forgiven"][x]), kicker_over_05_of_30=out["C"]["counts"][x]["kicker_over_05"], kicker_over_005_of_30=out["C"]["counts"][x]["kicker_found_over_005"])
            E.dump(HERE / "table.json", table); [print("TABLE", x, v) for x, v in table.items()]
        print("paired A ankle", {k: v for k, v in out["A"]["upright/ankle/all"].items() if "minus" in k}); print("paired yamal", {k: v for k, v in y["shoulders_to_ankles"].items() if "minus" in k})


if __name__ == "__main__": ask(RUN[argv[2]]) if argv[1] == "ask" else score()
