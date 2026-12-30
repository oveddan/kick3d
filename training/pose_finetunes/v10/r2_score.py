"""Score the second round exactly as before (evaluate.py and checked.py, rules unchanged), and read each model against the range of the four identical trainings c, c2, c3, c4.
    export KICK3D_KEYHELPER=http://127.0.0.1:8796 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v10/r2_score.py ask RUN ...      213 calls a model; answers are kept in work/ and never asked twice
    $PY training/pose_finetunes/v10/r2_score.py score            no network -> r2_results.json, r2_checked_his.json, r2_checked_fixed.json, r2_table.json; the files of a to d are not touched"""
import contextlib, io, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; argv = sys.argv; SAME = ["c", "c2", "c3", "c4"]; NEW = ["R1", "R2", "R3", "RM1", "RM2", "M1", "M2", "L1", "L2", "X1", "X2", "E1", "E2", "K1", "K2", "H1", "H2", "c_s", "c2_s", "c3_s", "c4_s"]


def module(name, args): sys.argv = [name, *args]; g = dict(__file__=str(HERE / name), __name__="part"); exec(compile((HERE / name).read_text().split("\nif __name__ ==")[0], name, "exec"), g); return g


def ask(runs):
    ev, ch = module("evaluate.py", ["score"]), module("checked.py", ["score", "his", "d"]); E = ev["E"]; one = E.asker(); E.asker = ch["E"].asker = lambda: one
    for m in runs: E.ANS[m], ev["YA"][m], E.HEAD[m], E.EPOCHS[m] = HERE / "work" / m / "answers", HERE / "work" / m / "yamal", "nose", "epochs_%s.json" % m; ev["ask"](m); E.asker = lambda: one; ch["ask"](m)


def score():
    ev = module("evaluate.py", ["score"]); E, v = ev["E"], ev["v"]; have = [m for m in SAME + NEW if (HERE / "work" / m / "yamal").exists() and len(list((HERE / "work/checked" / m / "hand").glob("*.json"))) == 36]; M = ("stock", "v7", "a", "b", "d", *have)
    for m in have: E.ANS[m], ev["YA"][m], E.HEAD[m] = HERE / "work" / m / "answers", HERE / "work" / m / "yamal", "nose"
    E.HERE, E.W, E.TAG, E.NEW = HERE, HERE / "work", "_r2", have[-1]; o, y, f = E.measure(M), v["yamal"](M, have[-1]), E.fresh(M); E.dump(HERE / "r2_results.json", dict(measure=o, yamal=y, found=f["counts"])); C = {}
    for w in ("his", "fixed"):
        ch = module("checked.py", ["score", w, "d"]); ch["MODELS"][:] = ["vitpose", "stock", "runC", "a", "b", "d", *have]; ch["E"].dump = lambda p, x, w=w: C.__setitem__(w, x)
        with contextlib.redirect_stdout(io.StringIO()): ch["score"]()
        E.dump(HERE / ("r2_checked_%s.json" % w), C[w])
    h, hy, fy = C["his"]["hand_marked_36"], C["his"]["clips"]["yamal"], C["fixed"]["clips"]["yamal"]; r = lambda m: "runC" if m == "v7" else m; T = {}
    def add(name, get, count, decides=False, up=False): T[name] = dict(values={r(m): get(m) for m in M}, count=count, decides=decides, up=up)
    add("Pulisic front ankles by hand, median (24)", lambda m: o["A"]["upright/ankle/all"][m]["median"], 0, True); add("same, over 10", lambda m: o["A"]["upright/ankle/all"][m]["over10"], 1)
    add("36 hand-marked, ankles, median (69)", lambda m: h["all"]["ankles"][r(m)]["median"], 0); add("36 hand-marked, ankles, over 10", lambda m: h["all"]["ankles"][r(m)]["over10"], 1, True)
    for s in ("front", "live", "side"): add("of these %s, over 10" % s, lambda m: h[s]["ankles"][r(m)]["over10"], 1)
    add("Pulisic front, shoulders to ankles, median (324)", lambda m: o["B"]["shoulders_to_ankles"][m]["median"], 0); add("Pulisic front, shoulders to ankles, over 10", lambda m: o["B"]["shoulders_to_ankles"][m]["over10"], 1, True)
    for k, q in (("25 Yamal, his labels", hy), ("25 Yamal, fixed labels", fy)):
        add(k + ", shoulders to ankles, median (%d)" % q["seen_all"]["shoulders_to_ankles"]["runC"]["n"], lambda m: q["seen_all"]["shoulders_to_ankles"][r(m)]["median"], 0); add(k + ", shoulders to ankles, over 10", lambda m: q["seen_all"]["shoulders_to_ankles"][r(m)]["over10"], 1, k.endswith("his labels")); add(k + ", ankles, over 10", lambda m: q["seen_all"]["ankles"][r(m)]["over10"], 1); add(k + ", swapped", lambda m: len(q["swapped"].get(r(m), [])), 1)
    add("44 Yamal, swapped", lambda m: y["exchanged"][m], 1, True); add("44 Yamal against ViTPose, median (502)", lambda m: y["shoulders_to_ankles"][m]["median"], 0); add("44 Yamal against ViTPose, over 10", lambda m: y["shoulders_to_ankles"][m]["over10"], 1); add("kicker over 0.5, of 30", lambda m: f["counts"][m]["kicker_over_05"], 1, False, True)
    for k in ("over_40", "rest"): add("lean %s, ankles, median (%d)" % (k, h["by_lean"][k]["ankles"]["runC"]["n"]), lambda m: h["by_lean"][k]["ankles"][r(m)]["median"], 0); add("lean %s, ankles, over 10" % k, lambda m: h["by_lean"][k]["ankles"][r(m)]["over10"], 1)
    S = [m for m in SAME if m in have]; D = ["runC", "a", "b", "c", "d"]; side = lambda z, x, up: "" if min(x) <= z <= max(x) else "+" if (z < min(x)) != up else "-"
    for n, t in T.items():
        v = t["values"]; A, B = [v[m] for m in S], [v[m] for m in D]; t["range_identical"], t["range_other_data"] = [min(A), max(A)], [min(B), max(B)]; t["against"] = {m: dict(zip(("identical", "other_data"), (side(z, A, t["up"]), side(z, B, t["up"])))) for m, z in v.items() if m not in (*S, *D, "stock")}      # + better, - worse, empty inside
        print(("* " if t["decides"] else "  ") + n, "| stock", v["stock"], "| other data", *(v[m] for m in D), "| identical", *A, "|", *("%s %s%s" % (m, v[m], "" if q["identical"] != q["other_data"] or not q["identical"] else q["identical"] * 2) for m, q in t["against"].items()))
    E.dump(HERE / "r2_table.json", T); print("swapped of 44", dict(y["exchanged_which"])); print("vitpose hand", h["all"]["ankles"]["vitpose"], {k: h["by_lean"][k]["ankles"]["vitpose"] for k in ("over_40", "rest")})


if __name__ == "__main__": ask(argv[2:]) if argv[1] == "ask" else score()
