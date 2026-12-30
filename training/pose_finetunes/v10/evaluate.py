"""Score both trainings exactly as run C was scored (training/pose_finetunes/v6/evaluate.py, rules unchanged), run C, stock and v5 beside them. Then checked.py for part A.
    export KICK3D_KEYHELPER=http://127.0.0.1:8798 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v10/evaluate.py ask a|b ; $PY training/pose_finetunes/v10/evaluate.py score      -> results.json (stays a and b)
    ... ask c ; ... score c      -> results_c.json (the same, with c)
    ... ask d ; ... score d      -> results_d.json (with c and d, and d2 if it was asked)"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; mine = sys.argv; V6 = ROOT / "training/pose_finetunes/v6/evaluate.py"; sys.argv = ["evaluate.py", "none", "none"]
v = dict(__file__=str(V6), __name__="v6"); exec(compile(V6.read_text().split("\nif __name__ ==")[0], "evaluate.py", "exec"), v); E, YA, P, cv2 = v["E"], v["YA"], v["P"], v["cv2"]
for m in ("a", "b", "c", "d", "d2"): E.ANS[m] = HERE / "work" / m / "answers"; YA[m] = HERE / "work" / m / "yamal"; E.HEAD[m] = "nose"; E.EPOCHS[m] = "epochs_%s.json" % m


def ask(m):
    one = E.asker(); E.asker = lambda: one; E.HERE, E.CALLS, E.NEW = HERE, HERE / "work/calls.json", m; d = E.load(HERE / E.EPOCHS[m])["parent"]; assert d["status"] == "finished"; E.ask()
    E.run("yamal_" + m, d["models"][0]["modelId"], [(E.enc(cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png")))), YA[m] / (i + ".json")) for i in P])


def score(final=""):
    NEW = dict(c=["a", "b", "c"], d=["a", "b", "c", "d"] + ["d2"] * YA["d2"].exists()).get(final, ["a", "b"]); out = {}; med = lambda s: s.get("median"); M = ("stock", "v7", *NEW, "v5"); E.HERE, E.W, E.TAG = HERE, HERE / "work", ""
    for m in NEW:
        E.NEW = m; o = E.measure(M); y = v["yamal"](M, m); f = E.fresh(M); out[m] = dict(measure=o, yamal=y, found=f["counts"])
        out[m]["against_run_C"] = {k: E.paired(r, m, "v7") if not final else {x: E.paired(r, m, x) for x in ("v7", *NEW) if x != m and (final == "d" or x in ("v7", "a", "b"))} for k, r in (("pulisic_ankles_hand", [r for r in E.load(E.W / "points.json")["A"] if r["view"] == "upright" and r["joint"].endswith("ankle")]), ("pulisic_shoulders_to_ankles", [r for r in E.load(E.W / "points.json")["B"] if r["joint"] not in ("head", "neck", "left_toe", "right_toe")]))}
    o, y, f = out["a"]["measure"], out["a"]["yamal"], out["a"]["found"]
    out["table"] = {m: dict(pulisic_ankles_hand=o["A"]["upright/ankle/all"][m], pulisic_shoulders_to_ankles=o["B"]["shoulders_to_ankles"][m], reach=o["bunching"]["wrists_and_ankles"][m]["median"], yamal_swapped_of_44=y["exchanged"][m], yamal_swapped_which=y["exchanged_which"].get(m), yamal_shoulders_to_ankles=y["shoulders_to_ankles"][m], yamal_ankles_forgiven=y["feet"][m]["ankle_forgiven"], kicker_over_05_of_30=f[m]["kicker_over_05"]) for m in M}
    fresh = HERE / "fresh_clip.jpg"; fresh.replace(HERE / ("fresh_clip_%s.jpg" % final)) if final else None      # the sheet shows stock and the last model
    E.dump(HERE / ("results_%s.json" % final if final else "results.json"), out); [print(m, r) for m, r in out["table"].items()]; print({m: out[m]["against_run_C"] for m in NEW}); print({m: {k: q for k, q in out[m]["yamal"]["shoulders_to_ankles"].items() if "minus_v7" in k} for m in NEW})


if __name__ == "__main__": ask(mine[2]) if mine[1] == "ask" else score("".join(mine[2:]))
