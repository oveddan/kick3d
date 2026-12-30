"""Measure v5 as v1, v2 and v3 were measured (training/pose_finetunes/v3/evaluate.py, rules unchanged), plus agreement with ViTPose on the 44 Yamal test pictures.
    export KICK3D_KEYHELPER=http://127.0.0.1:8797 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v5/evaluate.py ask       hosted inference; answers are kept in work/answers and never asked twice
    $PY training/pose_finetunes/v5/evaluate.py score     no network -> results.json, fresh_clip.jpg"""
import importlib.util as U, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; what = sys.argv[1]; sys.argv = ["evaluate.py", what, "v5"]
spec = U.spec_from_file_location("v3_evaluate", ROOT / "training/pose_finetunes/v3/evaluate.py"); E = U.module_from_spec(spec); spec.loader.exec_module(E)
import cv2, numpy as np     # noqa: E402
V3 = E.HERE; E.HERE, E.W, E.CALLS, E.TAG = HERE, HERE / "work", HERE / "work/calls.json", ""
E.ANS["v5"], E.EPOCHS["v5"], E.HEAD["v5"] = HERE / "work/answers", "epochs.json", "nose"
MODELS = dict(v5=None, v3="3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t2", v4="3d-sports/kick-pose-v4-1-rfdetr-keypoint-preview-t1", pose17="3d-sports/kick-pose-v4-1-rfdetr-keypoint-two-stage-t2", stock=E.STOCK); YA = HERE / "work/yamal"
P = {p["id"]: p for p in E.load(ROOT / "training/labels/pictures.json")["pictures"] if p["clip"] == "yamal"}; Q = {q["id"]: q for q in E.load(ROOT / "training/labels/proposals.json")["pictures"] if q["clip"] == "yamal"}
GROUPS = dict(arms=("shoulder", "elbow", "wrist"), hips=("hip",), knees=("knee",), ankles=("ankle",), toes=("toe",), shoulders_to_ankles=("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))


def ask():
    one = E.asker(); E.asker = lambda: one      # the SDK can be loaded once per process
    E.ask(); MODELS["v5"] = E.load(HERE / "epochs.json")["models"][0]["modelId"]
    for m, model in MODELS.items(): E.run("yamal_" + m, model, [(E.enc(cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png")))), YA / m / (i + ".json")) for i in P])


def yamal():
    """Distance to ViTPose's points (body: ViTPose+ huge; toes: whole-body ViTPose), % of his height. Points it scored under 0.5 are left out. Agreement, not truth."""
    rows, found = [], {m: 0 for m in MODELS}
    for i, p in P.items():
        c, z = np.array(p["crop"][:2]), p["scale"]; b = (np.array(p["box"]).reshape(2, 2) - c) * z; got = {m: E.pick(E.load(YA / m / (i + ".json")), b.ravel()) for m in MODELS}
        for m in MODELS: found[m] += got[m] is not None
        for n, j in Q[i]["joints"].items():
            k = n.replace("big_toe", "toe")
            if j["conf"] < .5 or k.endswith("heel"): continue
            t = (np.array(j["xy"]) - c + .5) * z; rows.append(dict(id=i, joint=k, **{m: None if g is None or k not in g[1] else float(np.linalg.norm(g[1][k] - t) / (Q[i]["tall"] * z) * 100) for m, g in got.items()}))
    pairs = (("v5", "stock"), ("v5", "v3"), ("v3", "stock"), ("v4", "stock"), ("pose17", "stock"), ("v5", "pose17")); out = dict(what="agreement with ViTPose, NOT truth; it favours v5, whose labels came from the same model", pictures=len(P), found=found, points_left_out_under_05=sum(j["conf"] < .5 for q in Q.values() for n, j in q["joints"].items() if "heel" not in n))
    for g, js in GROUPS.items():
        r = [r for r in rows if r["joint"].split("_")[-1] in js]; out[g] = dict({m: E.stats([x[m] for x in r]) for m in MODELS}, **{f"{a}_minus_{b}": E.paired(r, a, b) for a, b in pairs})
    E.dump(HERE / "work/points_yamal.json", rows); return out


# v4: Preview, COCO-17, default start. pose17: RF-DETR Pose Medium, COCO-17.
def vitpose():
    """ViTPose+ huge on the same 24 front-angle ankles with the same marks (upright picture, stored answers)."""
    V = E.load(ROOT / "pipeline/vitpose/predictions.json")["models"]["huge"]["pictures"]; H = E.load(ROOT / "handmarks/score/predictions.json")["pictures"]; e = []
    for i in H:
        if not i.startswith("front"): continue
        K = E.load(ROOT / "handmarks/marks" / (i + ".json"))["blind"]["marks"]; xy = V[i]["upright"]; xy = xy.get("xy") or xy.get("keypoints") if isinstance(xy, dict) else xy
        for s, k in (("left", 15), ("right", 16)):
            q = K[s + "_ankle"]
            if q["status"] == "placed": e.append((abs(H[i]["offset"]) <= 6, float(np.linalg.norm(np.array(xy[k][:2]) - [q["x"], q["y"]]) / H[i]["H_px"] * 100)))
    return dict(A_ankles_all=E.stats([x for _, x in e]), A_ankles_near=E.stats([x for n, x in e if n]), note="given the player's box; the RF-DETR models find him themselves")


def score():
    M = ("stock", "v5", "v3", "laptop", "app", "v2", "v1"); out = E.measure(M); out["C"] = E.fresh([m for m in M if m != "laptop"]); out["C_agreement_with_vitpose"] = yamal(); out["vitpose_huge"] = vitpose()
    out["head_note"] = "B head is not comparable: v5's nose slot holds the real nose, v2's and v3's the head centre"; E.dump(HERE / "results.json", out)
    med = lambda s: "%s (%s)" % (s.get("median"), s["n"])
    for k in ("upright/ankle/all", "upright/ankle/near", "upright/toe/all"): print("A", k, {m: med(out["A"][k][m]) for m in M})
    for k in ("arms", "hips", "knees", "ankles", "toes", "shoulders_to_ankles"): print("B", k, {m: med(out["B"][k][m]) for m in M})
    print("reach", {m: out["bunching"]["wrists_and_ankles"][m] for m in M}); print("C", out["C"]["counts"])
    for a, k in (("A", "upright/ankle/all"), ("A", "upright/toe/all"), ("B", "shoulders_to_ankles")): print(k, {q: v for q, v in out[a][k].items() if q.startswith("v5_minus")})
    print("vitpose", out["vitpose_huge"]); [print("yamal", k, v) for k, v in out["C_agreement_with_vitpose"].items()]


if __name__ == "__main__": dict(ask=ask, score=score)[what]()
