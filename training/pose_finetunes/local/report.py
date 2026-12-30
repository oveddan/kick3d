"""Scores the finished local models once with training/pose_finetunes/v2/evaluate.py's own rules (measure A: 12 hand-marked pictures; B; reach), collects
every run and draws the curves. No training, no network.   .venv/bin/python -B report.py   -> results.json, curves.jpg"""
from common import *
import importlib.util
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RUNS = [r for r in ("e1", "e2", "e2_scratch", "e3", "e3_low") if (W / "runs" / r / "watch.json").exists()]


def finals():
    sp = importlib.util.spec_from_file_location("v2_evaluate", V2 / "evaluate.py"); E = importlib.util.module_from_spec(sp); sp.loader.exec_module(E)
    old = dict(E.ANS); ms = [d.name for d in sorted((W / "answers").iterdir()) if (d / "turned").exists()]
    E.W = W / "scored"; E.ANS = {**old, **{m: W / "answers" / m for m in ms}}; E.HEAD.update({m: "nose" for m in ms}); o = E.measure(("stock", "v1", "v2", *ms))
    return {m: dict(A_ankles=o["A"]["upright/ankle/all"][m], A_ankles_near_contact=o["A"]["upright/ankle/near"][m], A_toes=o["A"]["upright/toe/all"][m],
                    B={g: o["B"][g][m] for g in ("arms", "hips", "knees", "ankles", "shoulders_to_ankles")}, reach=o["bunching"]["wrists_and_ankles"][m]) for m in ("stock", "v1", "v2", *ms)}


def hosted_curves():
    """Box score on the validation pictures per epoch, as stored from five earlier hosted runs of the same model type (other joints and pictures)."""
    out = {}
    for f in sorted((ROOT / "training/exp_unlabelled/runs").glob("epochs_*.json")):
        d = load(f); out[f.stem[7:]] = dict(map50=[e["map50"] for e in d["epochs"]], loss_bbox=[round(e["nativeMetrics"]["loss_bbox"], 3) for e in d["epochs"]], loss_keypoints_nll=[round(e["nativeMetrics"]["loss_keypoints_nll"], 3) for e in d["epochs"]])
    return out


def main():
    R = {r: load(W / "runs" / r / "watch.json") for r in RUNS}; e0 = load(W / "e0.json")
    for k in ("v2_20_joints", "v1_16_joints"): e0[k]["same_shape_but_changed"] = {"count": len(e0[k]["same_shape_but_changed"]), "what": "class rows moved to the new class slot; the three uncertainty rows of each joint output set to zero"}
    H = hosted_curves(); out = dict(units="errors: median, % of his height; reach and slopes: 1 = right", E0=e0, runs=R, finished_models=finals(), hosted_earlier_runs=H, added_joints={f.stem: load(f) for f in sorted(W.glob("*twins*.json"))}, gpu_against_cpu=load(W / "device.json"),
               status=dict(e0="done", e1="done", e2="done, 24 epochs not 50", e2_scratch="stopped by request after 3 of 6 epochs", e3="not run", e3_low="not run")); dump(HERE / "results.json", out)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); col = dict(e2="#c0392b", e3="#1f77b4", e3_low="#2e8b57", e2_scratch="#888888"); nm = dict(e2="v2 recipe, from stock weights", e3="slow except joint parts", e3_low="everything 10x slower", e2_scratch="v2 recipe, random start")
    for r in RUNS:
        if r == "e1": continue
        P = [(e["epoch"], e["ema"]["B"], e["ema"]["train"]) for e in R[r]["epochs"] if "ema" in e]; x = [p[0] for p in P]
        for a, k in ((ax[0], "error"), (ax[1], "reach")):
            a.plot(x, [p[1][k] for p in P], "o-", color=col[r], lw=2.4, ms=5, label=nm[r] + ", unseen angle")
            if r != "e2_scratch": a.plot(x, [p[2][k] for p in P], "--", color=col[r], lw=1.4, alpha=.7, label=nm[r] + ", own training pictures")
        ax[2].plot([e["epoch"] for e in R[r]["epochs"] if e["val"]], [e["val"]["mAP_50"] * 100 for e in R[r]["epochs"] if e["val"]], "o-", color=col[r], ms=4, lw=2, label="local: " + nm[r])
    for i, (k, h) in enumerate(H.items()): ax[2].plot(range(1, len(h["map50"]) + 1), h["map50"], color="#e69f00", lw=1.3, alpha=.8, label="hosted, five earlier runs" if not i else None)
    s = e0["local_stock"]; h2 = out["finished_models"]["v2"]
    ax[0].axhline(s["error"], color="k", ls=":", lw=1.2); ax[0].text(.3, s["error"] - .9, "stock model", fontsize=9, va="top"); ax[0].axhline(h2["B"]["shoulders_to_ankles"]["median"], color="#e69f00", ls=":", lw=1.4); ax[0].text(.3, h2["B"]["shoulders_to_ankles"]["median"] + .3, "hosted v2", fontsize=9, color="#b07800")
    ax[1].axhline(s["reach"], color="k", ls=":", lw=1.2); ax[1].axhline(h2["reach"]["median"], color="#e69f00", ls=":", lw=1.4); ax[1].text(.3, h2["reach"]["median"] + .01, "hosted v2", fontsize=9, color="#b07800")
    ax[0].set(title="Joint error, % of his height (lower is better)", xlabel="epoch (0 = before training)", ylim=(0, None)); ax[1].set(title="Reach of wrists and ankles (1 = right)", xlabel="epoch"); ax[2].set(title="Finds the player at all? box mAP50, validation", xlabel="epoch", xlim=(0, 26))
    for a in ax: a.grid(alpha=.25); a.legend(fontsize=8); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "curves.jpg", dpi=110); print(json.dumps(out["finished_models"], indent=0))


if __name__ == "__main__": main()
