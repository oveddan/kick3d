"""Our own evaluation of the cut detector, run THROUGH THE WORKFLOW on every labelled video.

    pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/eval.py                      # open-source engine, writes eval.json and eval.md
    pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/eval.py --mode sandbox       # images handled as on the hosted service: eval_sandbox.*
    ... --mode hosted                                                    # on Roboflow (needs the key helper; costs credits)

Scored by pipeline/step1/bench/score.py with its own tolerance (2 frames at 25 fps, scaled by fps). Nothing is tuned here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "step1/bench")]
import run_cloud  # noqa: E402
from score import load_labels, score_video, total  # noqa: E402

UNSEEN = "7fq5-PfVlCg"


def standalone(vid):
    if vid == UNSEEN:
        return json.loads((ROOT.parent / "experiments/fresh/7fq5/run/result.json").read_text())["step1"]["ours"]
    return json.loads((ROOT / f"step1/bench/pred/ours/{vid}.json").read_text())


def differences(ours, theirs):
    a, b = ({(t["first"], t["last"], t["type"]) for t in x} for x in (ours, theirs))
    return {"only_workflow": sorted(a - b), "only_standalone": sorted(b - a)}


def cells(r):
    kinds = [r["per_type"].get(k) for k in ("cut", "dissolve", "sting", "other")]
    return [f"{r['tp']} of {r['tp'] + r['fn']}", str(r["fn"]), str(r["fp"])] + [f"{k['found']}/{k['labelled']}" if k else "-" for k in kinds]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["local", "sandbox", "hosted"], default="local")
    ap.add_argument("--size", default="64x36")
    ap.add_argument("--chunk", type=int, default=run_cloud.CHUNK, help="frames per request")
    a = ap.parse_args()
    spec = json.loads((HERE / "cut_chunk.json").read_text())
    run = run_cloud.hosted(spec) if a.mode == "hosted" else run_cloud.local(spec, a.mode == "sandbox")
    labels = {**load_labels(ROOT / "step1/testset"), **load_labels(ROOT.parent / "experiments/fresh/7fq5/truth")}
    assert len(labels) == 9 and UNSEEN in labels, sorted(labels)
    out = {}
    for vid, d in labels.items():
        t = time.time()
        pred, about = run_cloud.detect(ROOT.parent / d["video"], run, a.size, a.chunk, expected=d["frame_count"])
        out[vid] = {"seconds": round(time.time() - t, 1), **about, "transitions": pred, "score": score_video(d["transitions"], pred, float(d["fps"])),
                    "against_standalone": differences(pred, standalone(vid))}
        print(vid, *cells(out[vid]["score"]), out[vid]["seconds"], "s", out[vid]["against_standalone"], flush=True)
    seen = [v for v in out if v != UNSEEN]
    totals = {"eight development videos": total([out[v]["score"] for v in seen]), "all nine": total([r["score"] for r in out.values()])}
    types = {t["type"] for d in labels.values() for t in d["transitions"]}
    head = ["video", "found", "missed", "false alarms", "cut", "dissolve", "sting", "other", "seconds"]
    secs = {"eight development videos": sum(out[v]["seconds"] for v in seen), "all nine": sum(r["seconds"] for r in out.values())}
    rows = [[v, *cells(out[v]["score"]), str(out[v]["seconds"])] for v in seen]
    rows += [["**eight development videos**", *cells(totals["eight development videos"]), f"{secs['eight development videos']:.0f}"],
             [f"**{UNSEEN} (the only unseen video)**", *cells(out[UNSEEN]["score"]), str(out[UNSEEN]["seconds"])]]
    different = {v: r["against_standalone"] for v, r in out.items() if any(r["against_standalone"].values())}
    where = {"local": "the open-source engine on this machine", "hosted": "Roboflow's hosted service",
             "sandbox": "the open-source engine, with an imitation of the hosted Python sandbox (images become JPEG); not the hosted service"}
    lines = ["# Cut detector, run through the Workflow", "",
             f"`cut_chunk.json` on {where[a.mode]}; frames sent as {a.size}. Scored by `step1/bench/score.py` (2 frames at 25 fps, scaled by fps).",
             "The detector's settings were developed with the eight videos, so their score is not a fair test. "
             "Seconds include reading the video.", ""]
    lines += ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows]
    if types - {"cut", "dissolve", "sting", "other"}:
        lines += ["", f"Label types without a column (counted in found/missed): {', '.join(sorted(types - {'cut', 'dissolve', 'sting', 'other'}))}."]
    lines += ["", "## Every miss and false alarm (0-based frame)", "", "| video | what | type | first | last |", "|---|---|---|---|---|"]
    for v, r in out.items():
        for name, key in (("missed", "misses"), ("false alarm", "false_alarms")):
            lines += [f"| {v} | {name} | {t['type']} | {t['first']} | {t['last']} |" for t in r["score"][key]]
    lines += ["", "## Against the standalone detector", "",
              "Exactly the same transitions on all nine videos." if not different else "Differences (frame, frame, type): `" + json.dumps(different) + "`"]
    stem = "eval" if a.mode == "local" else f"eval_{a.mode}" + ("" if a.size == "64x36" else f"_{a.size}")
    (HERE / f"{stem}.md").write_text("\n".join(lines) + "\n")
    (HERE / f"{stem}.json").write_text(json.dumps({"mode": a.mode, "size": a.size, "videos": out, "totals": totals}, indent=1) + "\n")


if __name__ == "__main__":
    main()
