"""Does the answer depend on where the video is cut into runs? All nine labelled videos, local engine, writes boundaries.md.

    pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/test_boundaries.py

Two checks per video, frames decoded once:
1. the whole Workflow with several run lengths and a shifted start, compared with the default;
2. every frame judged in a run of its own (a boundary on BOTH sides of every frame), calling the block's candidates()
   directly, compared with one call on the whole video.
As a control, check 2 is repeated with too little overlap: it has to find differences, or it could not catch a bug.
"""
import base64
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "step1/bench"), str(ROOT / "workflow/cuts")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import run_cloud  # noqa: E402
from cut_chunk import candidates  # noqa: E402
from cut_common import fingerprint, frames_for  # noqa: E402
from score import load_labels  # noqa: E402

SETTINGS = [(run_cloud.CHUNK, 0), (300, 0), (500, 250), (777, 0), (1000, 0), (120, 0), (17, 5)]      # (run length, offset); first = default
NAMES = ("hist_threshold", "grey_threshold", "span_seconds", "span_hist_threshold", "span_grey_threshold")


def through_workflow(run, pngs, fps, chunk, offset):
    found, scores = [], []
    for inputs in run_cloud.requests_for(pngs, fps, chunk, offset):
        rows = run(inputs)
        assert len(rows) == 1 and rows[0]["n_frames"] == len(inputs["image"])
        found += rows[0]["candidates"]
        scores += rows[0]["change_scores"]
    assert len(scores) == len(pngs)
    return run_cloud.merge(found, fps), sorted(map(tuple, found)), scores


def every_frame_alone(hist, grey, fps, spec, pad):
    params = [spec[k] for k in NAMES]
    found = []
    for c in range(len(hist)):
        lo = max(c - pad, 0)
        got, _ = candidates(hist[lo:c + pad + 1], grey[lo:c + pad + 1], fps, *params)
        found += [(lo + i, kind) for i, kind in got if lo + i == c]
    return found


def main():
    spec = json.loads((HERE / "cut_chunk.json").read_text())
    params = {i["name"]: i.get("default_value") for i in spec["inputs"]}
    run = run_cloud.local(spec)
    labels = {**load_labels(ROOT / "step1/testset"), **load_labels(ROOT.parent / "experiments/fresh/7fq5/truth")}
    assert len(labels) == 9, sorted(labels)
    rows, problems = [], []
    for vid, d in labels.items():
        fps, pngs = run_cloud.read_small(ROOT.parent / d["video"], "64x36", d["frame_count"])
        base = through_workflow(run, pngs, fps, *SETTINGS[0])
        same = True
        for chunk, offset in SETTINGS[1:]:
            got = through_workflow(run, pngs, fps, chunk, offset)
            for name, a, b in zip(("transitions", "candidates", "change scores"), base, got):
                if a != b:
                    same = False
                    if name == "change scores":
                        frames = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
                    else:
                        key = (lambda t: (t["first"], t["type"])) if name == "transitions" else (lambda t: t)
                        frames = sorted(set(map(key, a)) ^ set(map(key, b)))
                    problems.append(f"{vid}, run length {chunk}, offset {offset}: {name} differ at {frames[:20]}")
        fp = [fingerprint(cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)) for p in pngs]
        hist, grey = np.array([h for h, _ in fp]), np.array([g for _, g in fp])
        s = frames_for(run_cloud.SPAN_SECONDS, fps, 3)
        inputs = next(iter(run_cloud.requests_for(pngs, fps, 1)))      # core is frame 0 only, so all the rest is overlap
        pad = len(inputs["image"]) - 1
        assert pad == 2 * s + 2 >= 2 * frames_for(params["span_seconds"], fps, 3), (pad, s)
        whole = [tuple(x) for x in candidates(hist, grey, fps, *[params[k] for k in NAMES])[0]]
        alone = every_frame_alone(hist, grey, fps, params, pad)
        short = every_frame_alone(hist, grey, fps, params, s)
        if alone != whole:
            problems.append(f"{vid}, every frame alone: candidates differ at {sorted(set(alone) ^ set(whole))[:20]}")
        if base[1] != whole:
            problems.append(f"{vid}, default runs against one call: candidates differ at {sorted(set(base[1]) ^ set(whole))[:20]}")
        rows.append([vid, f"{len(SETTINGS)} run settings + every frame alone", f"{fps:.2f}".rstrip("0").rstrip("."), str(len(pngs)), str(len(base[0])), str(2 * s), str(pad),
                     "yes" if same and base[1] == whole else "NO", "yes" if alone == whole else "NO", str(len(set(short) ^ set(whole)))])
        print(*rows[-1], flush=True)
    tried = ", ".join(f"{c}" + (f" shifted by {o}" if o else "") for c, o in SETTINGS[1:])
    head = ["video", "settings tried", "fps", "frames", "transitions", "frames of context needed", "overlap used", "identical across run settings",
            "identical with every frame alone", "control: differences with short overlap"]
    lines = ["# Does the answer depend on where the runs are cut?", "",
             "A run is one request: a block of consecutive frames. Each run decides only its own frames; the overlap is the extra "
             "frames it gets on each side to look at. Made by `test_boundaries.py`, on the open-source engine on one machine.", "",
             f"Default run length {SETTINGS[0][0]}, compared with: {tried}. Compared: final transitions, candidates before the minimum "
             "shot length, and the change score of every frame; also the default against one call on the whole video (candidates).",
             "`Every frame alone` puts a boundary on both sides of every frame; it calls the block's function directly, not through the engine. The control repeats it with only half the needed "
             "context: a count above 0 shows the check can see a boundary bug (0 means that video has nothing close enough to show it).", ""]
    lines += ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows]
    lines += ["", "## Differences", ""] + ([f"- {p}" for p in problems] or ["None."])
    lines += ["", "## From reading the code", "",
              "- The minimum shot length is applied once, after the runs are merged (`merge()` in `run_cloud.py`). The block also "
              "fills a per-run `shots` output with that rule; the client ignores it, and it is final only when one run is the whole video.",
              "- No candidate can be counted twice: each run keeps only frames in its own range, and the ranges do not overlap.",
              "- Longest look: the dissolve test compares frames up to 2 x span away on each side (span = 0.1 s, at least 3 frames); "
              "the flash test up to 0.1 s plus 1 frame. The overlap is 2 x span + 2 frames, so it is long enough at any frame rate, "
              "as long as the span and flash lengths are left at their defaults. The client computes the overlap from its own "
              "constants and does not send those settings, so changing them in the Workflow alone would not change the overlap.",
              "- Not covered: videos with a variable frame rate, and the hosted service."]
    (HERE / "boundaries.md").write_text("\n".join(lines) + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
