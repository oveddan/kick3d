# /// script
# requires-python = "==3.12.*"
# dependencies = ["transnetv2-pytorch==1.0.5", "scenedetect==0.7.4", "torch==2.16.0",
#                 "opencv-python==4.13.0.92", "numpy"]
# ///
"""Run the cut detectors on videos and write their predicted transitions in one common format.

    uv run pipeline/step1/bench/run_detectors.py                      # every video, every detector
    uv run pipeline/step1/bench/run_detectors.py VIDEO... [--detectors ours transnetv2] [--device cpu|mps] [--skip-done]

Writes pred/<detector>/<video_id>.json: [{"first", "last", "type" (or null), "score" (or null)}], 0-based frames in
cv2 decode order; a hard cut has first == last == first frame of the new shot. Runtimes go to pred/runtimes.json.
All detectors run with their default settings, with one rule of ours on top of transnetv2: a run of 2 or fewer frames
above the threshold is written as a hard cut at the frame after the run (longer runs are spans). Each one decodes the video
itself, so its seconds include decoding.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # nothing may be written into pipeline/workflow/
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import BENCH, ROOT, video_id, videos  # noqa: E402

sys.path.insert(0, str(ROOT / "workflow" / "cuts"))
PRED = BENCH / "pred"
TRANSNET_THRESHOLD = 0.5
TRANSNET_HARD_MAX_RUN = 2  # a run of flagged frames this short is a hard cut; longer is a gradual transition


def expected_frames(path):
    """The label file's frame count if the video is labelled, else what the container reports."""
    labels = ROOT / "step1" / "testset" / f"{video_id(path)}.json"
    if labels.is_file():
        n = json.loads(labels.read_text()).get("frame_count")
        if n:
            return int(n)
    cap = cv2.VideoCapture(str(path))
    return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def read_frames(path):
    """A read that fails before the expected frame count is an error, not the end of the file."""
    expected = expected_frames(path)
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
        i += 1
    if i < expected:
        raise RuntimeError(f"{path}: decoding stopped after {i} of {expected} frames")


def item(first, last, kind=None, score=None):
    return {"first": int(first), "last": int(last), "type": kind,
            "score": None if score is None else round(float(score), 4)}


def run_ours(path, fps, args):
    """The whole-clip block's code path: shrink to 320 px wide, fingerprint, find_shots."""
    from cut_clip import find_shots
    from cut_common import fingerprint
    hist, grey = [], []
    for f in read_frames(path):
        h, w = f.shape[:2]
        small = cv2.resize(f, (320, round(h * 320 / w)), interpolation=cv2.INTER_AREA)
        a, b = fingerprint(small)
        hist.append(a)
        grey.append(b)
    shots, _ = find_shots(np.array(hist), np.array(grey), fps)
    return [item(s, s, "dissolve" if kind == "dissolve" else "cut") for s, _, kind in shots[1:]], {}


def run_pyscene(path, detector):
    from scenedetect import SceneManager, StatsManager, open_video
    stats = StatsManager()
    manager = SceneManager(stats_manager=stats)
    manager.add_detector(detector)
    video = open_video(str(path), backend="opencv")
    manager.detect_scenes(video)
    scenes = manager.get_scene_list(start_in_scene=True)
    key = next((k for k in detector.get_metrics() if k.startswith("adaptive_ratio")), "content_val")
    out = []
    for start, _ in scenes[1:]:
        score = stats.get_metrics(start, [key])[0]
        out.append(item(start.frame_num, start.frame_num, None, score))
    return out, {"score_is": key}


def run_adaptive(path, fps, args):
    from scenedetect import AdaptiveDetector
    return run_pyscene(path, AdaptiveDetector())


def run_content(path, fps, args):
    from scenedetect import ContentDetector
    return run_pyscene(path, ContentDetector())


def transnet_transitions(prob, threshold=TRANSNET_THRESHOLD, hard_max=TRANSNET_HARD_MAX_RUN):
    """Runs of frames above threshold. TransNetV2 flags the LAST frame of the old shot at a hard cut, so a short run
    [a, b] is a cut with first new frame b+1. A longer run is returned as the span [a, b]. The model gives no type
    (short dissolves also come out as short runs), so type is null."""
    flagged = np.concatenate([[False], prob > threshold, [False]])
    edges = np.flatnonzero(flagged[1:] != flagged[:-1])
    out = []
    for a, end in zip(edges[::2], edges[1::2]):
        b, score = end - 1, prob[a:end].max()
        if b - a + 1 <= hard_max:
            if b + 1 < len(prob):
                out.append(item(b + 1, b + 1, None, score))
        else:
            out.append(item(a, b, None, score))
    return out


def run_transnet(path, fps, args):
    import torch
    from transnetv2_pytorch import TransNetV2
    t = time.time()
    model = TransNetV2(device=args.device)
    load = time.time() - t
    # The package's own predict_video needs the ffmpeg binary; decode with cv2 instead, so frame numbers match the
    # other detectors and the labels.
    frames = np.stack([cv2.cvtColor(cv2.resize(f, (48, 27), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                       for f in read_frames(path)])
    t = time.time()
    single, many = model.predict_frames(torch.from_numpy(frames).to(model.device), quiet=True)
    infer = time.time() - t
    prob = single.numpy()  # predict_frames already applies the sigmoid
    (PRED / "transnetv2_probs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / "transnetv2_probs" / f"{video_id(path)}.npz", single=prob, many=many.numpy())
    return transnet_transitions(prob), {"device": args.device, "load_seconds": round(load, 2),
                                        "inference_seconds": round(infer, 2), "frames": len(frames)}


DETECTORS = {"ours": run_ours, "pyscenedetect_adaptive": run_adaptive, "pyscenedetect_content": run_content,
             "transnetv2": run_transnet}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--detectors", nargs="+", choices=list(DETECTORS), default=list(DETECTORS))
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="TransNetV2 only")
    ap.add_argument("--skip-done", action="store_true", help="keep existing predictions")
    args = ap.parse_args()
    log_path = PRED / "runtimes.json"
    for path in [p.resolve() for p in args.videos] or videos():
        cap = cv2.VideoCapture(str(path))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not fps or n <= 0:
            print(f"SKIP unreadable video {path}", file=sys.stderr)
            continue
        vid = video_id(path)
        for name in args.detectors:
            out = PRED / name / f"{vid}.json"
            if args.skip_done and out.exists():
                continue
            t = time.time()
            transitions, extra = DETECTORS[name](path, fps, args)
            secs = time.time() - t
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("[\n" + ",\n".join(json.dumps(x) for x in transitions) + "\n]\n")
            log = json.loads(log_path.read_text()) if log_path.exists() else {}
            v = log.setdefault(vid, {"video": str(path.relative_to(ROOT.parent)) if path.is_relative_to(ROOT.parent) else str(path),
                                     "fps": fps, "frames": n, "runs": {}})
            v["runs"][name] = {"seconds": round(secs, 2), **extra}
            log_path.write_text(json.dumps(log, indent=1) + "\n")
            print(f"{vid:24s} {name:24s} {len(transitions):4d} transitions {secs:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
