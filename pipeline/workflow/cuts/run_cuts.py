"""Run the cut-detector Workflow over a video, every frame, through inference's ExecutionEngine (local, no key).

    pipeline/workflow/.venv/bin/python pipeline/workflow/cuts/run_cuts.py VIDEO [--out result.json] [--workflow PATH] [--max-frames N]
    ... --pipeline   use InferencePipeline (video path) instead of calling the engine frame by frame
Prints shot starts and frames per second; writes per-frame results if --out is given.
"""
import argparse
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", "True")
warnings.filterwarnings("ignore")
import cv2  # noqa: E402

HERE = Path(__file__).resolve().parent


def run_engine(video, workflow, max_frames=None, **params):
    from roboflow_workflows.execution_engine.core import ExecutionEngine
    engine = ExecutionEngine.init(workflow_definition=workflow, init_parameters={}, max_concurrent_steps=1)
    cap = cv2.VideoCapture(str(video))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, t0, i = [], time.time(), 0
    while max_frames is None or i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        meta = {"video_identifier": str(video), "frame_number": i + 1, "fps": fps, "comes_from_video_file": True,
                "total_frames": total, "frame_timestamp": datetime.now().isoformat()}
        r = engine.run(runtime_parameters={"image": {"type": "numpy_object", "value": frame, "video_metadata": meta}, **params})
        rows.append(r[0])
        i += 1
    return rows, time.time() - t0


def run_pipeline(video, workflow, max_frames=None):
    from inference import InferencePipeline
    rows = []
    def sink(pred, frame):
        f = frame[0] if isinstance(frame, list) else frame
        p = pred[0] if isinstance(pred, list) else pred
        rows.append({k: v for k, v in p.items() if k not in ("image",)})
    t0 = time.time()
    pipe = InferencePipeline.init_with_workflow(video_reference=str(video), workflow_specification=workflow,
                                                on_prediction=sink, max_fps=None)
    pipe.start(); pipe.join()
    return rows, time.time() - t0


def run_batch(video, workflow, max_frames=None, width=320, **params):
    """Whole clip in one engine.run call: decode every frame (shrunk to `width` px wide), send them as ONE image batch."""
    import resource
    from roboflow_workflows.execution_engine.core import ExecutionEngine
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frames.append(cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA) if width else frame)
    t0 = time.time()
    engine = ExecutionEngine.init(workflow_definition=workflow, init_parameters={}, max_concurrent_steps=1)
    result = engine.run(runtime_parameters={"image": frames, "fps": fps, **params}, serialize_results=True)
    secs = time.time() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS
    return result, secs, peak_mb


def shot_starts(rows):
    return [i for i, r in enumerate(rows) if i == 0 or r["is_cut"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--workflow", default=HERE / "cut_detector.json")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--batch", action="store_true", help="whole clip in one call (use with --workflow cut_batch.json)")
    ap.add_argument("--width", type=int, default=320, help="--batch: shrink frames to this width (0 = full size)")
    a = ap.parse_args()
    wf = json.loads(Path(a.workflow).read_text())
    if a.batch:
        result, secs, peak = run_batch(a.video, wf, a.max_frames, a.width)
        r = result[0]
        print(f"{r['n_frames']} frames in ONE call, {secs:.1f}s, peak {peak:.0f} MB; {len(result)} result row(s)")
        print("shots:", [(s[0], s[2][0]) for s in r["shots"]])
        if a.out:
            Path(a.out).write_text(json.dumps(r) + "\n")
        raise SystemExit
    rows, secs = (run_pipeline if a.pipeline else run_engine)(a.video, wf, a.max_frames)
    starts = [s[0] for s in rows[-1]["shots"]] if "shots" in rows[-1] else shot_starts(rows)  # accumulate block: last row
    print(f"{len(rows)} frames in {secs:.1f}s = {len(rows) / secs:.0f} fps; shot starts (0-based frame): {starts}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows) + "\n")
