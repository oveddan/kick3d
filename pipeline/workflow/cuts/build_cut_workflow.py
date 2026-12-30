"""Generate the Workflow JSON files from the tested sources:  pipeline/workflow/.venv/bin/python pipeline/workflow/cuts/build_cut_workflow.py

    cut_detector.json    frame by frame, state per video_identifier           (block CutDetector)
    cut_accumulate.json  frame by frame, emits all shots at the file's last frame (block CutDetectorAccumulate)
    cut_batch.json       whole batch of frames in one call, one result           (block CutDetectorBatch)
"""
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import cut_blocks  # noqa: E402
import cut_clip  # noqa: E402
import cut_common  # noqa: E402
import cut_detector  # noqa: E402

COMMON = (("hist_threshold", 0.25), ("grey_threshold", 0.07), ("min_shot_seconds", 0.2), ("span_seconds", 0.1),
          ("span_hist_threshold", 0.45), ("span_grey_threshold", 0.10))
IMPORTS = ["import cv2", "import numpy as np"]


def code(*modules):
    return "\n\n\n".join(inspect.getsource(m) for m in modules)


def num_input(default):
    return {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"], "value_types": ["float", "integer"],
            "has_default_value": True, "default_value": default, "is_optional": True}


def block(name, description, run_name, modules, outputs, params, **manifest_extra):
    inputs = {"image" if "Batch" not in name else "images": {"type": "DynamicInputDefinition", "selector_types": ["input_image"]},
              **{n: num_input(d) for n, d in params}}
    return {"type": "DynamicBlockDefinition",
            "manifest": {"type": "ManifestDescription", "block_type": name, "description": description, "inputs": inputs,
                         "outputs": {k: {"type": "DynamicOutputDefinition", "kind": [v]} for k, v in outputs.items()},
                         **manifest_extra},
            "code": {"type": "PythonCode", "run_function_code": code(*modules), "run_function_name": run_name, "imports": IMPORTS}}


def workflow(blk, image_input, params, step_input, outputs):
    step = {"type": blk["manifest"]["block_type"], "name": "cut", step_input: "$inputs.image",
            **{n: f"$inputs.{n}" for n, _ in params}}
    return {"version": "1.0", "inputs": [image_input] + [{"type": "WorkflowParameter", "name": n, "default_value": d} for n, d in params],
            "dynamic_blocks_definitions": [blk], "steps": [step],
            "outputs": [{"type": "JsonField", "name": k, "selector": f"$steps.cut.{k}"} for k in outputs]}


def build() -> dict:
    frame_out = {"shot_index": "integer", "is_cut": "boolean", "frames_in_shot": "integer", "change_score": "float", "cut_kind": "string"}
    acc_out = {"done": "boolean", "shots": "list_of_values", "shot_index": "list_of_values", "frames_seen": "integer"}
    batch_out = {"shots": "list_of_values", "shot_index": "list_of_values", "n_frames": "integer"}
    image = {"type": "WorkflowImage", "name": "image"}
    one = block("CutDetector", "Shot index and cut flag per frame (state per video).", "run_cut_detector",
                [cut_common, cut_detector], frame_out, COMMON, ) 
    acc = block("CutDetectorAccumulate", "Gathers fingerprints per video; at the last frame of a video file emits all shots.",
                "run_cut_detector_accumulate", [cut_common, cut_clip, cut_blocks], acc_out, COMMON)
    bparams = COMMON + (("fps", 25.0),)
    batch = block("CutDetectorBatch", "Whole clip in one call: list of shots and per-frame shot index. No state.",
                  "run_cut_detector_batch", [cut_common, cut_clip, cut_blocks], batch_out, bparams,
                  accepts_batch_input=True, output_dimensionality_offset=-1)
    return {"cut_detector": workflow(one, image, COMMON, "image", frame_out),
            "cut_accumulate": workflow(acc, image, COMMON, "image", acc_out),
            "cut_batch": workflow(batch, image, bparams, "images", batch_out)}


if __name__ == "__main__":
    for name, wf in build().items():
        (HERE / f"{name}.json").write_text(json.dumps(wf, indent=1) + "\n")
        print("wrote", HERE / f"{name}.json", file=sys.stderr)
