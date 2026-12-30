"""Write cut_chunk.json (the Workflow) from cut_chunk.py and the tested shared code in pipeline/workflow/cuts/cut_common.py."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARAMS = {"first_frame": 0, "core_start": 0, "core_end": -1, "fps": 0, "hist_threshold": 0.25, "grey_threshold": 0.07,
          "span_seconds": 0.1, "span_hist_threshold": 0.45, "span_grey_threshold": 0.10, "min_shot_seconds": 0.2}
OUTPUTS = {"candidates": "list_of_values", "shots": "list_of_values", "change_scores": "list_of_values", "n_frames": "integer"}


def build():
    code = "\n\n\n".join(p.read_text() for p in (HERE.parent / "workflow/cuts/cut_common.py", HERE / "cut_chunk.py"))
    number = {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"], "value_types": ["float", "integer"],
              "has_default_value": True, "is_optional": True}
    block = {"type": "DynamicBlockDefinition",
             "manifest": {"type": "ManifestDescription", "block_type": "CutDetectorChunk",
                          "description": "Finds cuts and dissolves in a run of neighbouring video frames. Keeps no state.",
                          "inputs": {"images": {"type": "DynamicInputDefinition", "selector_types": ["input_image"]},
                                     **{k: {**number, "default_value": v} for k, v in PARAMS.items()}},
                          "outputs": {k: {"type": "DynamicOutputDefinition", "kind": [v]} for k, v in OUTPUTS.items()},
                          "accepts_batch_input": True, "output_dimensionality_offset": -1},
             "code": {"type": "PythonCode", "run_function_code": code, "run_function_name": "run_cut_chunk",
                      "imports": ["import cv2", "import numpy as np"]}}
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"}]
            + [{"type": "WorkflowParameter", "name": k, "default_value": v} for k, v in PARAMS.items()],
            "dynamic_blocks_definitions": [block],
            "steps": [{"type": "CutDetectorChunk", "name": "cut", "images": "$inputs.image", **{k: f"$inputs.{k}" for k in PARAMS}}],
            "outputs": [{"type": "JsonField", "name": k, "selector": f"$steps.cut.{k}"} for k in OUTPUTS]}


if __name__ == "__main__":
    (HERE / "cut_chunk.json").write_text(json.dumps(build(), indent=1) + "\n")
