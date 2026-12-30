"""Generate pipeline/workflow/kick3d.json: the Workflow definition with its custom Python blocks.

Run:  pipeline/workflow/.venv/bin/python pipeline/workflow/build_workflow.py

The blocks' code is not written by hand. It is assembled from the tested sources:
  pitchcam.camera.Camera and .triangulate  (the existing maths, pasted from source)
  kick3d/pose.py                           (joint maths, tested without the engine)
  kick3d/blocks.py                         (the thin run() functions)
so the Workflow can only run what the tests ran. tests/test_blocks.py re-generates and compares.
"""

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # kick3d, and pitchcam (read-only)

import pitchcam.camera as pc  # noqa: E402
from kick3d import blocks, pose  # noqa: E402

OUT = HERE / "kick3d.json"
EXTRA_IMPORTS = ["import uuid", "from dataclasses import dataclass", "from scipy.optimize import least_squares"]
"""Added to the engine's own import lines (numpy as np, supervision as sv, cv2, ...)."""


def _drop(source: str, prefixes: tuple) -> str:
    return "\n".join(line for line in source.splitlines() if not line.startswith(prefixes))


def block_code() -> str:
    """One module of source shared by all three blocks: Camera + triangulate, kick3d.pose, then the run functions."""
    camera = f"UNDISTORT_STEPS = {pc.UNDISTORT_STEPS}\n\n\n" + inspect.getsource(pc.Camera) + "\n\n" + inspect.getsource(pc.triangulate)
    maths = _drop(inspect.getsource(pose), ("from pitchcam", "import numpy as np"))
    runs = _drop(inspect.getsource(blocks), ("from kick3d", "import numpy as np", "import supervision", "import uuid"))
    return "\n\n\n".join([camera, maths, runs])


def input_def(selectors, value_types=(), kinds=None, **extra):
    d = {"type": "DynamicInputDefinition", "selector_types": list(selectors), "value_types": list(value_types)}
    if kinds:
        d["selector_data_kind"] = kinds
    d.update(extra)
    return d


def output_def(*kinds):
    return {"type": "DynamicOutputDefinition", "kind": list(kinds)}


def dynamic_block(block_type, description, inputs, outputs, run_name, **manifest_extra):
    return {"type": "DynamicBlockDefinition",
            "manifest": {"type": "ManifestDescription", "block_type": block_type, "description": description,
                         "inputs": inputs, "outputs": outputs, **manifest_extra},
            "code": {"type": "PythonCode", "run_function_code": block_code(), "run_function_name": run_name,
                     "imports": EXTRA_IMPORTS}}


PARAM = ["input_parameter"]
DICT = ["dict"]


def blocks_definitions():
    triangulate = dynamic_block(
        "TriangulatePose",
        "Per-view joints and cameras in; 3D joints, reprojection errors per view, and joints where the views disagree out. "
        "With 3+ views names the suspect view by leave-one-out; with 2 views never names one.",
        {"view_names": input_def(PARAM + ["step_output"], ["list"], is_dimensionality_reference=True),
         "joints": input_def(PARAM, DICT), "cameras": input_def(PARAM, DICT),
         "flag_sigmas": input_def(PARAM, ["float", "integer"], has_default_value=True, default_value=3.0, is_optional=True)},
        {"points": output_def("dictionary"), "detail": output_def("dictionary"), "flags": output_def("list_of_values"),
         "views_used": output_def("list_of_values"), "skipped_views": output_def("dictionary"),
         "unplaced": output_def("dictionary"), "view_rms_px": output_def("dictionary")},
        "run_triangulate_pose", output_dimensionality_offset=-1,
        get_parameters_enforcing_auto_batch_casting=["view_names"])
    legs = dynamic_block(
        "LegMetrics",
        "Segment lengths, knee angles (always with a 5-95% range from the pixel sigma), ball height, and plain warnings.",
        {"detail": input_def(["step_output"], DICT, {"step_output": ["dictionary"]}),
         "joints": input_def(PARAM, DICT), "cameras": input_def(PARAM, DICT),
         "draws": input_def(PARAM, ["integer"], has_default_value=True, default_value=200, is_optional=True),
         "seed": input_def(PARAM, ["integer"], has_default_value=True, default_value=0, is_optional=True)},
        {"lengths": output_def("dictionary"), "knee_angles": output_def("dictionary"), "ball_height": output_def("dictionary"),
         "warnings": output_def("list_of_values"), "range_note": output_def("string")},
        "run_leg_metrics")
    project = dynamic_block(
        "ProjectSkeleton",
        "Projects the 3D joints into one view's pixels as keypoints, so built-in visualisation blocks can draw them; "
        "also returns that view's original marks as keypoints.",
        {"image": input_def(["input_image", "step_output_image"]), "view_name": input_def(PARAM + ["step_output"], ["string"]),
         "points": input_def(["step_output"], DICT, {"step_output": ["dictionary"]}),
         "joints": input_def(PARAM, DICT), "cameras": input_def(PARAM, DICT)},
        {"skeleton_2d": output_def("keypoint_detection_prediction"), "marks_2d": output_def("keypoint_detection_prediction"),
         "reprojected_px": output_def("dictionary")},
        "run_project_skeleton")
    return [triangulate, legs, project]


def build(single_view_name_input="view_name") -> dict:
    steps = [
        {"type": "TriangulatePose", "name": "triangulate", "view_names": "$inputs.view_name", "joints": "$inputs.joints",
         "cameras": "$inputs.cameras", "flag_sigmas": "$inputs.flag_sigmas"},
        {"type": "LegMetrics", "name": "legs", "detail": "$steps.triangulate.detail", "joints": "$inputs.joints",
         "cameras": "$inputs.cameras", "draws": "$inputs.draws", "seed": "$inputs.seed"},
        {"type": "ProjectSkeleton", "name": "project", "image": "$inputs.image", "view_name": "$inputs.view_name",
         "points": "$steps.triangulate.points", "joints": "$inputs.joints", "cameras": "$inputs.cameras"},
        {"type": "roboflow_core/keypoint_visualization@v1", "name": "draw_bones", "image": "$inputs.image",
         "predictions": "$steps.project.skeleton_2d", "annotator_type": "edge", "edges": pose.EDGES,
         "color": "#FF00AA", "thickness": 4},
        {"type": "roboflow_core/keypoint_visualization@v1", "name": "draw_joints", "image": "$steps.draw_bones.image",
         "predictions": "$steps.project.skeleton_2d", "annotator_type": "vertex", "color": "#FF00AA", "radius": 6},
        {"type": "roboflow_core/keypoint_visualization@v1", "name": "draw_marks", "image": "$steps.draw_joints.image",
         "predictions": "$steps.project.marks_2d", "annotator_type": "vertex", "color": "#00FF66", "radius": 3},
    ]
    outputs = {k: f"$steps.triangulate.{k}" for k in ("points", "detail", "flags", "views_used", "skipped_views", "unplaced", "view_rms_px")}
    outputs.update({k: f"$steps.legs.{k}" for k in ("lengths", "knee_angles", "ball_height", "warnings", "range_note")})
    outputs["overlay"] = "$steps.draw_marks.image"
    outputs["reprojected_px"] = "$steps.project.reprojected_px"
    return {
        "version": "1.0",
        "inputs": [
            {"type": "WorkflowImage", "name": "image"},
            {"type": "WorkflowBatchInput", "name": "view_name", "kind": ["string"], "dimensionality": 1},
            {"type": "WorkflowParameter", "name": "joints", "default_value": {}},
            {"type": "WorkflowParameter", "name": "cameras", "default_value": {}},
            {"type": "WorkflowParameter", "name": "flag_sigmas", "default_value": 3.0},
            {"type": "WorkflowParameter", "name": "draws", "default_value": 200},
            {"type": "WorkflowParameter", "name": "seed", "default_value": 0},
        ],
        "dynamic_blocks_definitions": blocks_definitions(),
        "steps": steps,
        "outputs": [{"type": "JsonField", "name": n, "selector": s} for n, s in outputs.items()],
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1) + "\n")
    print("wrote", OUT, f"({OUT.stat().st_size // 1024} kB)", file=sys.stderr)
