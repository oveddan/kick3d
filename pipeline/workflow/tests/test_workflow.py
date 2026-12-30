"""The same checks, through the Workflow definition and the ExecutionEngine (slow: a few seconds per run)."""

import json

import numpy as np
from conftest import VIEWS, WORKFLOW, corrupt, cam

import build_workflow
from kick3d.pose import triangulate_pose
from pitchcam.camera import triangulate


def test_kick3d_json_is_what_the_generator_makes():
    assert json.loads((WORKFLOW / "kick3d.json").read_text()) == json.loads(json.dumps(build_workflow.build()))


def test_workflow_output_equals_plain_pitchcam_triangulation(engine_run, real_joints, real_cameras):
    out, names, _ = engine_run(real_joints, real_cameras, VIEWS)
    assert names == VIEWS and out["views_used"] == VIEWS
    cams = {v: cam(real_cameras[v]) for v in VIEWS}
    checked = 0
    for n, p in out["points"].items():
        vs = [v for v in VIEWS if n in real_joints[v]]
        px = np.array([real_joints[v][n]["xy"] for v in vs], float)
        sg = np.array([real_joints[v][n]["sigma"] for v in vs], float)
        x, err = triangulate([cams[v] for v in vs], px, sg)
        assert np.abs(np.array(p) - x).max() < 1e-6, n
        assert np.abs(np.array([out["detail"][n]["reprojection_px"][v] for v in vs]) - err).max() < 1e-6, n
        checked += 1
    assert checked == len(out["points"]) >= 9
    assert len(out["overlays"]) == 4 and out["overlays"][0].numpy_image.shape == (1080, 1920, 3)
    assert all(k in out["knee_angles"] and "range_deg" in out["knee_angles"][k] for k in out["knee_angles"])


def test_workflow_output_equals_the_in_process_function(engine_run, real_joints, real_cameras):
    out, _, _ = engine_run(real_joints, real_cameras, VIEWS)
    direct = triangulate_pose(real_joints, real_cameras, VIEWS)
    assert out["points"] == direct["points"] and out["flags"] == direct["flags"]


def test_workflow_flags_and_names_one_corrupted_view(engine_run, synthetic):
    out, _, _ = engine_run(corrupt(synthetic["joints"], "goal"), synthetic["cameras"], VIEWS)
    assert len(out["flags"]) == len(synthetic["truth"])
    assert {f["suspect_view"] for f in out["flags"]} == {"goal"}


def test_workflow_with_two_views_names_nobody(engine_run, synthetic):
    out, names, _ = engine_run(corrupt(synthetic["joints"], "side"), synthetic["cameras"], ["live", "side"])
    assert names == ["live", "side"] and len(out["overlays"]) == 2
    assert out["flags"] and all(f["suspect_view"] is None for f in out["flags"])


def test_workflow_handles_a_view_with_no_camera_no_joints_or_no_frame(engine_run, synthetic):
    cams = {k: v for k, v in synthetic["cameras"].items() if k != "front"}  # front: joints but no camera
    joints = {k: v for k, v in synthetic["joints"].items() if k != "goal"}  # goal: camera but no joints
    out, names, no_frame = engine_run(joints, cams, VIEWS + ["close", "nonexistent"])
    assert names == VIEWS + ["close"] and no_frame == ["nonexistent"]
    assert out["views_used"] == ["live", "side"]
    assert out["skipped_views"] == {"goal": "no joints", "front": "no camera", "close": "no camera"}
    assert len(out["overlays"]) == 5
    assert out["flags"] == [] and len(out["points"]) == len(synthetic["truth"])
