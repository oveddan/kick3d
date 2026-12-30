"""The joint maths on its own (no Workflows engine)."""

import numpy as np
import pytest
from conftest import VIEWS, corrupt, cam

from kick3d.pose import leg_metrics, triangulate_pose, usable_views
from pitchcam.camera import triangulate


def test_exact_marks_recover_truth_and_flag_nothing(synthetic):
    r = triangulate_pose(synthetic["joints"], synthetic["cameras"], VIEWS)
    assert r["flags"] == [] and r["skipped_views"] == {}
    for n, p in synthetic["truth"].items():
        assert np.allclose(r["points"][n], p, atol=1e-4), n


def test_matches_plain_pitchcam_triangulation_on_real_marks(real_joints, real_cameras):
    r = triangulate_pose(real_joints, real_cameras, VIEWS)
    cams = {v: cam(real_cameras[v]) for v in VIEWS}
    assert r["points"]
    for n, d in r["detail"].items():
        vs = [v for v in VIEWS if n in real_joints[v]]
        px = np.array([real_joints[v][n]["xy"] for v in vs], float)
        sg = np.array([real_joints[v][n]["sigma"] for v in vs], float)
        x, err = triangulate([cams[v] for v in vs], px, sg)
        assert np.abs(np.array(d["xyz"]) - x).max() < 1e-6
        assert np.abs(np.array([d["reprojection_px"][v] for v in vs]) - err).max() < 1e-6


@pytest.mark.parametrize("bad", VIEWS)
def test_one_corrupted_view_is_flagged_and_named(synthetic, bad):
    joints = corrupt(synthetic["joints"], bad)
    r = triangulate_pose(joints, synthetic["cameras"], VIEWS)
    assert len(r["flags"]) == len(synthetic["truth"])
    assert {f["suspect_view"] for f in r["flags"]} == {bad}


def test_one_corrupted_joint_names_only_that_joint_and_view(synthetic):
    joints = corrupt(synthetic["joints"], "side", shift=(50, 40), only={"kick_knee"})
    r = triangulate_pose(joints, synthetic["cameras"], VIEWS)
    assert [(f["joint"], f["suspect_view"]) for f in r["flags"]] == [("kick_knee", "side")]


def test_three_views_can_also_name_the_culprit(synthetic):
    joints = corrupt(synthetic["joints"], "goal")
    r = triangulate_pose(joints, synthetic["cameras"], ["live", "side", "goal"])
    assert r["flags"] and {f["suspect_view"] for f in r["flags"]} == {"goal"}


def test_two_views_flag_disagreement_but_name_nobody(synthetic):
    joints = corrupt(synthetic["joints"], "side")
    r = triangulate_pose(joints, synthetic["cameras"], ["live", "side"])
    assert r["flags"], "a 60 px error in one of two views should show as disagreement"
    assert all(f["suspect_view"] is None for f in r["flags"])
    assert all("2 views" in f["note"] for f in r["flags"])
    assert all(d["suspect_view"] is None for d in r["detail"].values())


def test_two_good_views_flag_nothing(synthetic):
    assert triangulate_pose(synthetic["joints"], synthetic["cameras"], ["live", "side"])["flags"] == []


def test_missing_camera_missing_joints_and_unknown_view_are_skipped_not_fatal(synthetic):
    cams = {k: v for k, v in synthetic["cameras"].items() if k != "front"}
    joints = {k: v for k, v in synthetic["joints"].items() if k != "goal"}
    r = triangulate_pose(joints, cams, VIEWS + ["close"])
    assert r["skipped_views"] == {"goal": "no joints", "front": "no camera", "close": "no camera"}
    assert r["views_used"] == ["live", "side"]
    assert len(r["points"]) == len(synthetic["truth"])


def test_joint_seen_in_one_view_is_listed_not_triangulated(synthetic):
    joints = {v: dict(m) for v, m in synthetic["joints"].items()}
    for v in ("side", "goal", "front"):
        del joints[v]["ball"]
    r = triangulate_pose(joints, synthetic["cameras"], VIEWS)
    assert "ball" not in r["points"] and "ball" in r["unplaced"]


def test_no_usable_views_gives_empty_result(synthetic):
    r = triangulate_pose({}, {}, VIEWS)
    assert r["points"] == {} and r["flags"] == [] and set(r["skipped_views"]) == set(VIEWS)


def test_leg_metrics_always_gives_a_range_with_each_knee_angle(synthetic):
    r = triangulate_pose(synthetic["joints"], synthetic["cameras"], VIEWS)
    m = leg_metrics(r["detail"], synthetic["joints"], synthetic["cameras"], draws=60, seed=1)
    assert set(m["knee_angles"]) == {"kick", "trail"}
    for k in m["knee_angles"].values():
        lo, hi = k["range_deg"]
        assert lo <= k["deg"] <= hi or abs(k["deg"] - lo) < 5  # the centre sits inside the 5-95% band, give or take
        assert hi > lo
    t = synthetic["truth"]
    assert abs(m["ball_height"]["m"] - t["ball"][2]) < 1e-3
    assert m["lengths"]["kick_thigh"]["m"] == pytest.approx(np.linalg.norm(np.array(t["kick_hip"]) - t["kick_knee"]), abs=1e-3)
    assert m["warnings"] == []


def test_leg_metrics_warns_about_implausible_length_and_gives_no_angle_without_joints(synthetic):
    joints = corrupt(synthetic["joints"], "live", shift=(0, 0))
    joints_far = {v: {n: dict(m) for n, m in d.items()} for v, d in joints.items()}
    for v in ("live", "side", "goal", "front"):  # drop the kick ankle everywhere
        joints_far[v].pop("kick_ank", None)
    r = triangulate_pose(joints_far, synthetic["cameras"], VIEWS)
    m = leg_metrics(r["detail"], joints_far, synthetic["cameras"], draws=20)
    assert "kick" not in m["knee_angles"] and "trail" in m["knee_angles"]
    assert any("kick knee angle not given" in w for w in m["warnings"])
    # stretch the thigh: move the kick knee mark far from the hip in every view -> implausible length
    stretched = {v: {n: dict(mk) for n, mk in d.items()} for v, d in synthetic["joints"].items()}
    for v in VIEWS:
        c = cam(synthetic["cameras"][v])
        stretched[v]["kick_knee"]["xy"] = c.project((np.array(synthetic["truth"]["kick_hip"]) + [0.3, 0.6, 0.6])[None])[0].tolist()
    r = triangulate_pose(stretched, synthetic["cameras"], VIEWS)
    m = leg_metrics(r["detail"], stretched, synthetic["cameras"], draws=20)
    assert any("kick thigh comes out" in w for w in m["warnings"])


def test_two_view_joints_are_marked_as_not_cross_checked(real_joints, real_cameras):
    d = triangulate_pose(real_joints, real_cameras, VIEWS)["detail"]
    assert d["kick_hip"]["cross_checked"] is False and d["ball"]["cross_checked"] is True
