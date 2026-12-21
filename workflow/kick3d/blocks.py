"""The `run` functions of the custom blocks. Thin: they unpack engine objects and call kick3d.pose.

Pasted into each block's code after the source of kick3d.pose (see build_workflow.py), so names such as
`triangulate_pose` and `np` / `sv` / `BlockResult` resolve there. Not imported by the tests directly except through
the generated code (tests/test_blocks.py) or with stand-in objects.
"""

import uuid

import numpy as np
import supervision as sv

from kick3d.pose import JOINT_ORDER, keypoint_arrays, leg_metrics, project_skeleton, triangulate_pose  # noqa: F401


def run_triangulate_pose(self, view_names, joints, cameras, flag_sigmas=3.0):
    result = triangulate_pose(joints, cameras, [str(v) for v in view_names], float(flag_sigmas))
    return {k: result[k] for k in ("points", "detail", "flags", "views_used", "skipped_views", "unplaced", "view_rms_px")}


def run_leg_metrics(self, detail, joints, cameras, draws=200, seed=0):
    return leg_metrics(detail, joints, cameras, int(draws), int(seed))


def _keypoint_detections(pixels, size):
    xy, conf, names, ids = keypoint_arrays(pixels, size)
    if not conf.any():
        return sv.Detections.empty()
    placed = xy[conf > 0]
    box = np.array([[placed[:, 0].min(), placed[:, 1].min(), placed[:, 0].max(), placed[:, 1].max()]], dtype=float)
    det = sv.Detections(xyxy=box, confidence=np.array([1.0]), class_id=np.array([0]),
                        data={"class_name": np.array(["kicker"], dtype=object),
                              "detection_id": np.array([str(uuid.uuid4())]),
                              "image_dimensions": np.array([[size[1], size[0]]]),
                              "prediction_type": np.array(["keypoint-detection"], dtype=object),
                              "keypoints_xy": xy[None], "keypoints_confidence": conf[None],
                              "keypoints_class_name": names[None], "keypoints_class_id": ids[None]})
    return det


def run_project_skeleton(self, image, view_name, points, joints, cameras):
    h, w = image.numpy_image.shape[:2]
    shown = project_skeleton(points, joints, cameras, str(view_name))
    return {"skeleton_2d": _keypoint_detections(shown["projected"], (w, h)),
            "marks_2d": _keypoint_detections(shown["marks"], (w, h)),
            "reprojected_px": shown["projected"]}
