"""Shared helpers for the SAM 3D Body baseline: our reference body, our cameras, projection, phases, joint-name mapping."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
FPS = 60.0

OURS = ["head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]
# anatomical side -> kick.json prefix: kick = right leg, trail = left leg, reach = left arm, other = right arm
RAW = {"head": "head", "neck": "neck",
       "left_shoulder": "reach_sho", "right_shoulder": "other_sho", "left_elbow": "reach_elb", "right_elbow": "other_elb",
       "left_wrist": "reach_wri", "right_wrist": "other_wri",
       "left_hip": "trail_hip", "right_hip": "kick_hip", "left_knee": "trail_knee", "right_knee": "kick_knee",
       "left_ankle": "trail_ank", "right_ankle": "kick_ank", "left_toe": "trail_toe", "right_toe": "kick_toe"}
LEGS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]
ARMS = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
IDX = {n: i for i, n in enumerate(OURS)}
SKEL = [("head", "neck"), ("neck", "left_shoulder"), ("neck", "right_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("neck", "left_hip"), ("neck", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
        ("left_knee", "left_ankle"), ("left_ankle", "left_toe"), ("right_hip", "right_knee"),
        ("right_knee", "right_ankle"), ("right_ankle", "right_toe")]
BONES = {"upper_arm": [("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow")],
         "forearm": [("left_elbow", "left_wrist"), ("right_elbow", "right_wrist")],
         "thigh": [("left_hip", "left_knee"), ("right_hip", "right_knee")],
         "shank": [("left_knee", "left_ankle"), ("right_knee", "right_ankle")],
         "foot": [("left_ankle", "left_toe"), ("right_ankle", "right_toe")],
         "shoulder_width": [("left_shoulder", "right_shoulder")], "hip_width": [("left_hip", "right_hip")]}


def load_json(rel):
    return json.loads((ROOT / rel).read_text())


def load_reference():
    """{offset: {name: xyz(3)}} for our 16 joints, metres, world axes."""
    out = {}
    for f in load_json("scene/kick.json")["frames"]:
        js = f["joints"]
        if all(js.get(RAW[n]) for n in OURS):
            out[int(f["offset"])] = {n: np.array(js[RAW[n]]["xyz"], float) for n in OURS}
    return out


def load_views():
    return load_json("experiments/ball/ball_track/cameras.json")["views"]


def project(cam, X):
    R = np.array(cam["rotation"]); c = R @ (np.asarray(X, float) - np.array(cam["position"]))
    if c[2] < 0.05:
        return None
    xy = c[:2] / c[2]; r2 = float(xy @ xy)
    return cam["focal"] * xy * (1 + cam.get("k1", 0) * r2 + cam.get("k2", 0) * r2 * r2) + np.array([960.0, 540.0])


def cam_dir(cam, uv):
    """Full-frame pixel -> unit ray direction in the camera frame (inverts the k1 radial term by iteration)."""
    xy_d = (np.asarray(uv, float) - np.array([960.0, 540.0])) / cam["focal"]
    xy = xy_d.copy()
    for _ in range(30):
        r2 = float(xy @ xy)
        xy = xy_d / (1 + cam.get("k1", 0) * r2 + cam.get("k2", 0) * r2 * r2)
    d = np.array([xy[0], xy[1], 1.0])
    return d / np.linalg.norm(d)


def unproject_dir(cam, uv):
    """Full-frame pixel -> unit ray direction in the world."""
    return np.array(cam["rotation"]).T @ cam_dir(cam, uv)


def tilt(cam, centre_px):
    """Rotation taking the model's camera axes to ours. The model looks along the axis through the middle of the crop we sent; our
    camera looks along its own axis. Minimal rotation (no roll) taking (0,0,1) to the direction of that crop-centre pixel in our camera."""
    a = cam_dir(cam, centre_px); z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, a); c = float(z @ a)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def cam_z(cam, X):
    return float((np.array(cam["rotation"]) @ (np.asarray(X, float) - np.array(cam["position"])))[2])


def hip_mid(J):
    return (J["left_hip"] + J["right_hip"]) / 2


def phase(J):
    """upright / airborne_inverted / ground, from the reference body alone (world z up)."""
    hz = hip_mid(J)[2]; head_z = J["head"][2]
    feet = min(J["left_ankle"][2], J["right_ankle"][2])
    if hz < 0.40 and head_z < 0.9:
        return "ground"
    if head_z - hz < 0.15 or feet > 0.15:
        return "airborne_inverted"
    return "upright"


# --- model joint names -------------------------------------------------------------------------------------------------
def _fingers(side):
    return [f"{side}_{f}{k}" for f in ("thumb", "index", "middle", "ring", "pinky") for k in (4, 3, 2, 1)]


# ASSUMED (from memory of Meta's open-source repo; NOT in fal's docs): the 70 MHR keypoint order. Used only as a fallback when a
# response carries no keypoint_names, and by the rehearsal stub. A real response's own keypoint_names always wins.
MHR70 = (["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_big_toe", "left_small_toe",
          "left_heel", "right_big_toe", "right_small_toe", "right_heel"] + _fingers("right") + ["right_wrist"] + _fingers("left")
         + ["left_wrist", "left_olecranon", "right_olecranon", "left_cubital_fossa", "right_cubital_fossa", "left_acromion",
            "right_acromion", "neck"])

ALIASES = {  # our joint -> candidate model names, first group that is fully present wins; several names in a group are averaged
    "head": [["left_ear", "right_ear"], ["nose"], ["head"]],
    "neck": [["neck"], ["left_shoulder", "right_shoulder"]],
    "left_toe": [["left_big_toe_tip"], ["left_big_toe"], ["left_toe"], ["left_foot"]], "right_toe": [["right_big_toe_tip"], ["right_big_toe"], ["right_toe"], ["right_foot"]],
}


def norm_name(s):
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def map_model(names, arrays):
    """arrays: list of (N,k) arrays indexed like names. Returns (16,k) arrays for our joints, plus which model names were used."""
    pos = {norm_name(n): i for i, n in enumerate(names)}
    used = {}
    outs = [np.full((16, a.shape[1]), np.nan) for a in arrays]
    for j, n in enumerate(OURS):
        for group in ALIASES.get(n, [[n]]):
            if all(g in pos for g in group):
                for o, a in zip(outs, arrays):
                    o[j] = np.mean([a[pos[g]] for g in group], axis=0)
                used[n] = group
                break
    return outs, used
