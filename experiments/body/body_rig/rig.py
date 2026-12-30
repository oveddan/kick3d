"""Meta's MHR body rig, cut down to what a pose of our 19 joints can tell, and our joints on it.

The rig is in centimetres, y up, x to its left, z forward, and 172.6 cm tall in the neutral pose.
Our world is in metres, z up. `Frames` is the one place where the two meet: every instant has its
own frame, laid on the pelvis, so that the root's three angles stay near zero and never lock, even
in a bicycle kick.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymomentum.geometry as geometry
from numpy.typing import NDArray

Numbers = NDArray[np.float64]
FOLDER = Path(__file__).resolve().parent
RIG_FILE, MODEL_FILE = FOLDER / "assets/lod6.fbx", FOLDER / "assets/compact_v6_1.model"
OFFSETS_FILE = Path(os.environ.get("BODY_RIG_OFFSETS", FOLDER / "attachments.json"))
CENTIMETRES = 100.0

ROOT = ["root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz"]
TRUNK = ["spine_twist0", "spine_lean0", "spine_bend0", "spine_twist1", "spine_lean1",
         "spine_bend1", "neck_twist", "neck_lean", "neck_bend"]
ARM = ["clavicle_ry", "clavicle_rz", "uparm_twist", "uparm_ry", "uparm_rz", "elbow_bend"]
LEG = ["upleg_twist", "upleg_ry", "upleg_rz", "knee_bend", "lowleg_twist", "foot_bend",
       "foot_lean0"]
SIZES = ["scale_spine_length", "scale_shoulder_width", "scale_uparms", "scale_lowarms",
         "scale_hip_width", "scale_uplegs", "scale_lowlegs", "scale_foot_length"]
# Fingers, wrists, jaw, eyes, toes' own joint and the rig's "flexible" parameters stay at rest.
FREE = (ROOT + TRUNK + [side + "_" + name for side in "lr" for name in ARM]
        + [side + "_" + name for side in "lr" for name in LEG] + SIZES)

# Our points: COCO's 17, the two big toes, and two heels that no picture gives us.
POINT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
               "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
               "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
               "left_big_toe", "right_big_toe", "left_heel", "right_heel"]
# parent joint of the left point, and where the point is in the neutral pose, cm from that joint in
# the rig's own axes (left, up, forward). From anatomy and the rig's own skin; see README.
ANATOMY = {"nose": ("c_head", (0, 5.0, 11.0)), "eye": ("c_head", (3.2, 8.8, 8.5)),
           "ear": ("c_head", (7.5, 6.5, 0.5)), "shoulder": ("l_uparm", (0, 0, 0)),
           "elbow": ("l_lowarm", (0, 0, 0)), "wrist": ("l_wrist", (0, 0, 0)),
           "hip": ("l_upleg", (0, 0, 0)), "knee": ("l_lowleg", (0, 0, 0)),
           "ankle": ("l_foot", (0, 0, 0)), "big_toe": ("l_ball", (-2.0, 0.0, 3.0)),
           "heel": ("l_subtalar", (-0.6, -2.5, -5.0))}


def quaternion_matrix(quaternions: Numbers) -> Numbers:
    """Rotation matrices (..., 3, 3) of quaternions (..., 4), x y z w."""
    across, along, up, whole = np.moveaxis(np.asarray(quaternions, float), -1, 0)
    rows = [1 - 2 * (along ** 2 + up ** 2), 2 * (across * along - up * whole),
            2 * (across * up + along * whole), 2 * (across * along + up * whole),
            1 - 2 * (across ** 2 + up ** 2), 2 * (along * up - across * whole),
            2 * (across * up - along * whole), 2 * (along * up + across * whole),
            1 - 2 * (across ** 2 + along ** 2)]
    return np.stack(rows, -1).reshape(*across.shape, 3, 3)


@dataclass
class Frames:
    """Where the rig's own space lies in the world at every instant."""

    turn: Numbers           # (instants, 3, 3), columns: the rig's left, up, forward in the world
    middle: Numbers         # (instants, 3), metres: where the rig's origin is
    size: float             # how much larger than the rig as it comes the player is

    @property
    def metres(self) -> float:
        """Metres a rig unit."""
        return self.size / CENTIMETRES

    def to_world(self, points: Numbers) -> Numbers:
        """(instants, points, 3) rig centimetres to world metres."""
        return self.middle[:, None] + self.metres * np.einsum("tab,tpb->tpa", self.turn, points)

    def to_rig(self, points: Numbers) -> Numbers:
        """(instants, points, 3) world metres to rig centimetres."""
        return np.einsum("tba,tpb->tpa", self.turn, points - self.middle[:, None]) / self.metres


class Rig:
    """The cut-down character, with our points on it."""

    def __init__(self, offsets: dict[str, list[float]] | None = None) -> None:
        full = geometry.Character.load_fbx(str(RIG_FILE), str(MODEL_FILE))
        names = list(full.parameter_transform.names)
        self.character = geometry.reduce_to_selected_model_parameters(
            full, np.isin(names, FREE))
        self.names = list(self.character.parameter_transform.names)
        self.place = {name: number for number, name in enumerate(self.names)}
        self.is_size = np.isin(self.names, SIZES)
        self.joint_names = list(self.character.skeleton.joint_names)
        self.rest_state = self.state(np.zeros((1, len(self.names))))[0]
        self.rest_root = self.rest_state[self.joint_names.index("root"), :3].copy()
        self.parents = np.array([self.joint_names.index(self._parent(name))
                                 for name in POINT_NAMES], np.int32)
        if offsets is None and OFFSETS_FILE.is_file():
            offsets = json.loads(OFFSETS_FILE.read_text())["offsets"]
        self.offsets = np.array([self._offset(name, offsets) for name in POINT_NAMES], np.float32)

    @staticmethod
    def _kind(name: str) -> str:
        return name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name

    def _parent(self, name: str) -> str:
        joint = ANATOMY[self._kind(name)][0]
        return "r_" + joint[2:] if name.startswith("right_") and joint[0] == "l" else joint

    def _offset(self, name: str, offsets: dict[str, list[float]] | None) -> Numbers:
        """In the parent joint's own axes, from the offset given in the neutral pose's axes."""
        kind = self._kind(name)
        neutral = np.array((offsets or {}).get(kind, ANATOMY[kind][1]), float)
        if name.startswith("right_"):
            neutral = neutral * [-1, 1, 1]
        turn = quaternion_matrix(self.rest_state[self.joint_names.index(self._parent(name)), 3:7])
        return turn.T @ neutral

    def state(self, parameters: Numbers) -> Numbers:
        """(instants, joints, 8): place, quaternion, scale of every joint, rig centimetres."""
        return np.asarray(geometry.model_parameters_to_skeleton_state(
            self.character, np.asarray(parameters, np.float64)))

    def points(self, parameters: Numbers) -> Numbers:
        """(instants, 21, 3): our points, rig centimetres."""
        state = self.state(parameters)[:, self.parents]
        return state[..., :3] + state[..., 7:] * np.einsum(
            "tpab,pb->tpa", quaternion_matrix(state[..., 3:7]), self.offsets)

    def rebase(self, frames: Frames, parameters: Numbers) -> tuple[Frames, Numbers]:
        """The same bodies with every instant's frame laid on its root: root parameters zero."""
        root = self.state(parameters)[:, self.joint_names.index("root")]
        rest = quaternion_matrix(self.rest_state[self.joint_names.index("root"), 3:7])
        turn = frames.turn @ quaternion_matrix(root[:, 3:7]) @ rest.T
        middle = frames.to_world(root[:, None, :3])[:, 0] - frames.metres * turn @ self.rest_root
        moved = np.array(parameters, float)
        moved[:, [self.place[name] for name in ROOT]] = 0
        return Frames(turn, middle, frames.size), moved


def frames_from_points(rig: Rig, points: Numbers, size: float) -> Frames:
    """Frames laid on the trunk of (instants, 19 or more, 3) world points."""
    def unit(vectors: Numbers) -> Numbers:
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)
    hips, shoulders = points[:, 11:13].mean(1), points[:, 5:7].mean(1)
    up = unit(shoulders - hips)
    left = unit(points[:, 11] - points[:, 12]) + unit(points[:, 5] - points[:, 6])
    left = unit(left - (left * up).sum(-1, keepdims=True) * up)
    turn = np.stack([left, up, np.cross(left, up)], -1)
    rest = rig.points(np.zeros((1, len(rig.names))))[0, 11:13].mean(0)
    return Frames(turn, hips - size / CENTIMETRES * turn @ rest, size)
