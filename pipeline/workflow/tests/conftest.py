import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

WORKFLOW = Path(__file__).resolve().parents[1]
ROOT = WORKFLOW.parent
sys.path[:0] = [str(WORKFLOW), str(ROOT)]
warnings.filterwarnings("ignore")

from pitchcam.camera import Camera  # noqa: E402

VIEWS = ["live", "side", "goal", "front"]


@pytest.fixture(scope="session")
def real_joints():
    return json.loads((ROOT.parent / "experiments/first_kick/marks/bicycle/joints.json").read_text())


@pytest.fixture(scope="session")
def real_cameras():
    return json.loads((ROOT.parent / "experiments/first_kick/results/bicycle/cameras_v2.json").read_text())


def cam(d):
    return Camera(d["focal"], np.array(d["rotation"]), np.array(d["position"]), tuple(d["size"]), d["k1"])


@pytest.fixture(scope="session")
def synthetic(real_cameras):
    """Exact marks: a made-up skeleton near the real kick, projected through the real cameras into all four views."""
    truth = {  # metres, template frame (z up); a body-sized figure, ball 1.8 m up
        "head": [38.0, 5.0, 1.30], "reach_sho": [38.2, 5.1, 1.10], "reach_elb": [38.4, 5.2, 0.85], "reach_wri": [38.5, 5.3, 0.65],
        "trail_hip": [37.9, 5.0, 0.95], "trail_knee": [38.2, 4.8, 1.20], "trail_ank": [38.5, 4.7, 1.55],
        "kick_hip": [38.0, 5.1, 0.95], "kick_knee": [38.3, 5.3, 1.25], "kick_ank": [38.6, 5.4, 1.62], "ball": [38.7, 5.5, 1.80],
    }
    joints = {v: {n: {"xy": cam(real_cameras[v]).project(np.array(p)[None])[0].tolist(), "sigma": 5.0, "source": "synthetic"}
                  for n, p in truth.items()} for v in VIEWS}
    return {"truth": truth, "joints": joints, "cameras": {v: real_cameras[v] for v in VIEWS}}


def corrupt(joints, view, shift=(60.0, -60.0), only=None):
    out = copy.deepcopy(joints)
    for n, m in out[view].items():
        if only is None or n in only:
            m["xy"] = [m["xy"][0] + shift[0], m["xy"][1] + shift[1]]
    return out


@pytest.fixture(scope="session")
def workflow():
    return json.loads((WORKFLOW / "kick3d.json").read_text())


@pytest.fixture(scope="session")
def engine_run(workflow):
    import run_local

    def go(joints, cameras, views, **kw):
        out, names, no_frame = run_local.run(workflow, joints, cameras, ROOT.parent / "experiments/first_kick/frames/bicycle", views, **{"draws": 30, **kw})
        return out, names, no_frame

    return go
