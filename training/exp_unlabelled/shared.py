"""Shared by build.py, upload.py, evaluate.py."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS = Path(os.environ.get("EXP_RUNS") or HERE / "runs")     # git-ignored (dry_run.py uses a temporary folder): state of the Roboflow steps and raw model answers
NAMES = ["head", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
         "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]
# as in training/dataset/ronaldo_test/build.py
EDGES = [("neck", "head"), ("neck", "left_shoulder"), ("neck", "right_shoulder"),
         ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"), ("left_ankle", "left_toe"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("right_ankle", "right_toe")]


SPLITS = ("train", "valid", "test")
WHICH = ("a", "b")                # the first two sets; "c" (added 2026-12-22) is A without the pictures whose tested joint is unlabelled in B


def pictures_of(m, which, split):
    """The picture names of one set, from manifest.json."""
    return [n for n in m[split] if not (which == "c" and n in m["hidden_in_b"])]
KEYHELPER = HERE.parents[1] / "tools/keyhelper"


def sdk():
    """-> (roboflow, rfapi, placeholder key): the Roboflow SDK through the key helper. The key itself never comes here."""
    sys.path.insert(0, str(KEYHELPER))
    import roboflow_sdk
    return roboflow_sdk.load()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
