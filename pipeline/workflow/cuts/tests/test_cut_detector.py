"""Cut detector tests: synthetic frames through the function, one real excerpt through the Workflow and the pipeline."""
import json
import os
import sys
import types
import warnings
from pathlib import Path

os.environ.setdefault("ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", "True")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

CUTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUTS))
from cut_common import *  # noqa: E402,F401,F403  (the block's helpers, as pasted into the Workflow)
from cut_detector import run_cut_detector  # noqa: E402
import build_cut_workflow  # noqa: E402
import run_cuts  # noqa: E402

RNG = np.random.default_rng(0)


def scene(seed, size=(90, 160)):
    """A textured colourful 'scene': smooth random blobs, so histogram and grey picture are distinctive."""
    r = np.random.default_rng(seed)
    base = r.integers(0, 256, (6, 8, 3)).astype(np.uint8)
    import cv2
    return cv2.resize(base, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)


def noisy(img):
    return np.clip(img.astype(np.int16) + RNG.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)


def detect(frames, video="v", state=None, **kw):
    state = state or types.SimpleNamespace()
    cuts, last = [], None
    for i, f in enumerate(frames):
        md = types.SimpleNamespace(video_identifier=video, frame_number=i + 1, fps=25.0)
        last = run_cut_detector(state, types.SimpleNamespace(numpy_image=f, video_metadata=md), **kw)
        if last["is_cut"]:
            cuts.append(i)
    return cuts, last, state


def test_hard_cut_found_once_and_counts_shots():
    a, b = scene(1), scene(2)
    frames = [noisy(a) for _ in range(30)] + [noisy(b) for _ in range(30)]
    cuts, last, _ = detect(frames)
    assert cuts == [30] and last["shot_index"] == 1 and last["frames_in_shot"] == 30


def test_static_scene_has_no_cuts_and_first_frame_is_shot_zero():
    cuts, last, _ = detect([noisy(scene(1)) for _ in range(40)])
    assert cuts == [] and last["shot_index"] == 0 and last["frames_in_shot"] == 40


def test_one_frame_flash_gives_one_false_cut_not_two():
    a = scene(1)
    frames = [noisy(a) for _ in range(30)]
    frames[15] = np.full_like(a, 255)
    # Known limitation: the flash itself is reported as a cut (no look-ahead); the return is blocked by min_shot_len,
    # so one false cut and no more, not two.
    assert detect(frames)[0] == [15]


def test_pan_is_not_a_cut():
    wide = scene(3, (90, 640))
    frames = [noisy(wide[:, 2 * i: 2 * i + 160]) for i in range(60)]  # 2 px per frame
    assert detect(frames)[0] == []


def test_dissolve_is_found_once():
    a, b = scene(1).astype(np.float32), scene(2).astype(np.float32)
    frames = [noisy(a.astype(np.uint8)) for _ in range(30)]
    frames += [noisy(((1 - t) * a + t * b).astype(np.uint8)) for t in np.linspace(0, 1, 12)]
    frames += [noisy(b.astype(np.uint8)) for _ in range(40)]
    cuts, _, _ = detect(frames)
    assert len(cuts) == 1 and 30 <= cuts[0] <= 45


def test_reset_when_video_identifier_changes():
    a, b = scene(1), scene(2)
    cuts, _, st = detect([noisy(a) for _ in range(20)] + [noisy(b) for _ in range(20)], video="one")
    assert cuts == [20] and st.cut_states["one"]["shot"] == 1
    cuts2, last, _ = detect([noisy(scene(5)) for _ in range(5)], video="two", state=st)  # same block instance, new video
    assert cuts2 == [] and last["shot_index"] == 0 and last["frames_in_shot"] == 5


def test_workflow_json_is_up_to_date():
    for name, wf in build_cut_workflow.build().items():
        assert json.loads((CUTS / f"{name}.json").read_text()) == wf


def test_real_excerpt_through_engine_and_pipeline():
    excerpt = CUTS / "tests" / "excerpt.mp4"  # frames 480-619 of the Ronaldo clip; true cuts at 506 and 578 -> 26 and 98
    wf = json.loads((CUTS / "cut_detector.json").read_text())
    rows, _ = run_cuts.run_engine(excerpt, wf)
    assert run_cuts.shot_starts(rows) == [0, 26, 98]
    assert rows[-1]["shot_index"] == 2
    rows, _ = run_cuts.run_pipeline(excerpt, wf)  # the video path (InferencePipeline) must agree
    assert run_cuts.shot_starts(rows) == [0, 26, 98]
