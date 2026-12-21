"""Whole-batch blocks: what the engine really does when a custom block gets all frames at once (see README, "Whole clip in
one block"). Probe blocks first, then the real CutDetectorBatch / CutDetectorAccumulate."""
import json
import os
import sys
import types
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", "True")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from roboflow_workflows.execution_engine.core import ExecutionEngine  # noqa: E402

CUTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUTS))
import build_cut_workflow  # noqa: E402
import run_cuts  # noqa: E402

CODE = '''
CALLS = []
def whole(self, images):
    clip = images[0]                      # offset -1: a Batch holding ONE Batch, which holds all the frames
    CALLS.append(len(clip))
    return {"n": len(clip), "calls": list(CALLS), "order": [int(im.numpy_image[0, 0, 0]) for im in clip]}
def whole_flat(self, images):             # offset 0: a plain Batch of the frames; must return one dict per frame
    return [{"idx": int(im.numpy_image[0, 0, 0]) * 2} for im in images]
def consume(self, image, order):          # per-frame block that reads the clip-level list again
    return {"pick": order[image.video_metadata.frame_number]}
def single(self, images):                 # accepts_batch_input False: called once per frame
    return {"n": len(images) if hasattr(images, "__len__") else 1}
'''
IMG = {"type": "DynamicInputDefinition", "selector_types": ["input_image"]}
O = lambda k: {"type": "DynamicOutputDefinition", "kind": [k]}  # noqa: E731


def dyn(name, fn, inputs, outputs, **kw):
    return {"type": "DynamicBlockDefinition", "manifest": {"type": "ManifestDescription", "block_type": name, "description": "p",
            "inputs": inputs, "outputs": {k: O(v) for k, v in outputs.items()}, **kw},
            "code": {"type": "PythonCode", "run_function_code": CODE, "run_function_name": fn}}


def clip(n=50, meta=False):
    out = []
    for i in range(n):
        im = np.full((8, 8, 3), i % 256, np.uint8)
        out.append({"type": "numpy_object", "value": im, "video_metadata": {
            "video_identifier": "v", "frame_number": i, "frame_timestamp": datetime.now().isoformat(), "fps": 25.0,
            "comes_from_video_file": True, "total_frames": n}} if meta else im)
    return out


def engine(blocks, steps, outputs):
    wf = {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}], "dynamic_blocks_definitions": blocks,
          "steps": steps, "outputs": [{"type": "JsonField", "name": k, "selector": s} for k, s in outputs.items()]}
    return ExecutionEngine.init(workflow_definition=wf, init_parameters={}, max_concurrent_steps=1)


WHOLE = dyn("Whole", "whole", {"images": IMG}, {"n": "integer", "calls": "list_of_values", "order": "list_of_values"},
            accepts_batch_input=True, output_dimensionality_offset=-1)


def test_one_run_call_gets_all_frames_in_order_and_emits_one_result():
    e = engine([WHOLE], [{"type": "Whole", "name": "w", "images": "$inputs.image"}],
               {"n": "$steps.w.n", "calls": "$steps.w.calls", "order": "$steps.w.order"})
    r = e.run(runtime_parameters={"image": clip(50)}, serialize_results=True)
    assert len(r) == 1  # one result row for 50 frames: dimensionality dropped by the -1 offset
    assert r[0]["n"] == 50 and r[0]["calls"] == [50]  # run() called once, with 50 items
    assert r[0]["order"] == list(range(50))  # order preserved


def test_without_the_batch_flag_run_is_called_per_frame():
    blk = dyn("Single", "single", {"images": IMG}, {"n": "integer"})
    e = engine([blk], [{"type": "Single", "name": "w", "images": "$inputs.image"}], {"n": "$steps.w.n"})
    assert len(e.run(runtime_parameters={"image": clip(7)}, serialize_results=True)) == 7


def test_back_to_per_frame_two_ways():
    flat = dyn("Flat", "whole_flat", {"images": IMG}, {"idx": "integer"}, accepts_batch_input=True)  # offset 0
    cons = dyn("Consume", "consume", {"image": IMG, "order": {"type": "DynamicInputDefinition", "selector_types": ["step_output"],
               "value_types": ["list"]}}, {"pick": "integer"})
    e = engine([WHOLE, flat, cons], [{"type": "Whole", "name": "w", "images": "$inputs.image"},
               {"type": "Flat", "name": "f", "images": "$inputs.image"},
               {"type": "Consume", "name": "c", "image": "$inputs.image", "order": "$steps.w.order"}],
               {"pick": "$steps.c.pick", "idx": "$steps.f.idx", "n": "$steps.w.n"})
    r = e.run(runtime_parameters={"image": clip(20, meta=True)}, serialize_results=True)
    assert len(r) == 20 and [x["pick"] for x in r] == list(range(20))  # clip-level list read back per frame via frame_number
    assert [x["idx"] for x in r] == [2 * i for i in range(20)]  # a batch block with offset 0 returns one dict per frame
    assert {x["n"] for x in r} == {20}  # the clip-level value is repeated on every row


def test_no_video_file_input_kind_exists():
    from roboflow_workflows.execution_engine.entities import base, types as kinds
    assert not [n for n in dir(base) + dir(kinds) if "VIDEO" in n.upper() and "FILE" in n.upper()]  # frames must be sent by the caller


def fake_clip(shots=((0, 40), (40, 80), (80, 110))):
    rng = [np.random.default_rng(k) for k in range(10, 20)]
    import cv2
    scenes = [cv2.resize(r.integers(0, 256, (6, 8, 3)).astype(np.uint8), (160, 90), interpolation=cv2.INTER_CUBIC) for r in rng]
    return [np.clip(scenes[k].astype(np.int16) + np.random.default_rng(i).integers(-3, 4, (90, 160, 3)), 0, 255).astype(np.uint8)
            for k, (a, b) in enumerate(shots) for i in range(a, b)]


def batch_engine():
    return ExecutionEngine.init(workflow_definition=build_cut_workflow.build()["cut_batch"], init_parameters={}, max_concurrent_steps=1)


def test_cut_batch_block_synthetic_cuts_and_flash():
    frames = fake_clip()
    flash = list(frames)
    flash[20] = np.full_like(flash[20], 255)  # one-frame flash inside shot 0
    for f in (frames, flash):
        r = batch_engine().run(runtime_parameters={"image": f, "fps": 25.0}, serialize_results=True)
        assert len(r) == 1 and r[0]["n_frames"] == 110
        assert [s[0] for s in r[0]["shots"]] == [0, 40, 80]  # the flash is NOT a cut when the whole clip is known
        assert r[0]["shot_index"][39] == 0 and r[0]["shot_index"][40] == 1 and r[0]["shot_index"][-1] == 2


def test_cut_batch_block_on_real_excerpt_matches_frame_by_frame():
    excerpt = CUTS / "tests" / "excerpt.mp4"
    wf = build_cut_workflow.build()
    result, _, _ = run_cuts.run_batch(excerpt, wf["cut_batch"], width=0)
    assert [s[0] for s in result[0]["shots"]] == [0, 26, 98]
    rows, _ = run_cuts.run_engine(excerpt, wf["cut_detector"])
    assert run_cuts.shot_starts(rows) == [0, 26, 98]


def test_accumulate_block_emits_at_last_frame_of_a_file_only():
    wf = build_cut_workflow.build()["cut_accumulate"]
    rows, _ = run_cuts.run_engine(CUTS / "tests" / "excerpt.mp4", wf)  # engine path: metadata carries total_frames
    assert [r["done"] for r in rows].count(True) == 1 and rows[-1]["done"]
    assert [s[0] for s in rows[-1]["shots"]] == [0, 26, 98]
    rows, _ = run_cuts.run_pipeline(CUTS / "tests" / "excerpt.mp4", wf)  # InferencePipeline fills total_frames itself
    assert rows[-1]["done"] and [s[0] for s in rows[-1]["shots"]] == [0, 26, 98]


def test_accumulate_block_never_finishes_without_total_frames():
    wf = build_cut_workflow.build()["cut_accumulate"]
    e = ExecutionEngine.init(workflow_definition=wf, init_parameters={}, max_concurrent_steps=1)
    done = []
    for i, f in enumerate(fake_clip()):
        meta = {"video_identifier": "live", "frame_number": i + 1, "fps": 25.0, "comes_from_video_file": False,
                "frame_timestamp": datetime.now().isoformat()}
        done.append(e.run(runtime_parameters={"image": {"type": "numpy_object", "value": f, "video_metadata": meta}},
                          serialize_results=True)[0]["done"])
    assert not any(done)  # a live stream has no end: use the frame-by-frame block there
