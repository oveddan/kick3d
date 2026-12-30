"""What can remember things between frames of one video, when ExecutionEngine.run is called once per frame?

Each test builds a tiny Workflow, compiles it once, runs five frames and checks what a block saw. Findings are in
cuts/README.md. Frame numbers go in through the image dict's `video_metadata` (that is how InferencePipeline does it).
"""
import os
import warnings
from datetime import datetime

os.environ.setdefault("ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", "True")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from roboflow_workflows.execution_engine.core import ExecutionEngine  # noqa: E402

PROBE = '''
STATE = {"n": 0}
def probe(self, image):
    STATE["n"] += 1
    self.calls = getattr(self, "calls", 0) + 1
    md = image.video_metadata
    return {"module_n": STATE["n"], "self_n": self.calls, "vid": md.video_identifier, "frame": md.frame_number}
'''
KINDS = {"module_n": "integer", "self_n": "integer", "vid": "string", "frame": "integer"}
PROBE_BLOCK = {"type": "DynamicBlockDefinition", "manifest": {
    "type": "ManifestDescription", "block_type": "Probe", "description": "probe",
    "inputs": {"image": {"type": "DynamicInputDefinition", "selector_types": ["input_image"]}},
    "outputs": {k: {"type": "DynamicOutputDefinition", "kind": [v]} for k, v in KINDS.items()}},
    "code": {"type": "PythonCode", "run_function_code": PROBE, "run_function_name": "probe"}}


def workflow(extra_steps=(), extra_outputs=()):
    return {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "dynamic_blocks_definitions": [PROBE_BLOCK],
            "steps": [{"type": "Probe", "name": "p", "image": "$inputs.image"}, *extra_steps],
            "outputs": [{"type": "JsonField", "name": "p", "selector": "$steps.p.*"}, *extra_outputs]}


def frames(engine, n=5, video="A", with_meta=True):
    out = []
    for i in range(n):
        img = np.zeros((8, 8, 3), np.uint8)
        if with_meta:
            img = {"type": "numpy_object", "value": img, "video_metadata": {
                "video_identifier": video, "frame_number": i + 1, "fps": 25.0,
                "frame_timestamp": datetime.now().isoformat(), "comes_from_video_file": True}}
        out.append(engine.run(runtime_parameters={"image": img}, serialize_results=True)[0])
    return out


def compile_(wf):
    return ExecutionEngine.init(workflow_definition=wf, init_parameters={}, max_concurrent_steps=1)


def test_state_on_self_survives_between_runs_but_not_recompiles():
    a, b = compile_(workflow()), compile_(workflow())
    assert [r["p"]["self_n"] for r in frames(a)] == [1, 2, 3, 4, 5]
    assert [r["p"]["self_n"] for r in frames(b)] == [1, 2, 3, 4, 5]  # a new engine starts from zero


def test_module_level_state_survives_and_leaks_across_compiles():
    n = [r["p"]["module_n"] for r in frames(compile_(workflow()))]
    n2 = [r["p"]["module_n"] for r in frames(compile_(workflow()))]
    assert n[-1] - n[0] == 4 and n2[0] == n[-1] + 1  # the second engine continued where the first stopped


def test_video_metadata_reaches_the_block():
    rows = frames(compile_(workflow()), video="clip.mp4")
    assert [r["p"]["frame"] for r in rows] == [1, 2, 3, 4, 5] and rows[0]["p"]["vid"] == "clip.mp4"
    bare = frames(compile_(workflow()), n=2, with_meta=False)  # bare numpy image: no identity, frame number 0
    assert bare[0]["p"]["frame"] == 0 and bare[0]["p"]["vid"] == "image"


def test_buffer_block_keeps_recent_values():
    wf = workflow([{"type": "roboflow_core/buffer@v1", "name": "buf", "data": "$steps.p.frame", "length": 3, "pad": False}],
                  [{"type": "JsonField", "name": "buf", "selector": "$steps.buf.output"}])
    assert [r["buf"] for r in frames(compile_(wf))][-1] == [5, 4, 3]  # newest first


def test_frame_delay_returns_value_from_earlier_frame():
    wf = workflow([{"type": "roboflow_core/frame_delay@v1", "name": "prev", "image": "$inputs.image",
                    "data": "$steps.p.frame", "offset": -1, "default_value": -1}],
                  [{"type": "JsonField", "name": "prev", "selector": "$steps.prev.output"}])
    assert [r["prev"] for r in frames(compile_(wf))] == [-1, 1, 2, 3, 4]


def test_cache_set_then_get_across_frames():
    wf = workflow([{"type": "roboflow_core/cache_get@v1", "name": "get", "image": "$inputs.image", "key": "k"},
                   {"type": "roboflow_core/cache_set@v1", "name": "set", "image": "$inputs.image", "key": "k",
                    "value": "$steps.p.frame"}],
                  [{"type": "JsonField", "name": "got", "selector": "$steps.get.output"}])
    got = [r["got"] for r in frames(compile_(wf), video="cache-test")]
    print("cache_get saw:", got)
    assert got[0] is False and got[-1] is not False  # a miss on frame 1, then values written by earlier frames
