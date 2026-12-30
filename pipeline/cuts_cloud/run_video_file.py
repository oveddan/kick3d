"""The gap closed: a video FILE goes into the Workflow, the shots come out. Needs the patched engine (video_file_input.patch).

    PYTHONPATH=<patched inference clone>/workflows pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/run_video_file.py VIDEO
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS"] = "True"
from roboflow_workflows.execution_engine.core import ExecutionEngine  # noqa: E402

spec = json.loads((Path(__file__).resolve().parent / "cut_chunk.json").read_text())
t = time.time()
engine = ExecutionEngine.init(workflow_definition=spec, init_parameters={}, max_concurrent_steps=1)
result = engine.run(runtime_parameters={"image": {"type": "video_file", "value": sys.argv[1], "max_width": 320}})[0]
print(json.dumps({"frames": result["n_frames"], "seconds": round(time.time() - t, 1), "shots": result["shots"]}))
