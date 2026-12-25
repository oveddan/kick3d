"""Send one inline Workflow with one custom Python block. Every call is written to out/calls.jsonl. No key is seen here."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent.parent / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"


def spec(code, inputs, outputs, run="run", image=False):
    names = (["image"] if image else []) + list(inputs)
    return {"version": "1.0",
            "inputs": ([{"type": "WorkflowImage", "name": "image"}] if image else []) + [{"type": "WorkflowParameter", "name": n} for n in inputs],
            "dynamic_blocks_definitions": [{"type": "DynamicBlockDefinition",
                "manifest": {"type": "ManifestDescription", "block_type": "Try", "description": "a test",
                             "inputs": {n: {"type": "DynamicInputDefinition", "selector_types": ["input_image"] if n == "image" else ["input_parameter"]} for n in names},
                             "outputs": {n: {"type": "DynamicOutputDefinition", "kind": []} for n in outputs}},
                "code": {"type": "PythonCode", "run_function_code": code, "run_function_name": run, "imports": []}}],
            "steps": [{"type": "Try", "name": "try", **{n: "$inputs." + n for n in names}}],
            "outputs": [{"type": "JsonField", "name": n, "selector": "$steps.try." + n} for n in outputs]}


def post(what, definition, inputs, timeout=600):
    """-> (status, answer or text, seconds). A 402 or a refusal by the helper stops the script."""
    body = json.dumps({"specification": definition, "inputs": inputs}).encode()
    t = time.time()
    status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, timeout)
    s = round(time.time() - t, 2)
    with open(HERE / "out/calls.jsonl", "a") as f:
        f.write(json.dumps({"what": what, "status": status, "seconds": s, "sent": len(body), "received": len(data)}) + "\n")
    if status == 402:
        sys.exit("402: stop")
    return status, (json.loads(data)["outputs"][0] if status == 200 else data[:3000].decode("utf8", "replace")), s
