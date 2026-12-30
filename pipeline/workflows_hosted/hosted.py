"""Send a Workflow definition with its inputs to Roboflow's hosted service, through the key helper. No key is seen or sent from here."""
import base64
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
calls, lock = [], threading.Lock()


def image(data):
    """bytes of a JPEG or PNG, or the path of one"""
    return {"type": "base64", "value": base64.b64encode(data if isinstance(data, bytes) else Path(data).read_bytes()).decode()}


def run(name, inputs, timeout=300, tries=2):
    """-> (outputs: one row per picture, seconds). Raises RuntimeError with the service's own words."""
    spec = json.loads((HERE / (name + ".json")).read_text())
    body = json.dumps({"specification": spec, "inputs": inputs}).encode()
    for k in range(tries):
        t = time.time()
        status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, timeout)
        seconds = time.time() - t
        with lock:
            calls.append((name, status, round(seconds, 2), len(body), len(data)))
        if status == 200:
            return json.loads(data)["outputs"], seconds
        broken = status >= 500 or status == 429 or b"webexec server" in data or b"Modal endpoint" in data      # the last: the Python sandbox itself failed, which the service calls a 400
        if not broken or k == tries - 1:
            raise RuntimeError("%s: HTTP %d %s" % (name, status, data[:1500].decode("utf8", "replace")))
        time.sleep(2)
