"""The open-source Workflow engine in this process, set up as Roboflow's own server sets it up, with two differences:
model steps are asked of Roboflow's hosted models (no weights here), and every request leaves through the key helper.

    import engine; rows, seconds, sent = engine.run(spec, inputs)

Import this before anything from `inference`: the engine reads its settings once, when it is imported.
"""
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETTINGS = {
    "ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS": "True",       # the custom Python blocks; already the default in 1.10.2
    "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE": "local",          # ... in this process, not in Roboflow's sandbox; also the default
    "WORKFLOWS_STEP_EXECUTION_MODE": "remote",                  # model steps: ask the hosted model, load nothing
    "WORKFLOWS_REMOTE_API_TARGET": "hosted",
    "HOSTED_DETECT_URL": "https://serverless.roboflow.com",     # our two RF-DETR models
    "HOSTED_CORE_MODEL_URL": "https://serverless.roboflow.com",  # SAM 3
    "TELEMETRY_OPT_OUT": "True", "METRICS_ENABLED": "False", "ENABLE_BUILDER": "False", "NO_ALBUMENTATIONS_UPDATE": "1",
}
BEFORE = dict(os.environ)      # for a child process that wants other settings
os.environ.update(SETTINGS)
KEY = "held-by-keyhelper"       # not a key: the engine wants a text here; the helper drops it and adds the real one
for name in ("ROBOFLOW_API_KEY", "API_KEY"):
    os.environ.pop(name, None)
sys.path.insert(0, str(ROOT.parent / "tools/keyhelper"))
import client  # noqa: E402

LOCAL = ("127.0.0.1", "localhost", "::1")
sent, blocked, _lock = [], [], threading.Lock()


# ---- nothing leaves this process except to this machine, so a weight download cannot happen unnoticed
_connect = socket.socket.connect


def _only_here(self, address):
    if isinstance(address, tuple) and address[0] not in LOCAL:
        with _lock:
            blocked.append(str(address[0]))
        raise ConnectionRefusedError("workflows_local: no direct connection to %s" % (address[0],))
    return _connect(self, address)


socket.socket.connect = _only_here


# ---- requests -> the key helper. Our models by the helper's SDK route, the rest by its /forward route, as pipeline/live/ does. A refusal is final.
def _send(session, prepared, **kw):
    import requests
    parts = urllib.parse.urlsplit(prepared.url)
    if parts.hostname in LOCAL:
        return _plain(session, prepared, **kw)
    where = "%s://%s%s" % (parts.scheme, parts.netloc, parts.path)
    body = prepared.body.encode() if isinstance(prepared.body, str) else prepared.body
    query = urllib.parse.urlencode([(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "api_key"])
    head, t, refused = {"Content-Type": prepared.headers.get("Content-Type") or "application/json"}, time.time(), None
    if parts.hostname == "serverless.roboflow.com" and re.fullmatch(r"/3d-sports/[a-z0-9-]+", parts.path):
        ask = urllib.request.Request("%s/sdk/%s%s?%s" % (client._base(), parts.netloc, parts.path, query), body, dict(head, **{"X-Keyhelper": "1"}), method=prepared.method)
        try:
            with client._OPENER.open(ask, timeout=120) as r:
                status, data, back = r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            status, data, back = e.code, e.read(), {"Content-Type": "application/json"}
            refused = b'"keyhelper"' in data and data.decode("utf8", "replace") or None
    else:
        try:
            status, back, data = client.request(prepared.method, where + ("?" + query if query else ""), head, body, 120)
        except client.KeyHelperError as e:
            if not e.refused:
                raise requests.exceptions.ConnectionError(str(e))
            status, back, data, refused = 403, {"Content-Type": "application/json"}, json.dumps({"error": str(e)}).encode(), str(e)
    with _lock:
        sent.append(dict(method=prepared.method, url=where, status=status, seconds=round(time.time() - t, 2), refused=refused))
    r = requests.Response()
    r.status_code, r._content, r.url, r.request, r.reason = status, data, where, prepared, "refused by the key helper" if refused else ""
    r.headers.update({k: v for k, v in dict(back).items() if k.lower() == "content-type"})
    return r


import requests  # noqa: E402
_plain, requests.Session.send = requests.Session.send, _send

t0 = time.time()
from inference.core.interfaces.roboflow_platform_client import install_workflows_platform_bindings  # noqa: E402
from inference.core.interfaces.workflows_configuration import install_workflows_configuration  # noqa: E402

install_workflows_configuration()
from roboflow_workflows.execution_engine.core import ExecutionEngine  # noqa: E402

import_seconds = round(time.time() - t0, 1)


def start(spec, together=8):
    settings = install_workflows_platform_bindings({"workflows_core.api_key": KEY, "workflows_core.model_manager": None, "workflows_core.background_tasks": None, "workflows_core.thread_pool_executor": None})
    return ExecutionEngine.init(workflow_definition=json.loads(json.dumps(spec)), init_parameters=settings, max_concurrent_steps=together, workflow_id=None)


def run(spec, inputs):
    """A new engine for each request, as the server does. -> (one row a picture, seconds, the requests it sent)"""
    n, t = len(sent), time.time()
    rows = start(spec).run(runtime_parameters=json.loads(json.dumps(inputs)), serialize_results=True)
    return rows, round(time.time() - t, 2), sent[n:]


def plain(x):
    """As the service would send it: JSON and back."""
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
