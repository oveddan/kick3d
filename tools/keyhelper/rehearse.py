#!/usr/bin/env python3
"""Rehearsal of the key helper with a fake `op`, fake keys and a fake upstream on 127.0.0.1. No 1Password, no real network, no money.

    python3 -I -B tools/keyhelper/rehearse.py [--work NEW_DIR] [--helper-python /usr/bin/python3] [--script-python PYTHON]
    (the wired scripts need numpy and cv2: --script-python, or else this Python, .venv or training/exp_unlabelled/.venv, whichever has them.
    The Roboflow SDK part needs training/exp_unlabelled/.venv: `uv sync` in that folder)

Every child process may connect to 127.0.0.1 only, and is stopped from running any `op` but the fake one. The helper's connections to the real
host names are pointed at the fake upstream. Writes only in the work folder, which must not exist yet. pipeline/step1/pick is copied, never written.
"""
import argparse
import base64
import collections
import http.client
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import client  # noqa: E402
from keyhelper import KEY_VARIABLES  # noqa: E402

KEYS = {"openrouter": "test-openrouter-key+not/real=1",
        "roboflow": "test-roboflow-key/not+real=2",
        "fal": "test-fal-key+not/real:secret=3"}
# made-up names of the 1Password items, for the fake `op`
OP_NAMES = {"KICK3D_OP_OPENROUTER_REFERENCE": "op://test-vault/test-openrouter-item/credential", "KICK3D_OP_OPENROUTER_ACCOUNT": "test-account",
            "KICK3D_OP_ROBOFLOW_ITEM": "test roboflow item", "KICK3D_OP_ROBOFLOW_ACCOUNT": "test-account",
            "KICK3D_OP_FAL_ITEM": "test fal item", "KICK3D_OP_FAL_ACCOUNT": "test-account"}

CLOUD_JOBS = re.compile("^/(?:data-staging|batch-processing)/v1(?:/|$)")

GUARD = r'''
import os, socket, subprocess, sys
sys.dont_write_bytecode = True
FAKE_OP, BLOCKED = %(op)r, %(blocked)r
def note(what):
    with open(BLOCKED, "a") as f: f.write(what + "\n")
    raise RuntimeError("REHEARSAL blocked: " + what)
_connect = socket.socket.connect
def connect(self, addr):
    if isinstance(addr, tuple) and addr[0] != "127.0.0.1": note("connect " + str(addr[0]))
    return _connect(self, addr)
socket.socket.connect = connect
_init = subprocess.Popen.__init__
def init(self, args, *a, **k):
    first = args if isinstance(args, str) else str(args[0])
    if (os.path.basename(first.split()[0]) == "op" and first != FAKE_OP) or "/opt/homebrew/bin/op" in str(args): note("run " + first)
    _init(self, args, *a, **k)
subprocess.Popen.__init__ = init
'''

HELPER_DRIVER = r'''
import sys
sys.path[:0] = [%(secret)r, %(here)r]
import guard
import http.client
from pathlib import Path
import keyhelper as K
K.OP = guard.FAKE_OP
if sys.argv[1] == "--as-real":     # pretend the fake is the real CLI, to see the test-upstream flag refused without going near the real one
    K.REAL_OP = guard.FAKE_OP
K.LOG_DIR = Path(%(log)r)
_real = K.connect
def connect(scheme, host, port, timeout):
    if scheme == "https":
        return http.client.HTTPConnection("127.0.0.1", %(port)d, timeout=timeout)
    return _real(scheme, host, port, timeout)
K.connect = connect
sys.exit(K.main([a for a in sys.argv[1:] if a != "--as-real"]))
'''

SCRIPT_DRIVER = r'''
import importlib.util, sys
sys.path.insert(0, %(secret)r)
import guard
from pathlib import Path
path = Path(sys.argv[1])
sys.path.insert(0, str(path.parent))
spec = importlib.util.spec_from_file_location(path.stem, str(path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for m in (mod, getattr(mod, "S", None), getattr(mod, "R", None)):
    if m is not None and hasattr(m, "OP"): m.OP = guard.FAKE_OP
sys.argv = [str(path)] + sys.argv[2:]
sys.exit(mod.main(sys.argv[1:]))
'''

SDK_SCRIPT = r"""
import json, os, sys
sys.path[:0] = [%(secret)r, %(here)r]
import guard
import roboflow_sdk
roboflow, rfapi, KEY = roboflow_sdk.load()
import requests
out = {}
ws = roboflow.Roboflow(api_key=KEY).workspace()
out["workspace"] = ws.url
p = ws.create_project("unlabelled-exp-a", "keypoint-detection", "Private", "player")
out["project"] = p.id
out["zip"] = ws.upload_dataset(sys.argv[1], "unlabelled-exp-a", use_zip_upload=True, poll_interval=0.01)["status"]
out["single"] = p.single_upload(image_path=sys.argv[1] + "/x.jpg", annotation_path=sys.argv[1] + "/_annotations.coco.json", split="train", tag_names=["a b"])["image"]["id"]
out["version"] = p.generate_version({"preprocessing": {}, "augmentation": {}})
out["export"] = p.version(1).export("coco")
out["recipe"] = rfapi.get_train_recipe(KEY, ws.url, "unlabelled-exp-a", "1", model_type="m")["template"]
out["training"] = rfapi.create_training_v2(KEY, ws.url, "unlabelled-exp-a", "1", model_type="m", epochs=1)["trainingId"]
model = p.version(1).trainings()[0].models[0]
r = requests.post(rfapi.API_URL.replace("api.", "serverless.") + "/" + model.model_id, params={"api_key": KEY}, data=b"x")
out["predict"] = [r.status_code, model.model_id]
refused = []
for call in (lambda: rfapi.delete_project(KEY, ws.url, "unlabelled-exp-a"), lambda: rfapi.get_billing_usage(KEY, ws.url), lambda: rfapi.get_project(KEY, ws.url, "someone-elses"),
             lambda: rfapi.cancel_training_v2(KEY, ws.url, "unlabelled-exp-a", "1"), lambda: rfapi.workspace_delete_images(KEY, ws.url, ["x"])):
    try: call(); refused.append(False)
    except Exception as e: refused.append("allowlist" in str(e))
out["refused"] = refused
print("OUT" + json.dumps(out))
"""

OP_STUB = '''#!/bin/sh
echo "${OP_ACCOUNT:-}|$*" >> '%(log)s'
fail=$(cat '%(fail)s' 2>/dev/null)
case "$*" in
  "read op://"*) [ "$fail" = openrouter ] && { echo "[ERROR] authorization dismissed" >&2; exit 1; }; echo '%(openrouter)s';;
  *"test roboflow item"*) [ "$fail" = roboflow ] && { echo "[ERROR] authorization dismissed" >&2; exit 1; }
     echo '{"fields":[{"type":"STRING","value":"not-this"},{"type":"CONCEALED","value":"%(roboflow)s"}]}';;
  *"test fal item"*) [ "$fail" = fal ] && { echo "[ERROR] authorization dismissed" >&2; exit 1; }; echo '%(fal)s';;
  *) exit 1;;
esac
'''


def key_forms(key):
    raw = key.encode()
    forms = [key, urllib.parse.quote(key), urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key), key.replace("/", "\\/")]
    forms += [f.replace("%2B", "%2b").replace("%2F", "%2f").replace("%3D", "%3d").replace("%3A", "%3a") for f in forms]
    for b in (base64.b64encode(raw), base64.urlsafe_b64encode(raw)):
        forms.append(b.decode().rstrip("="))
    return [f.encode() for f in forms]


NEEDLES = [f for k in KEYS.values() for f in key_forms(k)]


def leaked(data):
    return any(n in data for n in NEEDLES)


class Upstream:
    def __init__(self):
        self.seen, self.polls, self.jobs, self.lock = [], {}, 0, threading.Lock()
        self.meet = threading.Barrier(2)
        self.met = 0
        self.cut_status = False     # True: fal's job status answers stop halfway
        up = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj, headers=()):
                data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path.partition("?")[0]
                auth = self.headers.get("Authorization")
                keeps_body = (path == "/initialise_webrtc_worker" or "/workflow-evals" in path
                              or CLOUD_JOBS.search(path))
                with up.lock:
                    up.seen.append({"method": self.command, "host": self.headers.get("Host"), "path": path, "target": self.path,
                                    "auth": auth, "headers": {k.lower(): v for k, v in self.headers.items()},
                                    "body": body if keeps_body else None})
                if path.startswith("/cdn/"):
                    return self.send(200, b"ply fake mesh")
                if self.headers.get("Host") == "api.roboflow.com" or path.startswith(("/unlabelled-exp-", "/fake-ws/", "/initialise_webrtc_worker", "/workflows/blocks/")):
                    return self.sdk(path, auth)
                service = "openrouter" if path.startswith("/api/") else "roboflow" if path.startswith("/sam3/") else "fal"
                if auth != "%s %s" % ("Key" if service == "fal" else "Bearer", KEYS[service]):
                    return self.send(401, {"error": "bad key"})
                if path == "/api/v1/chat/completions":
                    return self.chat(json.loads(body), auth)
                if path == "/api/v1/models":
                    return self.send(200, {"data": []})
                if path == "/api/v1/generation" and "how=" in self.path:
                    return self.badly(self.path.rpartition("how=")[2])
                if path == "/api/v1/generation":
                    time.sleep(3)
                    return self.send(200, {})
                if path == "/sam3/concept_segment":
                    square = [[0, 0], [4000, 0], [4000, 4000], [0, 4000]]
                    return self.send(200, {"prompt_results": [{"prompt_index": 0, "predictions": [{"masks": [square], "confidence": 0.9}]}]})
                if path == "/storage/upload/initiate":
                    return self.send(200, {"upload_url": up.base + "/cdn/upload", "file_url": up.base + "/cdn/file"})
                if self.command == "POST":
                    with up.lock:
                        up.jobs += 1
                        n = up.jobs
                    r = "https://queue.fal.run/fal-ai/sam-3/requests/%d" % n
                    return self.send(200, {"request_id": str(n), "status_url": r + "/status", "response_url": r})
                if path.endswith("/status"):
                    if up.cut_status:
                        return self.badly("cut")
                    up.polls[path] = up.polls.get(path, 0) + 1
                    return self.send(200, {"status": "COMPLETED" if up.polls[path] > 1 else "IN_PROGRESS"})
                return self.send(200, {"metadata": {"num_people": 0, "people": []}, "meshes": [{"url": up.base + "/cdn/mesh.ply"}]})

            def sdk(self, path, auth):
                """Just enough of api.roboflow.com for the SDK. Every answer quotes the key."""
                if auth != "Bearer " + KEYS["roboflow"]:
                    return self.send(401, {"error": "bad key"})
                version = {"id": "fake-ws/unlabelled-exp-a/1", "augmentation": {}, "created": 0, "images": 1, "preprocessing": {}, "splits": {}, "exports": [], "generating": False, "progress": 1}
                project = {"id": "fake-ws/unlabelled-exp-a", "name": "unlabelled-exp-a", "type": "keypoint-detection", "public": False, "annotation": "player", "classes": {},
                           "colors": {}, "created": 0, "updated": 0, "images": 1, "splits": {}, "unannotated": 0, "versions": 1}
                answer = {"/webrtc_turn_config": {"iceServers": []}, "/initialise_webrtc_worker": {"type": "answer", "sdp": "v=0"}, "/": {"workspace": "fake-ws"}, "/fake-ws": {"workspace": {"name": "fake", "url": "fake-ws", "members": 1, "projects": []}}, "/fake-ws/projects": project,
                          "/fake-ws/unlabelled-exp-a": {"project": project, "versions": [version]}, "/fake-ws/unlabelled-exp-a/upload/zip": {"taskId": "t1", "signedUrl": up.base + "/cdn/zip"},
                          "/fake-ws/upload/zip/t1": {"status": "completed"}, "/dataset/unlabelled-exp-a/upload": {"success": True, "id": "i1"},
                          "/dataset/unlabelled-exp-a/annotate/i1": {"success": True}, "/fake-ws/unlabelled-exp-a/generate": {"message": "ok", "version": 1},
                          "/fake-ws/unlabelled-exp-a/1": {"version": version}, "/fake-ws/unlabelled-exp-a/1/coco": {"export": {"link": "x"}},
                          "/fake-ws/unlabelled-exp-a/1/v2/trainings/recipe": {"template": {"n": 1}},
                          "/fake-ws/unlabelled-exp-a/1/v2/trainings": {"trainingId": "r1"} if self.command == "POST" else {"trainings": [{"id": "r1"}]},
                          "/fake-ws/unlabelled-exp-a/1/v2/trainings/get": {"trainingId": "r1", "models": [{"modelId": "fake-ws/unlabelled-exp-a-1"}]},
                          "/fake-ws/unlabelled-exp-a-1": {"predictions": []}}.get(path)
                if path == "/workflows/blocks/describe":
                    answer = {"blocks": [], "echo": self.headers.get("Authorization", "")}
                if path.startswith("/workspaces/3d-sports/workflow-evals"):
                    answer = {"id": "e1", "items": [], "uploadUrl": up.base + "/cdn/upload"}
                if CLOUD_JOBS.search(path):
                    answer = {"id": "j1"}
                if answer is None:
                    return self.send(404, {"error": "no such path in the rehearsal"})
                self.send(200, dict(answer, echo=[KEYS["roboflow"], auth]), [("Location", "https://x.invalid/"), ("X-Secret", KEYS["roboflow"])])

            def badly(self, how):
                """cut: 11 bytes of a promised 1000. cut-chunked: a chunk that stops halfway. drip-body, drip-head: a byte every 0.2 s for 8 s."""
                self.close_connection = True
                head = {"cut": b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n", "drip-body": b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n",
                        "cut-chunked": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n64\r\n", "drip-head": b"HTTP/1.1 200 OK\r\nX-Slow: "}[how]
                self.wfile.write(head)
                if how.startswith("cut"):
                    return self.wfile.write(b'{"data": [1')
                try:
                    for _ in range(40):
                        self.wfile.write(b"x")
                        time.sleep(0.2)
                except OSError:      # the helper hung up
                    with up.lock:
                        up.hung_up += 1

            def chat(self, ask, auth):
                model, content = ask["model"], ask["messages"][0]["content"]
                text = content if isinstance(content, str) else content[0]["text"]
                key = KEYS["openrouter"]
                if model == "echo/error":
                    echo = " ".join([auth, key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key),
                                     base64.b64encode(key.encode()).decode(), KEYS["fal"], KEYS["roboflow"]])
                    return self.send(401, {"error": {"message": "you sent " + echo}},
                                     [("X-Request-Id", key), ("Location", "https://x.invalid/?k=" + urllib.parse.quote(key, safe="")), ("X-Secret", key)])
                if model == "echo/redirect":
                    return self.send(302, {}, [("Location", up.elsewhere + "/steal")])
                if "CONCURRENT" in text:
                    try:
                        up.meet.wait(timeout=10)
                        with up.lock:
                            up.met += 1
                    except threading.BrokenBarrierError:
                        pass
                answer = "fine from " + model
                if "contact sheet of ONE shot" in text:
                    answer = json.dumps({"description": "a player kicks", "kind": "live_play", "kick_visible": True, "framing": "wide",
                                         "pitch_lines_visible": "few", "main_player_visible_fraction": 1, "contact_tile": 3,
                                         "slow_motion": False, "confidence": 0.9})
                elif "whole football" in text:
                    answer = json.dumps({"clusters": [{"id": 1, "shots": [1, 2], "action": "a kick"}], "main_cluster": 1,
                                         "shots": [{"shot": n, "kind": "live", "shows_main_action": True, "confidence": 1, "reason": "x"} for n in (1, 2)]})
                self.send(200, {"choices": [{"message": {"content": answer}}], "usage": {"cost": 0.001, "prompt_tokens": 1, "completion_tokens": 1}})

            do_GET = do_POST = do_PUT = handle_any

        class E(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                up.stolen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()

            do_POST = do_GET

        self.stolen, self.hung_up = [], 0
        self.base, self.elsewhere = (serve(H), serve(E))


def serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.handle_error = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % server.server_address[1]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_work(given):
    """A new, empty folder. One that exists is refused, never emptied."""
    if not given:
        return Path(tempfile.mkdtemp(prefix="keyhelper-rehearsal-")).resolve()
    work = Path(given).resolve()
    try:
        work.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit("--work %s already exists: name a new folder (nothing was touched)" % work)
    return work


CLOUD_BATCH = "/data-staging/v1/external/3d-sports/batches/kick3d-b1"
CLOUD_JOB = "/batch-processing/v1/external/3d-sports/jobs/kick3d-j1"
CLOUD_SOURCES, CLOUD_STREAMS = "/3d-sports/video-sources/v1", "/3d-sports/video-jobs/v1"
CLOUD_JOB_ASK = {"type": "simple-video-processing-v1", "processingTimeoutSeconds": 3600, "jobInput": {"type": "staging-batch-input-v1", "batchId": "kick3d-b1"},
                 "computeConfiguration": {"type": "compute-configuration-v2"},
                 "processingSpecification": {"type": "workflows-processing-specification-v1", "workspace": "3d-sports", "workflowId": "kick3d-stream-timing",
                                             "imageInputName": "image", "persistImagesOutputs": False, "aggregationFormat": "jsonl"}}
CLOUD_STREAM_ASK = {"workflowUrl": "kick3d-stream-timing", "processorSize": "gpu-s-v1", "workflowParameters": {}}


CLOUD_JOB_STARTS_ALLOWED = 5     # the helper's default cap


def cloud_jobs_allowed():
    """(method, path with its query, body or None) of every Cloud Jobs call that must go through."""
    return [("POST", CLOUD_BATCH + "/upload/video?fileName=source.mp4&displayName=kick3d-b1", None), ("GET", CLOUD_BATCH + "/count", None),
            ("GET", CLOUD_BATCH + "/shards?nextPageToken=p2", None), ("GET", CLOUD_BATCH + "-export/parts", None),
            ("GET", CLOUD_BATCH + "-export/list?partName=results&nextPageToken=p2", None), ("POST", CLOUD_JOB, CLOUD_JOB_ASK), ("GET", CLOUD_JOB, None),
            ("GET", CLOUD_JOB + "/stages", None),
            ("GET", CLOUD_JOB + "/stages/processing/tasks?nextPageToken=p2", None),
            ("GET", CLOUD_JOB + "/logs", None),
            ("GET", CLOUD_JOB + "/logs?nextPageToken=p2&severity=ERROR&pageSize=100", None)]


def cloud_streaming_calls():
    """Every Cloud Streaming call the helper once let through, with its body: refused now, except reading the list of video jobs and one job's record (allowed again on 2026-12-29)."""
    interface = CLOUD_SOURCES + "/workflow-interface?workflowUrl="
    page = "https%3A%2F%2Fapp.roboflow.com%2F3d-sports%2Fworkflows%2Fedit%2Fkick3d-stream-timing"
    return [("GET", CLOUD_SOURCES, None), ("GET", interface + "kick3d-stream-timing", None),
            ("GET", interface + page, None), ("POST", CLOUD_SOURCES + "/s1/jobs", CLOUD_STREAM_ASK),
            ("GET", CLOUD_STREAMS + "?activeOnly=maybe", None), ("GET", CLOUD_STREAMS + "?other=1", None),
            ("GET", CLOUD_STREAMS + "/j1/results", None), ("GET", CLOUD_STREAMS + "/j1", {}),
            ("POST", CLOUD_STREAMS, None), ("POST", CLOUD_STREAMS + "/j1/cancel", None),
            ("POST", CLOUD_STREAMS + "/j1/results/subscribe", None),
            ("POST", CLOUD_STREAMS + "/j1/results/subscribe", {})]


def cloud_jobs_refused():
    """The same for calls that must be refused."""
    other = "/data-staging/v1/external/other-ws/batches/kick3d-b1"
    paths = [("POST", other + "/upload/video"), ("GET", other + "/list"), ("POST", "/batch-processing/v1/external/other-ws/jobs/kick3d-j1"),
             ("GET", "/other-ws/video-sources/v1"), ("POST", "/other-ws/video-jobs/v1/j1/cancel"),                                        # another workspace
             ("GET", "/data-staging/v1/external/3d-sports/batches/someone-elses/list"), ("GET", "/batch-processing/v1/external/3d-sports/jobs/someone-elses"),
             ("GET", "/data-staging/v1/external/3d-sports/batches"), ("GET", "/batch-processing/v1/external/3d-sports/jobs"),             # not ours
             ("DELETE", CLOUD_BATCH), ("GET", CLOUD_BATCH), ("POST", CLOUD_BATCH + "/upload/image"), ("POST", CLOUD_BATCH + "/bulk-upload/video-references"),
             ("PUT", CLOUD_BATCH + "/upload/video"), ("GET", CLOUD_BATCH + "/../someone-elses/list"), ("GET", CLOUD_BATCH + "%2F..%2Fx/list"),
             ("POST", CLOUD_JOB + "/abort"), ("POST", CLOUD_JOB + "/restart"),
             ("DELETE", CLOUD_JOB), ("POST", CLOUD_JOB + "/logs"),
             ("GET", CLOUD_JOB + "/stages/Not.A.Stage/tasks"),
             ("GET", CLOUD_JOB + "/stages/" + "s" * 33 + "/tasks"), ("POST", CLOUD_SOURCES),
             ("DELETE", CLOUD_SOURCES + "/s1"), ("POST", CLOUD_STREAMS + "/j1/watch")]
    queries = [("GET", CLOUD_BATCH + "/count?x=1"), ("POST", CLOUD_BATCH + "/upload/video?fileName=..%2Fa.mp4"), ("POST", CLOUD_BATCH + "/upload/video?displayName=other"),
               ("GET", CLOUD_BATCH + "/list?partName=a&partName=b"), 
               ("GET", CLOUD_JOB + "/logs?x=1"), ("GET", CLOUD_JOB + "/logs?severity=a&severity=b"),
               ("GET", CLOUD_JOB + "?workflowUrl=kick3d-stream-timing")]
    specification = CLOUD_JOB_ASK["processingSpecification"]
    jobs = [None, [], dict(CLOUD_JOB_ASK, processingTimeoutSeconds=3601), dict(CLOUD_JOB_ASK, processingTimeoutSeconds=True), dict(CLOUD_JOB_ASK, notificationsURL="https://x.invalid/"),
            {k: v for k, v in CLOUD_JOB_ASK.items() if k != "processingTimeoutSeconds"}, dict(CLOUD_JOB_ASK, type="trt-compilation-v1"), dict(CLOUD_JOB_ASK, maxParallelTasks=9),
            dict(CLOUD_JOB_ASK, jobInput={"type": "staging-batch-input-v1", "batchId": "other"}), dict(CLOUD_JOB_ASK, jobInput={"type": "staging-batch-input-v1", "batchId": 1}),
            dict(CLOUD_JOB_ASK, computeConfiguration={"type": "compute-configuration-v2", "machineType": "gpu"}),
            dict(CLOUD_JOB_ASK, processingSpecification=dict(specification, workflowId="other")), dict(CLOUD_JOB_ASK, processingSpecification=dict(specification, workspace="other-ws"))]
    unwanted_bodies = [("GET", CLOUD_JOB + "/logs", {}),
                       ("POST", CLOUD_BATCH + "/upload/video", {"x": 1})]
    return ([(method, path, None) for method, path in paths + queries]
            + [("POST", CLOUD_JOB, ask) for ask in jobs]
            + unwanted_bodies + cloud_streaming_calls())


def rehearse_cloud_jobs(check, sdk_status, helper, up):
    """Cloud Jobs: what goes through, what is refused, and the cap on starting them."""
    def ask_helper(method, path, ask):
        body = b"" if ask is None else json.dumps(ask).encode()
        return sdk_status(method, "api.roboflow.com" + path, headers={"X-Keyhelper": "1", "Idempotency-Key": "k1"}, body=body)

    wrong = []
    for method, path, ask in cloud_jobs_allowed():
        code, _, answer = ask_helper(method, path + ("&" if "?" in path else "?") + "api_key=placeholder", ask)
        seen = up.seen[-1]
        sent_as_asked = seen["method"] == method and seen["target"] == path and (json.loads(seen["body"]) if seen["body"] else None) == ask
        if code != 200 or leaked(answer) or not sent_as_asked or seen["auth"] != "Bearer " + KEYS["roboflow"] or seen["headers"].get("idempotency-key") != "k1":
            wrong.append((method, path, code))
    check("/sdk/: Cloud Jobs: a video, a job, its stages, tasks and log go through for our own "
          "workspace, with the key as a Bearer header only, answers scrubbed",
          not wrong, str(wrong))
    count = len(up.seen)
    wrong = [(method, path, ask) for method, path, ask in cloud_jobs_refused()
             if ask_helper(method, path, ask)[0] != 403]
    on_other_host = sdk_status("GET", "serverless.roboflow.com" + CLOUD_JOB)[0]
    by_forward = helper.forward("https://api.roboflow.com" + CLOUD_JOB, body=json.dumps(CLOUD_JOB_ASK).encode())[0]
    check("/sdk/: Cloud Jobs: other workspaces, batches, Workflows, machines, queries and hosts, "
          "deleting, aborting and every Cloud Streaming call but reading the job list and one job are refused (403), nothing is sent",
          not wrong and on_other_host == by_forward == 403 and len(up.seen) == count, str((wrong, on_other_host, by_forward)))
    starts_left = CLOUD_JOB_STARTS_ALLOWED - 1      # the allowed list above started one
    codes = [ask_helper("POST", CLOUD_JOB, CLOUD_JOB_ASK)[0] for _ in range(starts_left)]
    count = len(up.seen)
    code, _, answer = ask_helper("POST", CLOUD_JOB, CLOUD_JOB_ASK)
    sent_nothing = len(up.seen) == count
    status = json.loads(helper.raw("GET", "/status")[2])
    check("/sdk/: Cloud Jobs: one start beyond the cap of 5 gets 429 and is not sent, "
          "/status shows it, reading still works",
          codes == [200] * starts_left and code == 429 and b"5 Cloud Job starts" in answer
          and sent_nothing and status["cloud_job_starts"] == {"calls": CLOUD_JOB_STARTS_ALLOWED,
                                             "limit": CLOUD_JOB_STARTS_ALLOWED}
          and ask_helper("GET", CLOUD_JOB, None)[0] == 200, str((codes, code, answer, status)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", help="a folder that does not exist yet (default: a new temporary one)")
    ap.add_argument("--helper-python", default=shutil.which("python3") or sys.executable)
    ap.add_argument("--script-python", help="a Python with numpy and cv2, for the wired scripts")
    args = ap.parse_args()
    sdk_python = ROOT / "training/exp_unlabelled/.venv/bin/python"

    def has(python, *modules):
        return Path(python).exists() and subprocess.run([str(python), "-B", "-c", "import " + ", ".join(modules)], capture_output=True).returncode == 0

    choices = [args.script_python] if args.script_python else [sys.executable, ROOT / ".venv/bin/python", sdk_python]
    script_python = next((str(p) for p in choices if has(p, "numpy", "cv2")), None)
    if script_python is None:
        raise SystemExit("no Python with numpy and cv2 found (name one with --script-python); nothing was run")
    work = make_work(args.work)
    secret = work / "secret"      # the only places allowed to hold the fake keys: the stub op and its driver
    (secret / "bin").mkdir(parents=True)
    oplog, opfail, blocked = work / "op.log", work / "op.fail", work / "blocked.log"
    op = secret / "bin" / "op"
    op.write_text(OP_STUB % dict(KEYS, log=oplog, fail=opfail))
    op.chmod(0o755)
    up = Upstream()
    (secret / "guard.py").write_text(GUARD % {"op": str(op), "blocked": str(blocked)})
    log_dir = work / "log"
    helper_drv, script_drv = secret / "helper_driver.py", secret / "script_driver.py"
    helper_drv.write_text(HELPER_DRIVER % {"secret": str(secret), "here": str(HERE), "log": str(log_dir), "port": int(up.base.rsplit(":", 1)[1])})
    script_drv.write_text(SCRIPT_DRIVER % {"secret": str(secret)})

    results, outputs = [], []   # outputs: every byte any process printed and the helper answered

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + ("  [%s]" % detail if detail and not ok else ""), flush=True)

    env = dict(os.environ, **OP_NAMES, PATH=str(secret / "bin") + os.pathsep + os.environ.get("PATH", ""), PYTHONDONTWRITEBYTECODE="1")
    for variable in (client.ENV, *KEY_VARIABLES.values()):
        env.pop(variable, None)          # a real key given in a variable would be used in place of the made-up ones
    os.environ.pop(client.ENV, None)     # a real helper may be running: never talk to it

    mine = work / "mine"
    mine.mkdir()
    (mine / "keep.txt").write_text("keep")
    again = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--work", str(mine)], capture_output=True, text=True, env=env, timeout=60)
    check("--work: a folder that exists is refused and left as it was",
          again.returncode == 1 and "already exists" in again.stderr and [p.name for p in mine.iterdir()] == ["keep.txt"], again.stdout[-300:] + again.stderr[-300:])

    def op_calls():
        return oplog.read_text().splitlines() if oplog.exists() else []

    class Helper:
        def __init__(self, *extra, port=None, wait=True, fail=""):
            opfail.write_text(fail)
            self.port = port or free_port()
            self.url = "http://127.0.0.1:%d" % self.port
            self.out = work / ("helper-out-%d-%d.txt" % (self.port, len(outputs) + time.monotonic_ns() % 100000))
            with open(self.out, "wb") as f:
                self.proc = subprocess.Popen([args.helper_python, "-B", str(helper_drv), *extra, "--port", str(self.port)],
                                             stdout=f, stderr=subprocess.STDOUT, env=env)
            if wait:
                for _ in range(200):
                    if self.proc.poll() is not None or b"log: " in self.out.read_bytes() and b"export " in self.out.read_bytes():
                        break
                    time.sleep(0.05)

        def raw(self, method, path, headers=None, body=b"", host=None):
            """A request made by hand -> (status, headers, body). Without headers, the right ones."""
            h = {"X-Keyhelper": "1", "Content-Type": "application/json"} if headers is None else headers
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            c.putheader("Host", host or "127.0.0.1:%d" % self.port)
            for k, v in h.items():
                c.putheader(k, v)
            c.putheader("Content-Length", str(len(body)))
            c.endheaders()
            c.send(body)
            r = c.getresponse()
            data = r.read()
            c.close()
            outputs.append(data + str(r.getheaders()).encode())
            return r.status, {k.lower(): v for k, v in r.getheaders()}, data

        def forward(self, url, method="POST", headers=None, body=b"{}", **more):
            """-> (helper status, service status, service headers, service body)"""
            ask = dict({"method": method, "url": url, "headers": headers or {}, "body_b64": base64.b64encode(body).decode()}, **more)
            code, _, data = self.raw("POST", "/forward", body=json.dumps(ask).encode())
            d = json.loads(data)
            if code != 200:
                return code, None, {}, data
            inner = base64.b64decode(d["body_b64"])
            outputs.append(inner + json.dumps(d["headers"]).encode())
            return code, d["status"], d["headers"], inner

        def stop(self):
            if self.proc.poll() is None:
                self.raw("POST", "/stop")
                self.proc.wait(10)

        def text(self):
            return self.out.read_bytes().decode(errors="replace")

    chat_url = "https://openrouter.ai/api/v1/chat/completions"
    chat_body = json.dumps({"model": "m/x", "messages": [{"role": "user", "content": "hi"}]}).encode()
    watched = [ROOT / "experiments/body/baseline/sam3d", ROOT / "pipeline/ronaldo/auto"]
    before = {p: p.stat().st_mtime_ns for d in watched for p in d.rglob("*") if p.is_file()}
    helpers = []

    def start(*a, **k):
        h = Helper(*a, **k)
        helpers.append(h)
        return h

    try:
        # ------------------------------------------------------ start and keys
        h = start("--allow-test-upstream", up.base + "=roboflow")
        calls = op_calls()
        check("start: each key read exactly once, with the same op commands the scripts use",
              sorted(calls) == sorted([
                  "test-account|read op://test-vault/test-openrouter-item/credential",
                  "|item get test roboflow item --account test-account --format json",
                  "|item get test fal item --account test-account --fields credential --reveal"]), str(calls) + h.text())
        check("start: prints the port, the ready services and the stop time",
              all(x in h.text() for x in (str(h.port), "ready: openrouter", "stops at ")), h.text())
        code, _, data = h.raw("GET", "/status")
        st = json.loads(data)
        check("/status: three services available, counts, limits, seconds left",
              code == 200 and all(st["services"][s]["available"] and st["services"][s]["calls"] == 0 for s in KEYS)
              and [st["services"][s]["limit"] for s in ("openrouter", "roboflow", "fal")] == [300, 3000, 1500] and 28000 < st["seconds_left"] <= 28800, str(st))

        # ------------------------------------------------------ injection and stripping
        code, s, _, _ = h.forward(chat_url + "?api_key=caller&API%5FKEY=caller&keep=1", body=chat_body,
                                  headers={"Authorization": "Bearer caller", "authorization": "x", "X-Api-Key": "caller", "Cookie": "c",
                                           "Host": "evil.example", "Content-Type": "application/json"})
        got = up.seen[-1]
        check("caller's Authorization, key-like headers and api_key parameters are dropped; the helper's header is used",
              s == 200 and got["auth"] == "Bearer " + KEYS["openrouter"] and got["target"] == "/api/v1/chat/completions?keep=1"
              and got["host"] == "openrouter.ai" and not any(k in got["headers"] for k in ("x-api-key", "cookie")), str(got["target"]))
        ok = []
        for url, want, method in (("https://serverless.roboflow.com/sam3/concept_segment", "Bearer " + KEYS["roboflow"], "POST"),
                                  ("https://queue.fal.run/fal-ai/sam-3/3d-body", "Key " + KEYS["fal"], "POST"),
                                  ("https://rest.alpha.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3", "Key " + KEYS["fal"], "POST")):
            code, s, _, _ = h.forward(url, method)
            ok.append(s == 200 and up.seen[-1]["auth"] == want and up.seen[-1]["host"] == urllib.parse.urlsplit(url).netloc)
        check("each host gets its own service's key in the right form (Bearer or Key)", all(ok), str(ok))

        # ------------------------------------------------------ refusals
        n = len(up.seen)

        def refused(urls):
            got = [h.forward(u)[0] for u in urls]
            return all(c == 403 for c in got) and len(up.seen) == n, str(got)

        check("a host not in the allowlist gets 403, look-alikes too",
              *refused(["https://example.com/api/v1/models", "https://openrouter.ai.evil.com/api/v1/models", "https://evil.com@openrouter.ai/api/v1/models",
                        "https://openrouter.ai@evil.com/api/v1/models", "https://openrouter.ai:8443/api/v1/models", "https://api.openrouter.ai/api/v1/models"]))
        check("an http (not https) url that is not the test upstream gets 403",
              *refused(["http://openrouter.ai/api/v1/models", "http://127.0.0.1:%d/status" % h.port, up.elsewhere + "/sam3/x", "file:///etc/passwd"]))
        check("paths outside the project's calls get 403 (account and token endpoints, traversal)",
              *refused(["https://openrouter.ai/api/v1/keys", "https://openrouter.ai/api/v1/auth/keys", "https://rest.alpha.fal.ai/tokens/",
                        "https://queue.fal.run/fal-ai/../keys", "https://queue.fal.run/fal-ai/%2e%2e/keys", "https://openrouter.ai/api/v1/modelsx"]))
        good = {"X-Keyhelper": "1", "Content-Type": "application/json"}
        payload = json.dumps({"method": "POST", "url": chat_url}).encode()
        cases = {
            "no X-Keyhelper header": dict(headers={"Content-Type": "application/json"}),
            "Origin present": dict(headers=dict(good, Origin="http://127.0.0.1:%d" % h.port)),
            "Origin null": dict(headers=dict(good, Origin="null")),
            "Referer present": dict(headers=dict(good, Referer="https://example.com/")),
            "wrong Host (DNS rebinding)": dict(host="evil.example:%d" % h.port),
            "wrong Host port": dict(host="127.0.0.1:1"),
            "a form's Content-Type": dict(headers=dict(good, **{"Content-Type": "text/plain"}))}
        for name, how in cases.items():
            got = [h.raw("POST", "/forward", body=payload, **how), h.raw("GET", "/status", **how)]
            check("refused: " + name, all(c == 403 for c, _, _ in got) and len(up.seen) == n, str([c for c, _, _ in got]))
        c1, hd1, _ = h.raw("OPTIONS", "/forward", headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"})
        c2, hd2, _ = h.raw("OPTIONS", "/forward")
        c3, hd3, _ = h.raw("GET", "/status")
        check("OPTIONS refused and no CORS header is ever sent", c1 >= 400 and c2 >= 400 and len(up.seen) == n
              and not any(k.startswith("access-control") for d in (hd1, hd2, hd3) for k in d), "%s %s" % (c1, c2))
        check("Host localhost:<port> is accepted", h.raw("GET", "/status", host="localhost:%d" % h.port)[0] == 200)

        # ------------------------------------------------------ redirect, echo, timeout
        code, s, hd, _ = h.forward(chat_url, body=json.dumps({"model": "echo/redirect", "messages": [{"role": "user", "content": "x"}]}).encode())
        check("a redirect to another host is returned, not followed", s == 302 and up.elsewhere in hd.get("location", "") and up.stolen == [], str((s, up.stolen)))
        code, s, hd, body = h.forward(chat_url, body=json.dumps({"model": "echo/error", "messages": [{"role": "user", "content": "x"}]}).encode())
        check("an upstream error that echoes the keys (raw, url-encoded, base64, in headers) comes back scrubbed",
              s == 401 and b"***" in body and not leaked(body) and not leaked(json.dumps(hd).encode()) and hd.get("x-request-id") == "***"
              and "x-secret" not in hd, str((s, hd, body[:200])))
        code, _, _, body = h.forward("https://openrouter.ai/api/v1/generation", "GET", timeout=1)
        check("the per-request timeout applies (1 s against a 3 s upstream: 504)", code == 504, str((code, body)))

        slow_url = "https://openrouter.ai/api/v1/generation?how="
        got = [h.forward(slow_url + how, "GET") for how in ("cut", "cut-chunked")]
        check("an upstream answer that stops early is a 502, not a success", [g[0] for g in got] == [502, 502] and b"11 bytes" not in got[0][3]
              and b"cut off, 989 bytes missing" in got[0][3], str(got))
        for how in ("drip-body", "drip-head"):
            hung, t0 = up.hung_up, time.monotonic()
            code, _, _, body = h.forward(slow_url + how, "GET", timeout=1)
            took = time.monotonic() - t0
            for _ in range(40):
                if up.hung_up > hung:
                    break
                time.sleep(0.05)
            check("the timeout bounds the whole call (%s: a byte every 0.2 s for 8 s, timeout 1 s): 504, and the helper hangs up" % how,
                  code == 504 and 0.9 < took < 2 and up.hung_up == hung + 1, str((code, took, up.hung_up - hung, body)))

        # ------------------------------------------------------ the client and the wired scripts
        senv = dict(env, KICK3D_KEYHELPER=h.url)

        def script(path, *a, environment=None, home=None):
            e = dict(environment or senv)
            if home:
                e["HOME"] = str(home)
            p = subprocess.run([script_python, "-B", str(script_drv), str(path), *map(str, a)], capture_output=True, env=e, cwd=str(work), timeout=300)
            outputs.append(p.stdout + p.stderr)
            return p.returncode, (p.stdout + p.stderr).decode(errors="replace")

        os.environ[client.ENV] = h.url
        try:
            client.request("GET", slow_url + "cut")
            error = None
        except client.KeyHelperError as ex:
            error = ex
        check("client.py: a cut-off answer raises KeyHelperError, not marked as unsent", error is not None and not error.refused, str(error))
        s, hd, body = client.request("GET", "https://openrouter.ai/api/v1/models")
        check("client.py: available() and request() -> (status, headers, body)", client.available() and s == 200 and json.loads(body) == {"data": []})
        outputs.append(body + json.dumps(hd).encode())
        del os.environ[client.ENV]
        check("client.py: not available when unset, or pointing anywhere but this machine",
              not client.available() and subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, %r); import client; "
                                                        "sys.exit(client.available())" % str(HERE)], capture_output=True,
                                                        env=dict(env, KICK3D_KEYHELPER="http://example.com:8799")).returncode == 0)
        run_sam, seg_mask = ROOT / "experiments/body/baseline/sam3d/run_sam3d.py", ROOT / "experiments/body/baseline/sam3d/seg_mask.py"
        sam_out = work / "sam"
        pick = ["--view", "live", "--offsets=-5,0", "--out", str(sam_out)]
        rc, t = script(run_sam, *pick, "--dry-run", environment=env)
        check("run_sam3d dry run (to make two crops)", rc == 0 and len(list((sam_out / "crops").glob("*.jpg"))) == 2, t[-600:])
        if (sam_out / "crops").exists():
            shutil.copytree(sam_out, work / "sam_storage")

        def wired(name, run, service, good_result):
            start_ops, start_seen = len(op_calls()), len(up.seen)
            rc, t = run()
            mine = [x for x in up.seen[start_seen:] if not x["path"].startswith("/cdn/")]
            want = "%s %s" % ("Key" if service == "fal" else "Bearer", KEYS[service])
            check("%s through the helper: works, and never runs op" % name,
                  good_result(rc) and len(op_calls()) == start_ops and mine and all(x["auth"] == want for x in mine) and not blocked.exists(),
                  "rc %s, op +%d, requests %d: %s" % (rc, len(op_calls()) - start_ops, len(mine), t[-700:]))

        wired("seg_mask.py", lambda: script(seg_mask, sam_out), "roboflow", lambda rc: rc == 0 and len(list((sam_out / "crops").glob("*_mask.png"))) == 2)
        wired("run_sam3d.py (submit, poll the returned urls, result, mesh)", lambda: script(run_sam, *pick, "--poll", "0.01"), "fal",
              lambda rc: rc == 0 and len(list((sam_out / "raw").glob("*.json"))) == 2 and len(list((sam_out / "mesh").glob("*.ply"))) == 2)
        wired("run_sam3d.py --send storage (upload through rest.alpha.fal.ai)",
              lambda: script(run_sam, "--view", "live", "--offsets=-5,0", "--out", work / "sam_storage", "--poll", "0.01", "--send", "storage"), "fal",
              lambda rc: rc == 0)
        # a helper error must come back from Fal._req as a status, or an accepted (billed) job never reaches cost.log
        probe = work / "probe.py"
        probe.write_text("import sys\nsys.path.insert(0, %r)\nimport run_sam3d as R\n"
                         "print(R.Fal(R.BASE, 'data-uri', 0)._req('GET', 'https://queue.fal.run/not-allowed'))\ndef main(argv): return 0\n" % str(run_sam.parent))
        rc, t = script(probe)
        check("Fal._req: a KeyHelperError becomes (599, {...})", rc == 0 and "(599, {'error_text': 'key helper: path not in the allowlist" in t, t[-500:])
        if (sam_out / "crops").exists():
            shutil.copytree(work / "sam_storage" / "crops", work / "sam_cut" / "crops")
        up.cut_status = True
        rc, t = script(run_sam, "--view", "live", "--offsets=-5", "--out", work / "sam_cut", "--poll", "0.01")
        up.cut_status = False
        costs, raws = work / "sam_cut/cost.log", list((work / "sam_cut/raw").glob("*.json"))
        check("run_sam3d.py: a job accepted and then lost to a helper error is still in cost.log, and the run ends cleanly",
              rc == 1 and "Traceback" not in t and "FAILED http 599" in t and costs.exists() and len(costs.read_text().splitlines()) == 2
              and len(raws) == 1 and json.loads(raws[0].read_text())["ok"] is False, "rc %s: %s" % (rc, t[-600:]))
        check("public file downloads and uploads stay direct and carry no key",
              [x for x in up.seen if x["path"].startswith("/cdn/")] != [] and all(x["auth"] is None for x in up.seen if x["path"].startswith("/cdn/")))

        body_root = work / "body"
        (body_root / "crops").mkdir(parents=True)
        (body_root / "crops" / "live_0001.jpg").write_bytes(b"jpg")
        (body_root / "crops" / "live_0001_mask.png").write_bytes(b"png")
        (body_root / "index.json").write_text(json.dumps({"entries": [{"id": "live_0001", "shot": "live", "uncertain": False, "full": False, "view": "live"}]}))
        wired("pipeline/ronaldo/auto/run_body.py", lambda: script(ROOT / "pipeline/ronaldo/auto/run_body.py", "--root", body_root, "--poll", "0.01"), "fal",
              lambda rc: rc == 0 and (body_root / "raw" / "live_0001.json").exists())

        seg_root = work / "seg_all"
        seg_root.mkdir()
        shutil.copy(ROOT / "pipeline/ronaldo/auto/plan.json", seg_root)
        seg_all = ROOT / "pipeline/ronaldo/auto/seg_all.py"
        wired("pipeline/ronaldo/auto/seg_all.py (against the --allow-test-upstream address)",
              lambda: script(seg_all, "--root", seg_root, "--limit", "2", "--host", up.base), "roboflow",
              lambda rc: rc == 2 and len(list((seg_root / "seg").glob("*_*.json"))) == 2)

        # ------------------------------------------------------ the Roboflow SDK, pointed at the helper
        n = len(up.seen)

        def sdk_status(method, path, headers=None, body=b""):
            return h.raw(method, "/sdk/" + path, headers={"X-Keyhelper": "1"} if headers is None else headers, body=body)

        code, hd, body = sdk_status("GET", "api.roboflow.com/fake-ws?api_key=placeholder&keep=1")
        got = up.seen[-1]
        check("/sdk/: the placeholder key is dropped, the real one goes in the header, and the answer is scrubbed and has no Location",
              code == 200 and got["target"] == "/fake-ws?keep=1" and got["auth"] == "Bearer " + KEYS["roboflow"] and got["host"] == "api.roboflow.com"
              and b"***" in body and not leaked(body) and "location" not in hd and "x-secret" not in hd, str((code, got["target"], hd)))
        n = len(up.seen)
        project = "api.roboflow.com/fake-ws/unlabelled-exp-a"
        bad = [("DELETE", project), ("DELETE", project + "/1"), ("PUT", project), ("PATCH", project), ("POST", project), ("GET", "api.roboflow.com/fake-ws/other-project"),
               ("POST", "api.roboflow.com/fake-ws/other-project/generate"), ("POST", "api.roboflow.com/dataset/other-project/upload"),
               ("POST", "api.roboflow.com/fake-ws/unlabelled-expert/1/v2/trainings"), ("POST", project + "/1/v2/trainings/cancel"), ("POST", project + "/1/v2/trainings/stop"),
               ("POST", project + "/1/v2/trainings/delete"), ("GET", project + "/1/yolov8"), ("GET", "api.roboflow.com/fake-ws/billing"), ("GET", "api.roboflow.com/fake-ws/api-keys"),
               ("GET", "api.roboflow.com/fake-ws/members"), ("GET", "api.roboflow.com/organizations"), ("GET", "api.roboflow.com/"), ("GET", project + "/../other-project"),
               ("GET", project + "%2F..%2Fother-project"), ("GET", "api.roboflow.com//fake-ws"), ("GET", "example.com/fake-ws"), ("GET", "app.roboflow.com/fake-ws"),
               ("POST", "serverless.roboflow.com/other-project/1"), ("POST", "serverless.roboflow.com/sam3/concept_segment"), ("GET", "openrouter.ai/api/v1/models")]
        got = [sdk_status(m, p)[0] for m, p in bad]
        got += [sdk_status("GET", "api.roboflow.com/fake-ws", headers=x)[0] for x in ({}, {"X-Keyhelper": "1", "Origin": "null"}, {"X-Keyhelper": "1", "Referer": "https://example.com/"})]
        check("/sdk/: deleting, cancelling, keys, members, billing, other projects, other hosts and web pages are all refused (403), nothing is sent",
              set(got) == {403} and len(up.seen) == n, str(got))
        new = {"name": "unlabelled-exp-a", "type": "keypoint-detection", "license": "Private", "annotation": "player"}
        bodies = [dict(new, name="other-project"), dict(new, name="unlabelled-expert"), dict(new, license="Public"), dict(new, extra=1),
                  {k: v for k, v in new.items() if k != "license"}, [new], None]
        got = [sdk_status("POST", "api.roboflow.com/fake-ws/projects", body=b"name=x" if b is None else json.dumps(b).encode())[0] for b in bodies]
        got.append(sdk_status("POST", "api.roboflow.com/fake-ws/projects?name=other-project", body=json.dumps(new).encode())[0])
        check("/sdk/: a project can be created only private and with the experiment's names (403 otherwise, nothing sent)",
              set(got) == {403} and len(up.seen) == n, str(got))
        code, hd, body = sdk_status("GET", "api.roboflow.com/webrtc_turn_config?api_key=placeholder")
        got = up.seen[-1]
        check("/sdk/: video session: the relay addresses are asked for with the key in the header only, and the answer is scrubbed",
              code == 200 and got["target"] == "/webrtc_turn_config" and got["auth"] == "Bearer " + KEYS["roboflow"] and b"iceServers" in body and not leaked(body), str((code, got["target"])))
        flow = {"type": "WorkflowConfiguration", "image_input_name": "image", "workflows_parameters": {}, "workflow_specification": {"version": "1.0"}}
        video = {"api_key": "placeholder", "workflow_configuration": flow, "webrtc_offer": {"type": "offer", "sdp": "v=0"}, "webrtc_realtime_processing": False,
                 "stream_output": [], "data_output": ["n"], "processing_timeout": 900, "video_file_upload": True}
        session = "serverless.roboflow.com/initialise_webrtc_worker"
        counted = lambda: json.loads(h.raw("GET", "/status")[2])["services"]["roboflow"]["calls"]      # noqa: E731
        calls = counted()
        code, hd, body = sdk_status("POST", session, body=json.dumps(video).encode())
        got = up.seen[-1]
        check("/sdk/: video session: started with the key in the header only, the placeholder dropped, the rest as sent, the answer scrubbed, one call counted",
              code == 200 and got["host"] == "serverless.roboflow.com" and got["auth"] == "Bearer " + KEYS["roboflow"] and got["headers"]["content-type"] == "application/json"
              and json.loads(got["body"]) == {k: v for k, v in video.items() if k != "api_key"} and b"***" in body and not leaked(body) and counted() == calls + 1,
              str((code, got["target"], body[:200])))
        n = len(up.seen)
        bodies = [dict(video, **x) for x in ({"processing_timeout": 3601}, {"processing_timeout": 0}, {"processing_timeout": None}, {"processing_timeout": True}, {"processing_timeout": "900"},
                                             {"video_file_upload": False}, {"requested_plan": "webrtc-gpu-large"}, {"requested_gpu": "x"}, {"requested_region": "eu"}, {"rtsp_url": "rtsp://x.invalid/"},
                                             {"mjpeg_url": "http://x.invalid/"}, {"workflow_configuration": None}, {"workflow_configuration": dict(flow, workflow_id="saved")},
                                             {"workflow_configuration": {"workflow_id": "saved", "workspace_name": "fake-ws"}})]
        bodies += [{k: v for k, v in video.items() if k != "processing_timeout"}, [video], None]
        got = [sdk_status("POST", session, body=b"x" if b is None else json.dumps(b).encode())[0] for b in bodies]
        got += [sdk_status(m, p, body=json.dumps(video).encode())[0] for m, p in (("POST", session + "?requested_plan=x"), ("GET", session), ("PUT", session), ("POST", session + "/x"),
                ("POST", "api.roboflow.com/webrtc_turn_config"), ("GET", "serverless.roboflow.com/webrtc_turn_config"), ("POST", "serverless.roboflow.com/webrtc/session/heartbeat"),
                ("POST", "api.roboflow.com/initialise_webrtc_worker"))]
        got.append(h.forward("https://serverless.roboflow.com/initialise_webrtc_worker", body=json.dumps(video).encode())[0])
        check("/sdk/: video session: no or too long a time limit, another plan or region, a stream address, a saved Workflow, other methods and paths are refused (403), nothing is sent",
              set(got) == {403} and len(up.seen) == n, str(got))
        evals, uid = "api.roboflow.com/workspaces/3d-sports/workflow-evals", "0b8f7c1e-1111-4222-8333-444455556666"
        reads = ["", "/capabilities", "/openapi.json", "/evaluators", "/schemas/subject", "/specs", "/eval-datasets", "/eval-datasets/d1/cases?limit=50&cursor=c", "/e1/runs/r1", "/e1/runs/r1/executions",
                 "/e1/runs/r1/executions/x1/results/overview", "/e1/runs/r1/executions/x1/cases?limit=50", "/e1/runs/r1/executions/x1/cases/c1"]
        got = [(sdk_status("GET", evals + p + ("&" if "?" in p else "?") + "api_key=placeholder"), up.seen[-1]) for p in reads]
        check("/sdk/: evals: what there is, the cases, a run and its results can be read, with the key in the header only, and the answers are scrubbed",
              all(a[0] == 200 and not leaked(a[2]) and x["target"] == "/workspaces/3d-sports/workflow-evals" + p and x["auth"] == "Bearer " + KEYS["roboflow"] for (a, x), p in zip(got, reads)), str([a[0] for a, _ in got]))
        inline = {"kind": "inline", "subjectKey": "k", "manifest": {"version": "1.0", "steps": [{"type": "OurBlock", "name": "a"}, {"type": "roboflow_core/google_gemini@v8", "name": "b"}]}}
        run = {"executions": [{"subject": inline, "bindingSet": {"id": "b"}}], "caseSelection": {"kind": "explicit", "caseIds": ["c%d" % k for k in range(48)]}}
        jpeg = {"assetName": "a.jpg", "contentType": "image/jpeg", "expectedSize": 14000000}
        makes = [("", {"name": "kick3d x", "specId": "s", "evalDatasetId": "d", "subject": inline}), ("/specs", {"name": "kick3d x", "spec": {}}), ("/specs/validate", {"spec": {}}),
                 ("/eval-datasets", {"name": "kick3d x", "inputs": [], "groundTruthContract": []}), ("/eval-datasets/d1/case-assets/uploads", jpeg), ("/eval-datasets/d1/case-assets/uploads/u1/complete", {}),
                 ("/eval-datasets/d1/cases", {"name": "a", "inputs": {}, "groundTruth": {}, "slices": []}), ("/bindings/validate", {"specId": "s", "evalDatasetId": "d", "subject": inline, "bindingSet": {}}),
                 ("/e1/runs", run), ("/e1/runs", dict(run, executions=run["executions"] * 6, executionReuse="never"))]
        got = [(sdk_status("POST", evals + p, headers={"X-Keyhelper": "1", "Idempotency-Key": uid, "If-Match": "3"}, body=json.dumps(b).encode()), up.seen[-1]) for p, b in makes]
        check("/sdk/: evals: an eval, its checks, its dataset, cases with pictures and a run can be made; the body goes on as it was sent, with the Idempotency-Key and no other extra header",
              all(a[0] == 200 and x["path"].endswith("/workflow-evals" + p) and json.loads(x["body"]) == b and x["headers"].get("idempotency-key") == uid and "if-match" not in x["headers"] for (a, x), (p, b) in zip(got, makes)),
              str([a[0] for a, _ in got]))
        n = len(up.seen)
        writes = dict(inline, manifest={"steps": [{"type": "roboflow_core/roboflow_dataset_upload@v2", "name": "a"}]})
        bad = [(m, p, {}) for m, p in (("DELETE", "/e1"), ("DELETE", "/e1/runs/r1"), ("PATCH", "/e1"), ("PUT", "/eval-datasets/d1/cases/c1"), ("DELETE", "/eval-datasets/d1/cases/c1"), ("POST", "/eval-datasets/d1/cases/import"),
               ("POST", "/e1/model-comparisons"), ("POST", "/e1/case-preparations"), ("POST", "/specs/ai-draft"), ("POST", "/e1/runs/r1/replay"), ("POST", "/e1/runs/r1/rescore"), ("POST", "/e1/runs/r1/retry-failed"),
               ("POST", "/e1/runs/r1/exports"), ("POST", "/e1/runs/r1/executions/x1/analyses/embeddings"), ("GET", "/e1/../../../3d-sports"), ("GET", "/e1/runs/r1/configuration"))]
        bad += [("POST", "/e1/runs", x) for x in (dict(run, executions=run["executions"] * 7), dict(run, executions=[]), dict(run, caseSelection={"kind": "all"}), dict(run, inferenceServer={"kind": "dedicated"}),
                {k: v for k, v in run.items() if k != "caseSelection"}, dict(run, caseSelection={"kind": "explicit", "caseIds": ["c"] * 49}), dict(run, executions=[{"subject": writes, "bindingSet": {}}]),
                dict(run, executions=[{"subject": {"kind": "savedWorkflow", "workflowId": "w"}, "bindingSet": {}}]), [run])]
        bad += [("POST", "/eval-datasets/d1/case-assets/uploads", dict(jpeg, **x)) for x in ({"expectedSize": 20000001}, {"expectedSize": True}, {"contentType": "image/png"}, {"role": "x"})]
        bad += [("POST", "", {"name": "other"}), ("POST", "", {}), ("POST", "", {"name": "kick3d x", "subject": writes}), ("POST", "/specs", {"name": "other", "spec": {}}), ("POST", "/eval-datasets", {"name": "other"}),
                ("POST", "/eval-datasets", {"name": "kick3d x", "project": "p"}), ("POST", "/specs?x=1", {"name": "kick3d x", "spec": {}})]
        got = [sdk_status(m, evals + p, body=json.dumps(b).encode())[0] for m, p, b in bad]
        got += [sdk_status(m, p, body=b"{}")[0] for m, p in (("GET", "api.roboflow.com/workspaces/other-ws/workflow-evals"), ("POST", "api.roboflow.com/workspaces/other-ws/workflow-evals"), ("GET", "api.roboflow.com/workspaces/3d-sports"),
                ("GET", "api.roboflow.com/workspaces/3d-sports/workflow-evalsx"), ("GET", "serverless.roboflow.com/workspaces/3d-sports/workflow-evals"))]
        got.append(h.forward("https://api.roboflow.com/workspaces/3d-sports/workflow-evals", body=b"{}")[0])
        check("/sdk/: evals: deleting, changing, importing from projects, comparisons, exports, other workspaces, saved Workflows, blocks that write to a project, more than 6 Workflows or 48 cases, "
              "and names that do not start with kick3d are refused (403), nothing is sent", set(got) == {403} and len(up.seen) == n, str(got))
        rehearse_cloud_jobs(check, sdk_status, h, up)
        got = sdk_status("GET", "serverless.roboflow.com/workflows/blocks/describe?api_key=placeholder")
        seen, n = up.seen[-1], len(up.seen)
        bad = [sdk_status(m, "serverless.roboflow.com" + p, body=b"{}")[0] for m, p in (("POST", "/workflows/blocks/describe"), ("GET", "/workflows/blocks/describe/x"), ("GET", "/workflows/blocks"), ("POST", "/workflows/blocks/dynamic_outputs"))]
        check("/sdk/: the list of Workflow blocks can be read (GET, scrubbed, key in the header only); POST and its neighbours are refused, nothing is sent",
              got[0] == 200 and not leaked(got[2]) and seen["target"] == "/workflows/blocks/describe" and seen["auth"] == "Bearer " + KEYS["roboflow"] and set(bad) == {403} and len(up.seen) == n, str((got[0], bad)))
        if has(sdk_python, "roboflow"):
            pics = work / "sdk_pics"
            pics.mkdir()
            shutil.copy(next((sam_out / "crops").glob("*.jpg")), pics / "x.jpg")
            (pics / "_annotations.coco.json").write_text("{}")
            sdk_drv = secret / "sdk_driver.py"
            sdk_drv.write_text(SDK_SCRIPT % {"secret": str(secret), "here": str(HERE)})
            start_ops = len(op_calls())
            p = subprocess.run([str(sdk_python), "-B", str(sdk_drv), str(pics)], capture_output=True, env=senv, cwd=str(work), timeout=120)
            outputs.append(p.stdout + p.stderr)
            t = p.stdout.decode(errors="replace")
            got = json.loads(t.rpartition("OUT")[2]) if "OUT" in t else {}
            mine = [x for x in up.seen[n:] if not x["path"].startswith("/cdn/")]
            check("the real Roboflow SDK works through the helper: create, zip and single upload, generate, export, recipe, train, predict; deletes and billing are refused",
                  got == {"workspace": "fake-ws", "project": "fake-ws/unlabelled-exp-a", "zip": "completed", "single": "i1", "version": 1, "export": True, "recipe": {"n": 1},
                          "training": "r1", "predict": [200, "fake-ws/unlabelled-exp-a-1"], "refused": [True] * 5} and len(op_calls()) == start_ops and not blocked.exists()
                  and len(mine) > 12 and all(x["auth"] == "Bearer " + KEYS["roboflow"] and "held-by" not in x["target"] and "api_key" not in x["target"] for x in mine),
                  str(got) + p.stderr.decode(errors="replace")[-900:])
        else:
            print("SKIP the Roboflow SDK through the helper: run `uv sync` in training/exp_unlabelled first", flush=True)

        # label_shots.py as it is, run from a copy so that nothing in pipeline/step1/pick can be written
        real_ask = Path.home() / ".claude/skills/openrouter/scripts/ask.py"     # it takes the address and its key reader from here
        if real_ask.exists():
            proj, home = work / "proj", work / "home"
            for f in ("pipeline/step1/pick/label_shots.py", "pipeline/step1/pick/common.py", "tools/keyhelper/client.py"):
                (proj / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / f, proj / f)
            ask_dir = home / ".claude/skills/openrouter/scripts"
            ask_dir.mkdir(parents=True)
            shutil.copy(real_ask, ask_dir / "ask.py")
            (work / "pick_sheets/vid1").mkdir(parents=True)
            (work / "pick_out/vid1").mkdir(parents=True)
            for name in ("video.jpg", "shot_1.jpg", "shot_2.jpg"):
                (work / "pick_sheets/vid1" / name).write_bytes(name.encode())
            (work / "pick_out/vid1/shots.json").write_text(json.dumps({"fps": 25, "shots": [
                {"n": 1, "start": 0, "end": 24, "seconds": 1.0}, {"n": 2, "start": 25, "end": 49, "seconds": 1.0}]}))
            lab = [proj / "pipeline/step1/pick/label_shots.py", "vid1", "--out-dir", work / "pick_out", "--sheets-dir", work / "pick_sheets"]
            wired("label_shots.py", lambda: script(*lab, home=home), "openrouter",
                  lambda rc: rc == 0 and len(list((work / "pick_out/vid1/consolidation").glob("*.json"))) == 1)
        else:
            print("SKIP label_shots.py through the helper: it needs %s, which is not on this machine" % real_ask, flush=True)

        prompt = work / "brief.md"
        prompt.write_text("CONCURRENT review this")
        image = work / "a.png"
        image.write_bytes(b"png")
        wired("ask_openrouter.py (two models)", lambda: script(HERE / "ask_openrouter.py", "--model", "m/one", "--model", "m/two", "--prompt", prompt,
                                                               "--image", image, "--out", work / "answers", "--max-tokens", "100"), "openrouter",
              lambda rc: rc == 0 and "cost: $0.0010" in (work / "answers/m-one.md").read_text() and "m/two" in (work / "answers/m-two.md").read_text())
        check("ask_openrouter.py asked both models at the same time", up.met == 2, str(up.met))

        n = len(up.seen)
        rc, t = script(HERE / "ask_openrouter.py", "--model", "a/b-c", "--model", "A-b/c", "--prompt", prompt, "--out", work / "clash")
        check("ask_openrouter.py: two models that would write the same file are refused before anything is sent",
              rc == 2 and "same answer file" in t and len(up.seen) == n and not (work / "clash").exists(), t[-400:])

        def wanted_calls():     # (method, host and path) of every request that reached the upstream through the helper
            return collections.Counter((x["method"], x["host"] + x["path"]) for x in up.seen if not x["path"].startswith("/cdn/"))

        forwarded = wanted_calls()      # before the next script, which goes direct
        start_ops = len(op_calls())
        shutil.rmtree(seg_root / "seg", ignore_errors=True)
        rc, t = script(seg_all, "--root", seg_root, "--limit", "1", "--host", up.base, environment=env)
        check("without KICK3D_KEYHELPER a script reads its key with op as before (the fake one here)", rc == 2 and len(op_calls()) == start_ops + 1, t[-500:])

        # ------------------------------------------------------ log and stop
        h.stop()
        check("/stop: the helper exits", h.proc.poll() == 0, h.text())
        logs = sorted(log_dir.glob("helper-*.log"))
        lines = logs[0].read_text().splitlines() if logs else []
        check("log: one line per forwarded call, with no query string, private file mode",
              len(lines) > 15 and collections.Counter((x.split()[2], x.split()[3]) for x in lines) == forwarded and all(" sent=" in x and " received=" in x and "?" not in x for x in lines)
              and any("openrouter POST openrouter.ai/api/v1/chat/completions 200" in x for x in lines) and logs[0].stat().st_mode & 0o077 == 0,
              "%d lines, %d requests: %s" % (len(lines), sum(forwarded.values()), lines[:3]))

        # ------------------------------------------------------ limits
        start_ops = len(op_calls())
        h = start("--only", "fal", "--cap-fal", "2")
        n = len(up.seen)
        got = [h.forward("https://queue.fal.run/fal-ai/sam-3/3d-body") for _ in range(3)]
        check("--only: only that key is read, and the others are unavailable (503)",
              len(op_calls()) == start_ops + 1 and h.forward(chat_url, body=chat_body)[0] == 503)
        os.environ[client.ENV] = h.url
        s, hd, _ = client.request("GET", "https://queue.fal.run/fal-ai/sam-3/requests/1")
        del os.environ[client.ENV]
        check("per-service cap: the call over it gets 429 from the helper and is not sent",
              [g[0] for g in got] == [200, 200, 429] and s == 429 and hd.get("x-keyhelper-error") == "1" and len(up.seen) == n + 2, str([g[0] for g in got]))
        h.stop()

        h = start("--only", "roboflow", "--cap-cloud-job-starts", "1")
        start_body = json.dumps(CLOUD_JOB_ASK).encode()
        codes = [sdk_status("POST", "api.roboflow.com" + CLOUD_JOB, body=start_body)[0]
                 for _ in range(2)]
        check("--cap-cloud-job-starts: sets the cap on starting Cloud Jobs", codes == [200, 429],
              str(codes))
        h.stop()

        h = start(fail="roboflow")
        code, _, data = h.raw("GET", "/status")
        services = json.loads(data)["services"]
        check("a key that cannot be read is named; the other services still work",
              "roboflow: could NOT read the key" in h.text() and "UNAVAILABLE: roboflow" in h.text() and not services["roboflow"]["available"]
              and h.forward(chat_url, body=chat_body)[1] == 200, h.text())
        os.environ[client.ENV] = h.url
        check("client.py: available(service) is per service", client.available() and client.available("fal") and client.available("openrouter")
              and not client.available("roboflow"))
        del os.environ[client.ENV]
        opfail.write_text("")
        (sam_out / "segmask_report.json").unlink(missing_ok=True)
        start_ops = len(op_calls())
        rc, t = script(seg_mask, sam_out, "--force", "--host", up.base, environment=dict(env, KICK3D_KEYHELPER=h.url))
        check("seg_mask.py with a helper that lacks the Roboflow key: reads it with op (the fake one here) and works",
              rc == 0 and len(op_calls()) == start_ops + 1 and "does not hold the roboflow key" in t, t[-600:])
        ops = len(op_calls())
        second = start(port=h.port, wait=False)
        second.proc.wait(15)
        check("a taken port stops the start before any 1Password prompt", second.proc.returncode == 1 and len(op_calls()) == ops, second.text())
        h.stop()

        h = start("--ttl-hours", "0.0007")     # 2.5 seconds
        alive = h.proc.poll() is None
        try:
            h.proc.wait(10)
        except subprocess.TimeoutExpired:
            pass
        check("the time limit ends the process", alive and h.proc.poll() == 0 and "time limit reached" in h.text(), h.text())

        ops = len(op_calls())
        bad = start("--as-real", "--allow-test-upstream", up.base + "=fal", wait=False)
        bad.proc.wait(15)
        away = start("--allow-test-upstream", "http://example.com:80=fal", wait=False)
        away.proc.wait(15)
        check("--allow-test-upstream is refused with the real op, and for any address but 127.0.0.1",
              bad.proc.returncode == 2 and away.proc.returncode == 2 and len(op_calls()) == ops, bad.text() + away.text())
        tls = subprocess.run([args.helper_python, "-I", "-B", "-c", "import sys; sys.path.insert(0, %r); import keyhelper as k; c = k.tls_context(); "
                              "print(len(c.get_ca_certs()), c.check_hostname, int(c.verify_mode))" % str(HERE)], capture_output=True, text=True)
        check("the real TLS context has certificates and checks the host name", tls.stdout.split()[1:] == ["True", "2"] and int(tls.stdout.split()[0]) > 0,
              tls.stdout + tls.stderr)
    finally:
        for x in helpers:
            if x.proc.poll() is None:
                x.proc.kill()

    # ---------------------------------------------------------- nothing leaked, nothing touched
    files = [p for p in work.rglob("*") if p.is_file() and secret not in p.parents]
    hits = [str(p.relative_to(work)) for p in files if leaked(p.read_bytes())]
    hits += [str(p) for p in HERE.rglob("*") if p.is_file() and leaked(p.read_bytes()) and p.name != "rehearse.py"]
    check("no key in any file written (logs, answers, helper output), raw, url-encoded or base64", not hits, ", ".join(hits))
    check("no key in any stdout/stderr or helper answer (%d captured)" % len(outputs), len(outputs) > 40 and not any(leaked(o) for o in outputs))
    check("no real op was run and nothing but 127.0.0.1 was contacted", not blocked.exists(), blocked.read_text() if blocked.exists() else "")
    after = {p: p.stat().st_mtime_ns for d in watched for p in d.rglob("*") if p.is_file()}
    changed = [str(p.relative_to(ROOT)) for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)]
    check("nothing under experiments/body/baseline/sam3d or pipeline/ronaldo/auto was written (another program working there also trips this)", not changed, ", ".join(changed[:8]))
    print("\n%d/%d checks passed; everything it made is in %s" % (sum(results), len(results), work))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
