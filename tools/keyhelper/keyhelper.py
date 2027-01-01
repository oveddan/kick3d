#!/usr/bin/env python3
"""Session key helper: read the keys once, from 1Password or from environment variables, then forward calls to three services and add the keys itself.

    python3 -I -B tools/keyhelper/keyhelper.py                     # all three services, port 8799, stops after 8 hours
    python3 -I -B tools/keyhelper/keyhelper.py --only fal,roboflow --ttl-hours 3

Keys are held in this process's memory only: never written, logged, or put in the environment or a command line. They are removed from
answers in their raw, URL-encoded and base64 forms.
Standard library only. See README.md.
"""
import argparse
import base64
import http.client
import http.server
import json
import math
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

# Fixed places, never a search of PATH: a program of the same name elsewhere must not be asked for keys
OP_PLACES = ("/opt/homebrew/bin/op", "/usr/local/bin/op", "/usr/bin/op")
REAL_OP = next((place for place in OP_PLACES if os.path.exists(place)), OP_PLACES[0])
OP = REAL_OP                       # rehearse.py replaces this with a fake
LOG_DIR = Path(__file__).resolve().parent / "log"
OP_WAIT = 300                      # seconds to wait for a 1Password prompt to be answered

# Where each key is kept in 1Password: read from the environment, never written here. See README.md.
OPENROUTER_REFERENCE, OPENROUTER_ACCOUNT = "KICK3D_OP_OPENROUTER_REFERENCE", "KICK3D_OP_OPENROUTER_ACCOUNT"
ROBOFLOW_ITEM, ROBOFLOW_ACCOUNT = "KICK3D_OP_ROBOFLOW_ITEM", "KICK3D_OP_ROBOFLOW_ACCOUNT"
FAL_ITEM, FAL_ACCOUNT = "KICK3D_OP_FAL_ITEM", "KICK3D_OP_FAL_ACCOUNT"
# Without 1Password: a variable with the key itself. If it is set, 1Password is not asked for that key.
KEY_VARIABLES = {"openrouter": "KICK3D_OPENROUTER_KEY", "roboflow": "KICK3D_ROBOFLOW_KEY", "fal": "KICK3D_FAL_KEY"}

SERVICES = ("openrouter", "roboflow", "fal")
AUTH = {"openrouter": "Bearer", "roboflow": "Bearer", "fal": "Key"}
HOSTS = {"openrouter.ai": "openrouter", "serverless.roboflow.com": "roboflow", "queue.fal.run": "fal", "rest.alpha.fal.ai": "fal"}
# Only the calls the project makes. A whole host would let a caller reach account endpoints (for example ones that mint new keys).
PATHS = {
    "openrouter.ai": ("/api/v1/chat/completions", "/api/v1/decisions", "/api/v1/models", "/api/v1/generation"),
    "serverless.roboflow.com": ("/sam3/", "/soccer-field-localization/", "/football-field-detection-f07vi/",   # two public pitch keypoint models
                                "/football-players-detection-3zvbc/",   # public player and ball detector, for the ball (2026-12-23)
                                "/workflows/run"),                      # run a Workflow sent inline: the cut detector (cuts_cloud); creates nothing in the workspace
    "queue.fal.run": ("/fal-ai/",),
    "rest.alpha.fal.ai": ("/storage/upload/initiate",),
}
# The `roboflow` Python SDK, pointed at http://127.0.0.1:PORT/sdk/<host> by roboflow_sdk.py. Whole paths, not prefixes, and every call that
# names a project works only on the unlabelled-joint experiment's own projects (training/exp_unlabelled) and the kick-pose fine-tune's (training/pose_finetunes/v1). Reading and adding only: nothing
# that deletes, moves, cancels, or reaches keys, members or billing.
_W, _P, _V, _ID = r"(?!(?:dataset|organizations|universe|vision-events|workspaces)(?:/|$))[a-z0-9][a-z0-9_-]*", r"(?:unlabelled-exp-[ab]|kick-pose-v[0-9]+[a-z]?)(?:-[a-z0-9]+)*", r"[0-9]+", r"[A-Za-z0-9_-]+"
_E = "/workspaces/3d-sports/workflow-evals"      # Workflow Evals of our own workspace, for experiments/contact/evals/contact/run_eval.py
SDK_CALLS = {
    "api.roboflow.com": tuple((method, re.compile(pattern)) for method, pattern in (
        ("POST", "/"),                                              # which workspace is this key for
        ("GET", "/" + _W),                                          # workspace and its project list
        ("POST", "/%s/projects" % _W),                              # create a project
        ("GET", "/%s/%s" % (_W, _P)),
        ("GET", "/%s/%s/images/%s" % (_W, _P, _ID)),
        ("POST", "/dataset/%s/upload" % _P),                        # one picture
        ("POST", "/dataset/%s/annotate/%s" % (_P, _ID)),            # its annotation
        ("POST", "/%s/%s/upload/zip" % (_W, _P)),                   # a whole folder: answers with a signed address that needs no key
        ("GET", "/%s/upload/zip/%s" % (_W, _ID)),
        ("POST", "/%s/%s/generate" % (_W, _P)),
        ("GET", "/%s/%s/%s" % (_W, _P, _V)),
        ("GET", "/%s/%s/%s/coco" % (_W, _P, _V)),                   # export
        ("POST", "/3d-sports/models/prepareUpload"),                # upload model weights into our own workspace: answers with a signed address that needs no key
        ("POST", "/3d-sports/createWorkflow"),                      # save a Workflow in our own private workspace so it opens in the app; creates only, cannot change or delete one
        ("GET", "/%s/%s/models" % (_W, _P)),                        # the project's models, to read an uploaded model's id
        ("GET", "/%s/%s/%s/uploadModel" % (_W, _P, _V)),            # upload model weights to one of our own dataset versions: answers with a signed address that needs no key
        ("GET", "/%s/%s/%s/v2/trainings(?:/get|/recipe)?" % (_W, _P, _V)),
        ("POST", "/%s/%s/%s/v2/trainings" % (_W, _P, _V)),          # start a training: this spends credits
        ("GET", _E + "(?:/capabilities|/openapi[.]json|/evaluators|/schemas/[a-z-]+|/specs|/eval-datasets)?"),      # evals: what there is
        ("GET", _E + "/eval-datasets/%s/cases" % _ID),
        ("GET", _E + "/%s/runs/%s(?:/executions(?:/%s/(?:results/overview|cases(?:/%s)?))?)?" % (_ID, _ID, _ID, _ID)),      # a run, and its results
        ("POST", _E + "(?:/specs(?:/validate)?|/eval-datasets|/bindings/validate)?"),      # create an eval, its checks, its dataset. The bodies of these and the next two are checked in check_eval
        ("POST", _E + "/eval-datasets/%s/(?:cases|case-assets/uploads|case-assets/uploads/%s/complete)" % (_ID, _ID)),      # a case and its pictures: answers with a signed address that needs no key
        ("POST", _E + "/%s/runs" % _ID),                            # start a run: this spends credits
        ("GET", "/webrtc_turn_config"))),                           # relay addresses, with their own short-lived login, for sending a video file (2026-12-28)
    "serverless.roboflow.com": tuple((method, re.compile(pattern)) for method, pattern in (
        ("GET", "/workflows/blocks/describe"),                      # the list of blocks and their settings; takes no body, says nothing about the workspace (2026-12-28)
        ("POST", "/initialise_webrtc_worker"),                      # a video file through an inline Workflow, one session; the body is checked in check_video_session
        ("POST", "/%s/%s" % (_P, _V)),                              # a trained model, by project and version
        ("POST", "/%s/%s" % (_W, _P)),                              # or by workspace and model name
        ("POST", "/microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t[0-9]+"))),   # the stock RF-DETR keypoint model, to compare against
}
# Cloud Jobs, for experiments/cloud_video (2026-12-28): one saved Workflow of our own workspace, on
# batches and jobs whose names we choose. Each call with the query names it may carry;
# check_cloud_job_call checks the queries and bodies, and starts have a cap of their own. Nothing
# here deletes anything or aborts a job. Cloud Streaming: Roboflow picks the ids of its jobs, so a
# caller could cancel, or read the results of, any job in the workspace; starting, cancelling and
# subscribing to results stay left out. Two calls that only read are allowed: the list of the workspace's video jobs, and one job's record.
_BATCHES = "/data-staging/v1/external/3d-sports/batches"
_JOBS = "/batch-processing/v1/external/3d-sports/jobs"
_OUR_ID = r"kick3d-[a-z0-9-]{1,50}"              # batches and Cloud Jobs: the caller picks the id, and a job's results are in the batch <job id>-export
_STAGE_ID = r"[a-z][a-z0-9_-]{0,31}"             # Roboflow picks it: "processing", "export"
_VIDEO_JOBS = "/3d-sports/video-jobs/v1"         # Cloud Streaming: reading only
_VIDEO_JOB_ID = r"[A-Za-z0-9_-]{1,64}"           # Roboflow picks it
CLOUD_JOB_CALLS = tuple((method, re.compile(path), set(names)) for method, path, names in (
    ("POST", _BATCHES + "/%s/upload/video" % _OUR_ID, ("fileName", "displayName")),      # answers with a signed address that needs no key
    ("GET", _BATCHES + "/%s/(?:count|parts)" % _OUR_ID, ()),
    ("GET", _BATCHES + "/%s/shards" % _OUR_ID, ("nextPageToken",)),
    ("GET", _BATCHES + "/%s/list" % _OUR_ID, ("partName", "nextPageToken")),             # answers with signed addresses that need no key
    ("POST", _JOBS + "/" + _OUR_ID, ()),                                                 # start a Cloud Job: this spends credits
    ("GET", _JOBS + "/%s(?:/stages)?" % _OUR_ID, ()),
    ("GET", _JOBS + "/%s/stages/%s/tasks" % (_OUR_ID, _STAGE_ID), ("nextPageToken",)),
    # read only: why one of our own jobs failed
    ("GET", _JOBS + "/%s/logs" % _OUR_ID, ("nextPageToken", "severity", "pageSize")),
    # read only: Cloud Streaming jobs of the workspace, the list and one record
    ("GET", _VIDEO_JOBS, ("activeOnly",)),
    ("GET", _VIDEO_JOBS + "/" + _VIDEO_JOB_ID, ())))
SDK_CALLS["api.roboflow.com"] += tuple((method, path) for method, path, _ in CLOUD_JOB_CALLS)
MOST_CLOUD_JOB_STARTS = 5                        # each one spends credits
CLOUD_JOB_STARTS = "cloud_job_starts"            # counted and capped beside the services
CAPS = {"openrouter": 300, "roboflow": 3000, "fal": 1500, CLOUD_JOB_STARTS: MOST_CLOUD_JOB_STARTS}

PASS_HEADERS = ("content-type", "accept", "user-agent", "x-title", "idempotency-key")          # everything else the caller sends is dropped
BACK_HEADERS = ("content-type", "location", "retry-after", "x-request-id", "x-fal-request-id")
SECRET_PARAMS = ("api_key", "apikey", "api-key", "key", "token", "access_token", "authorization", "auth")
MAX_REQUEST = 150 * 1024 * 1024
MAX_ANSWER = 200 * 1024 * 1024


class Refused(Exception):
    def __init__(self, status, message):
        Exception.__init__(self, message)
        self.status = status


# ---------------------------------------------------------------- scrubbing
_NEEDLES = []   # bytes forms of every key held, longest first


def remember(key):
    raw = key.encode()
    forms = {key, urllib.parse.quote(key), urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key), json.dumps(key)[1:-1],
             key.replace("/", "\\/")}
    forms |= {f.replace(e, e.lower()) for f in list(forms) for e in ("%2B", "%2F", "%3D", "%3A")}
    for encoded in (base64.b64encode(raw), base64.urlsafe_b64encode(raw)):
        forms |= {encoded.decode(), encoded.decode().rstrip("=")}
    _NEEDLES.extend(f.encode() for f in forms)
    _NEEDLES.sort(key=len, reverse=True)


def scrub_bytes(data):
    for needle in _NEEDLES:
        data = data.replace(needle, b"***")
    return data


def scrub(text):
    return scrub_bytes(str(text).encode("utf-8", "replace")).decode("utf-8", "replace")


def say(text):
    print(scrub(text), flush=True)


# ---------------------------------------------------------------- reading the keys
def _op(args, extra_env=None):
    env = dict(os.environ, **(extra_env or {}))
    done = subprocess.run([OP] + args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=OP_WAIT)
    if done.returncode:
        first = (done.stderr.strip().splitlines() or [""])[0][:200]
        raise ValueError("op exited %d: %s" % (done.returncode, first))
    return done.stdout


def named(*variables):
    """The values of these environment variables; says which ones are missing."""
    unset = [variable for variable in variables if not os.environ.get(variable)]
    if unset:
        raise ValueError("set %s first, see tools/keyhelper/README.md" % " and ".join(unset))
    return [os.environ[variable] for variable in variables]


def read_openrouter():
    reference, account = named(OPENROUTER_REFERENCE, OPENROUTER_ACCOUNT)
    return _op(["read", reference], {"OP_ACCOUNT": account}).strip()


def read_roboflow():   # as experiments/body/baseline/sam3d/seg_mask.py
    item, account = named(ROBOFLOW_ITEM, ROBOFLOW_ACCOUNT)
    out = _op(["item", "get", item, "--account", account, "--format", "json"])
    for field in json.loads(out).get("fields", []):
        if str(field.get("type", "")).upper() == "CONCEALED" and field.get("value"):
            return str(field["value"]).strip()
    raise ValueError("the item has no CONCEALED field with a value")


def read_fal():        # as experiments/body/baseline/sam3d/run_sam3d.py
    item, account = named(FAL_ITEM, FAL_ACCOUNT)
    return _op(["item", "get", item, "--account", account, "--fields", "credential", "--reveal"]).strip()


READERS = {"openrouter": read_openrouter, "roboflow": read_roboflow, "fal": read_fal}


def take_given_keys():
    """{service: key} of the keys given in KEY_VARIABLES, all taken out of the environment so that no program started from here gets them."""
    given = {service: os.environ.pop(variable, "").strip() for service, variable in KEY_VARIABLES.items()}
    return {service: key for service, key in given.items() if key}


def key_from_file(value):
    """(service, key) of --key-file SERVICE=PATH; the path - is standard input. Raises ValueError, which never quotes what is in the file."""
    service, _, path = value.partition("=")
    if service not in SERVICES or not path:
        raise ValueError("--key-file wants SERVICE=PATH, with one of %s" % ", ".join(SERVICES))
    try:
        text = sys.stdin.readline() if path == "-" else Path(path).read_text()
    except (OSError, UnicodeError) as error:
        raise ValueError("--key-file: %s cannot be read (%s)" % (path, type(error).__name__))
    return service, text.strip()


def read_keys(wanted, given=None):
    """given: keys that came from the environment (take_given_keys) or a file (key_from_file); only the others are asked of 1Password."""
    keys, given = {}, given or {}
    for service in wanted:
        try:
            key = given[service] if service in given else READERS[service]()
            if len(key) < 8 or not all(33 <= ord(c) <= 126 for c in key):
                raise ValueError("what came back does not look like a key")
        except ValueError as error:
            # a JSON error text never quotes the document; our own messages never quote the value
            say("%s: could NOT read the key (%s); this service is unavailable" % (service, error))
            continue
        except Exception as error:  # noqa: BLE001  (type only: the text could quote op's output)
            say("%s: could NOT read the key (%s); this service is unavailable" % (service, type(error).__name__))
            continue
        remember(key)
        keys[service] = key
    return keys


# ---------------------------------------------------------------- forwarding
def tls_context():
    context = ssl.create_default_context()
    if not context.get_ca_certs() and os.path.exists("/etc/ssl/cert.pem"):   # python.org builds start with no certificates
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


def connect(scheme, host, port, timeout):
    """A connection that never follows redirects and never goes through a proxy. rehearse.py replaces this."""
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=tls_context())
    return http.client.HTTPConnection(host, port, timeout=timeout)


def exchange(connection, method, target, body, headers, timeout):
    """One request -> (status, header pairs, body). `timeout` bounds all of it, from the name lookup to the last byte: a socket timeout bounds
    only each wait, so a slow answer could outlast the caller. Raises on an answer that ends early."""
    got, expired = {}, threading.Event()

    def work():
        try:
            connection.connect()
            got["socket"] = connection.sock      # http.client forgets it once the headers are in
            if expired.is_set():                 # the caller has been told it failed: do not send it now
                return
            connection.request(method, target, body=body, headers=headers)
            answer = connection.getresponse()
            data = answer.read(MAX_ANSWER + 1)
            if len(data) > MAX_ANSWER:
                raise ValueError("the answer is too large")
            if answer.length:                    # what Content-Length promised and did not come; read(n) does not complain itself
                raise ValueError("the answer was cut off, %d bytes missing" % answer.length)
            got["answer"] = answer.status, answer.getheaders(), data
        except Exception as error:  # noqa: BLE001
            got["error"] = error
        finally:
            connection.close()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        expired.set()
        if got.get("socket") is not None:
            try:
                socket.socket.shutdown(got["socket"], socket.SHUT_RDWR)   # frees the worker
            except OSError:
                pass
        raise TimeoutError("timed out: no complete answer in %g s" % timeout)
    if "error" in got:
        raise got["error"]
    return got["answer"]


def clean_query(query):
    return "&".join(q for q in query.split("&") if q and urllib.parse.unquote_plus(q.split("=", 1)[0]).strip().lower() not in SECRET_PARAMS)


def check_url(url, test_upstreams):
    """-> (service, scheme, host, port, netloc, path, query). Raises Refused. The request is rebuilt from these parts only."""
    if not isinstance(url, str) or not url or any(not 33 <= ord(c) <= 126 for c in url) or "\\" in url:
        raise Refused(400, "the url must be plain printable ASCII without spaces or backslashes")
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        raise Refused(400, "the url could not be parsed")
    netloc = parts.netloc.lower()
    if parts.scheme == "http" and netloc in test_upstreams:
        service, scheme, host, port = test_upstreams[netloc], "http", "127.0.0.1", int(netloc.rsplit(":", 1)[1])
        prefixes = tuple(p for h, s in HOSTS.items() if s == service for p in PATHS[h])
    else:
        if parts.scheme != "https":
            raise Refused(403, "only https is forwarded")
        host = netloc[:-4] if netloc.endswith(":443") else netloc
        if host not in HOSTS:
            raise Refused(403, "host not in the allowlist")
        service, scheme, port, netloc, prefixes = HOSTS[host], "https", 443, host, PATHS[host]
    path = parts.path
    decoded = urllib.parse.unquote(path)
    if ".." in decoded or "//" in decoded or "\\" in decoded or "%" in decoded:
        raise Refused(403, "path not allowed")
    if not any(path == p.rstrip("/") or path.startswith(p if p.endswith("/") else p + "/") for p in prefixes):
        raise Refused(403, "path not in the allowlist for this host")
    return service, scheme, host, port, netloc, path, clean_query(parts.query)


def check_sdk(method, target):
    """A request line under /sdk/ -> the same parts as check_url. Raises Refused. The caller's placeholder key is dropped with the query's other secrets."""
    raw, _, query = target[len("/sdk/"):].partition("?")
    host, slash, path = raw.partition("/")
    if any(not 33 <= ord(c) <= 126 for c in target) or host not in SDK_CALLS:
        raise Refused(403, "host not in the allowlist")
    path = slash + path
    if not any(method == m and p.fullmatch(path) for m, p in SDK_CALLS[host]):
        raise Refused(403, "call not in the allowlist for the Roboflow SDK")
    return "roboflow", "https", host, 443, host, path, clean_query(query)


def check_new_project(method, parts, headers, body):
    """The one allowed call that names a project in its body, not in its path: creating it. -> (headers, body) to send. Raises Refused.
    Only a private project with one of the experiment's names; the body sent is the one that was checked."""
    host, path, query = parts[2], parts[5], parts[6]
    if not (method == "POST" and host == "api.roboflow.com" and re.fullmatch("/%s/projects" % _W, path)):
        return headers, body
    try:
        ask = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        ask = None
    if not (not query and isinstance(ask, dict) and set(ask) <= {"name", "type", "license", "annotation"} and isinstance(ask.get("name"), str)
            and re.fullmatch(_P, ask["name"]) and ask.get("license") == "Private"):
        raise Refused(403, "only a private project with a name in the allowlist may be created")
    headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    return dict(headers, **{"Content-Type": "application/json"}), json.dumps(ask).encode()


def check_video_session(parts, headers, body):
    """Starting a video-file session (inference_sdk.webrtc) -> (headers, body) to send. Raises Refused. One session is one call but is billed by time, so:
    only an uploaded file, only a Workflow sent inline, always a time limit of at most an hour, and no other machine or region than the service's default.
    The caller's placeholder key is dropped; the real one goes in the header like everywhere else."""
    if parts[2] != "serverless.roboflow.com" or parts[5] != "/initialise_webrtc_worker":
        return headers, body
    try:
        ask = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        ask = None
    flow = ask.get("workflow_configuration") if isinstance(ask, dict) else None
    if not (not parts[6] and isinstance(flow, dict) and isinstance(flow.get("workflow_specification"), dict)
            and set(flow) <= {"type", "image_input_name", "workflows_parameters", "workflow_specification"}
            and set(ask) <= {"api_key", "workflow_configuration", "webrtc_offer", "webrtc_config", "webrtc_realtime_processing", "stream_output", "data_output",
                             "declared_fps", "processing_timeout", "video_file_upload"}
            and ask.get("video_file_upload") is True and type(ask.get("processing_timeout")) is int and 1 <= ask["processing_timeout"] <= 3600):
        raise Refused(403, "only a video file through an inline Workflow, with a processing_timeout of 1 to 3600 s and the default plan, may be started")
    ask.pop("api_key", None)
    headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    return dict(headers, **{"Content-Type": "application/json"}), json.dumps(ask).encode()


EVAL_KEYS = {"": {"name", "description", "specId", "evalDatasetId", "subject"}, "/specs": {"name", "spec"}, "/specs/validate": {"spec"}, "/bindings/validate": {"specId", "evalDatasetId", "subject", "bindingSet"},
             "/eval-datasets": {"name", "description", "inputs", "groundTruthContract"}, "/cases": {"name", "inputs", "groundTruth", "slices"}, "/uploads": {"assetName", "contentType", "expectedSize"},
             "/complete": set(), "/runs": {"executions", "caseSelection", "executionReuse"}}
EVAL_BLOCKS = ("roboflow_core/google_gemini@v8", "roboflow_core/decision_model@v1", "roboflow_core/open_ai_decisions@v1")
EVAL_CASES, EVAL_WORKFLOWS, EVAL_PICTURE = 48, 6, 20_000_000


def check_eval(method, parts, headers, body):
    """Workflow Evals, the calls that create or start something -> (headers, body) to send. Raises Refused. Only the fields listed; names that start with kick3d (Roboflow cannot delete
    checks and datasets); JPEGs only; Workflows sent inline, whose steps are our own Python or the model blocks listed (so none that writes to a project); a run of at most 6 Workflows and 48 named cases."""
    if method != "POST" or parts[2] != "api.roboflow.com" or not parts[5].startswith(_E):
        return headers, body
    path = parts[5][len(_E):]
    kind = path if path in EVAL_KEYS else "/" + path.rpartition("/")[2]
    try:
        ask = json.loads(body or b"{}")
        ours = lambda s: s["kind"] == "inline" and set(s) <= {"kind", "subjectKey", "manifest"} and all("/" not in b["type"] or b["type"] in EVAL_BLOCKS for b in s["manifest"]["steps"])      # noqa: E731
        good = (not parts[6] and isinstance(ask, dict) and set(ask) <= EVAL_KEYS[kind] and ("subject" not in ask or ours(ask["subject"]))
                and (kind not in ("", "/specs", "/eval-datasets") or ask["name"].startswith("kick3d"))
                and (kind != "/uploads" or ask["contentType"] == "image/jpeg" and type(ask["expectedSize"]) is int and 0 < ask["expectedSize"] <= EVAL_PICTURE))
        if kind == "/runs":
            runs, chosen = ask["executions"], ask["caseSelection"]
            good = (good and isinstance(runs, list) and 1 <= len(runs) <= EVAL_WORKFLOWS and all(set(r) == {"subject", "bindingSet"} and ours(r["subject"]) for r in runs)
                    and set(chosen) == {"kind", "caseIds"} and chosen["kind"] == "explicit" and isinstance(chosen["caseIds"], list) and 1 <= len(chosen["caseIds"]) <= EVAL_CASES)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        good = False
    if not good:
        raise Refused(403, "this eval call is not one of those allowed (see check_eval)")
    headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    return dict(headers, **{"Content-Type": "application/json"}), json.dumps(ask).encode()


CLOUD_WORKFLOWS = ("kick3d-stream-timing", "kick3d-buffer-memory")   # the saved Workflows a Cloud Job may run
CLOUD_JOB_SECONDS = 3600                         # the longest processing time a Cloud Job may ask for
CLOUD_BODY_BYTES = 2000                          # the largest body of these calls


def cloud_job_body(batch, seconds, workflow=CLOUD_WORKFLOWS[0]):
    """The only Cloud Job that may be started: every frame of the videos in `batch` through one of our Workflows, on the default machine."""
    return {"type": "simple-video-processing-v1", "processingTimeoutSeconds": seconds,
            "jobInput": {"type": "staging-batch-input-v1", "batchId": batch},
            "computeConfiguration": {"type": "compute-configuration-v2"},
            "processingSpecification": {"type": "workflows-processing-specification-v1", "workspace": "3d-sports", "workflowId": workflow,
                                        "imageInputName": "image", "persistImagesOutputs": False, "aggregationFormat": "jsonl"}}


def cloud_query_is_allowed(query, allowed_names):
    """Only the names listed for the call, each once; a file or batch name of ours."""
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
    given = dict(pairs)
    return (len(given) == len(pairs) and set(given) <= allowed_names
            and given.get("activeOnly", "true") in ("true", "false")
            and re.fullmatch(r"[a-z0-9-]{1,50}[.]mp4", given.get("fileName", "x.mp4")) is not None
            and re.fullmatch(_OUR_ID, given.get("displayName", "kick3d-x")) is not None)


def cloud_body_is_allowed(path, ask):
    """Starting a Cloud Job takes exactly the body of cloud_job_body. Other calls take none."""
    if path.startswith(_JOBS + "/"):
        batch, seconds = ask["jobInput"]["batchId"], ask["processingTimeoutSeconds"]
        workflow = ask["processingSpecification"]["workflowId"]
        return (re.fullmatch(_OUR_ID, batch) is not None and type(seconds) is int and 1 <= seconds <= CLOUD_JOB_SECONDS
                and type(workflow) is str and workflow in CLOUD_WORKFLOWS and ask == cloud_job_body(batch, seconds, workflow))
    return ask == {}


def is_cloud_job_start(method, host, path):
    """Whether the call starts a Cloud Job, which is paid for."""
    is_job_path = re.fullmatch(_JOBS + "/" + _OUR_ID, path) is not None
    return method == "POST" and host == "api.roboflow.com" and is_job_path


def check_cloud_job_call(method, parts, headers, body):
    """Cloud Jobs -> (headers, body) to send. Raises Refused.
    The path was checked in check_sdk; here its query and its body."""
    host, path, query = parts[2], parts[5], parts[6]
    allowed_names = next((names for allowed_method, pattern, names in CLOUD_JOB_CALLS
                          if allowed_method == method and pattern.fullmatch(path)), None)
    if host != "api.roboflow.com" or allowed_names is None:
        return headers, body
    try:
        good = len(body) <= CLOUD_BODY_BYTES and cloud_query_is_allowed(query, allowed_names)
        ask = json.loads(body or b"{}") if good else None
        good = good and (cloud_body_is_allowed(path, ask) if method == "POST" else not body)
    except (ValueError, TypeError, KeyError, RecursionError):
        good = False
    if not good:
        raise Refused(403, "this Cloud Jobs call is not one of those allowed "
                           "(see check_cloud_job_call)")
    if not body:
        return headers, body
    headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    return dict(headers, **{"Content-Type": "application/json"}), json.dumps(ask).encode()


class State:
    def __init__(self, keys, caps, ttl, test_upstreams, log_file):
        self.keys, self.caps, self.test_upstreams = keys, caps, test_upstreams
        self.calls = {counted: 0 for counted in CAPS}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.end_wall, self.end_clock = time.time() + ttl, time.monotonic() + ttl
        self.log_file = log_file

    def left(self):   # wall clock too: the monotonic clock stands still while a Mac sleeps
        return max(0.0, min(self.end_wall - time.time(), self.end_clock - time.monotonic()))

    def log(self, service, method, where, status, sent, got):
        line = "%s %s %s %s %s sent=%d received=%d\n" % (time.strftime("%Y-%m-%dT%H:%M:%S%z"), service, method, where, status, sent, got)
        with self.lock:
            self.log_file.write(scrub(line))
            self.log_file.flush()

    def status(self):
        with self.lock:
            services = {s: {"available": s in self.keys, "calls": self.calls[s], "limit": self.caps[s]} for s in SERVICES}
            job_starts = {"calls": self.calls[CLOUD_JOB_STARTS],
                          "limit": self.caps[CLOUD_JOB_STARTS]}
        return {"keyhelper": 1, "services": services, CLOUD_JOB_STARTS: job_starts,
                "seconds_left": int(self.left())}

    def forward(self, ask):
        """The /forward body (a dict) -> the answer dict. Raises Refused."""
        if not isinstance(ask, dict):
            raise Refused(400, "the body must be a JSON object")
        method = ask.get("method")
        if method not in ("GET", "POST", "PUT"):
            raise Refused(400, "method must be GET, POST or PUT")
        where = check_url(ask.get("url"), self.test_upstreams)
        given = ask.get("headers") or {}
        if not isinstance(given, dict):
            raise Refused(400, "headers must be an object")
        try:
            body = base64.b64decode(ask["body_b64"], validate=True) if ask.get("body_b64") else None
            timeout = float(ask.get("timeout") or 120)
        except (ValueError, TypeError):
            raise Refused(400, "bad body_b64 or timeout")
        if not math.isfinite(timeout):
            raise Refused(400, "bad timeout")
        status, back, data = self.send(method, where, given, body, min(600.0, max(1.0, timeout)))
        return {"status": status, "headers": back, "body_b64": base64.b64encode(data).decode()}

    def send(self, method, parts, given, body, timeout):
        """An allowed call, with the key added -> (status, headers, body), scrubbed. `parts` comes from check_url or check_sdk. Raises Refused."""
        service, scheme, host, port, netloc, path, query = parts
        headers = {}
        for name, value in given.items():
            if str(name).lower() in PASS_HEADERS:
                value = str(value)
                if any(not 32 <= ord(c) <= 126 for c in value):
                    raise Refused(400, "a header value is not plain ASCII")
                headers[str(name).title()] = value
        key = self.keys.get(service)
        if key is None:
            raise Refused(503, "%s is unavailable: its key was not read at start" % service)
        with self.lock:
            if self.calls[service] >= self.caps[service]:
                raise Refused(429, "the %s limit of %d calls for this session is used up" % (service, self.caps[service]))
            if is_cloud_job_start(method, host, path):
                if self.calls[CLOUD_JOB_STARTS] >= self.caps[CLOUD_JOB_STARTS]:
                    raise Refused(429, "the limit of %d Cloud Job starts for this session is "
                                  "used up" % self.caps[CLOUD_JOB_STARTS])
                self.calls[CLOUD_JOB_STARTS] += 1
            self.calls[service] += 1
        headers["Host"] = netloc
        headers["Accept-Encoding"] = "identity"    # a compressed answer could not be scrubbed
        headers["Authorization"] = "%s %s" % (AUTH[service], key)
        where, sent = netloc + path, len(body or b"")
        try:
            status, pairs, data = exchange(connect(scheme, host, port, timeout), method, path + ("?" + query if query else ""), body, headers, timeout)
            if any(k.lower() == "content-encoding" and v.strip().lower() not in ("", "identity") for k, v in pairs):
                raise ValueError("the answer is compressed, so it cannot be scrubbed")
            back = {k.lower(): scrub(v) for k, v in pairs if k.lower() in BACK_HEADERS}
        except Exception as error:  # noqa: BLE001  (never let a library's text, which may quote headers, out unscrubbed)
            slow = "timed out" in str(error).lower() or type(error).__name__ in ("timeout", "TimeoutError")
            self.log(service, method, where, "timeout" if slow else "failed", sent, 0)
            raise Refused(504 if slow else 502, scrub("upstream %s: %s" % (type(error).__name__, error))[:300])
        data = scrub_bytes(data)
        self.log(service, method, where, status, sent, len(data))
        return status, back, data


# ---------------------------------------------------------------- the local server
class Handler(http.server.BaseHTTPRequestHandler):
    timeout = 60
    server_version, sys_version = "keyhelper", ""

    def log_message(self, *args):
        pass

    def reply(self, code, obj):
        data = scrub_bytes(json.dumps(obj).encode())
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def relay(self, status, headers, data):
        """An SDK call's answer as it is. No Location: the SDK would follow it by itself."""
        self.send_response(status)
        for name in ("content-type", "retry-after"):
            if name in headers:
                self.send_header(name.title(), " ".join(headers[name].split()))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def guard(self, any_type=False):
        """Browser protection. A web page cannot send the custom header cross-origin without a preflight, which is refused."""
        port = self.server.server_address[1]
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].lower() not in ("127.0.0.1:%d" % port, "localhost:%d" % port):
            raise Refused(403, "wrong Host header")
        if self.headers.get("Origin") is not None or self.headers.get("Referer") is not None:
            raise Refused(403, "requests from web pages are refused")
        if self.headers.get("X-Keyhelper") != "1":
            raise Refused(403, "the X-Keyhelper: 1 header is required")
        if not any_type and (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            raise Refused(403, "Content-Type: application/json is required")

    def handle_one(self):
        state = self.server.state
        try:
            # take the body off the socket first, so that a refusal reaches the caller instead of a reset
            if self.headers.get("Transfer-Encoding"):
                raise Refused(400, "chunked requests are not accepted")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_REQUEST:
                raise Refused(413, "the request is too large or has a bad length")
            body = self.rfile.read(length)
            sdk = self.path.startswith("/sdk/")
            self.guard(any_type=sdk)     # the SDK sends pictures as forms; the X-Keyhelper header alone already keeps web pages out
            if state.left() <= 0:
                raise Refused(503, "the session has ended")
            if sdk:
                parts = check_sdk(self.command, self.path)
                headers, body = check_new_project(self.command, parts, dict(self.headers.items()), body)
                headers, body = check_video_session(parts, headers, body)
                headers, body = check_eval(self.command, parts, headers, body)
                headers, body = check_cloud_job_call(self.command, parts, headers, body)
                return self.relay(*state.send(self.command, parts, headers, body or None, 300.0))
            if self.command == "GET" and self.path == "/status":
                return self.reply(200, state.status())
            if self.command == "POST" and self.path == "/stop":
                self.reply(200, {"stopping": True})
                return state.stop.set()
            if self.command == "POST" and self.path == "/forward":
                try:
                    ask = json.loads(body)
                except (ValueError, RecursionError):
                    raise Refused(400, "the body is not JSON")
                return self.reply(200, state.forward(ask))
            raise Refused(404 if self.command in ("GET", "POST") else 405, "no such endpoint")
        except Refused as error:
            self.reply(error.status, {"error": scrub(error), "keyhelper": True})

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = handle_one


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):   # no traceback: its text could quote a header
        say("a request failed: %s" % sys.exc_info()[0].__name__)


def harden():
    os.environ.pop("SSLKEYLOGFILE", None)              # would record the TLS secrets of every call
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass
    failed = "unknown system"
    try:
        import ctypes
        if sys.platform == "darwin":
            failed = ctypes.CDLL(None).ptrace(31, 0, None, 0)   # PT_DENY_ATTACH: no debugger may attach and read memory
        elif sys.platform.startswith("linux"):
            failed = ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)     # PR_SET_DUMPABLE off: the same, and /proc shows this process's environment to root only
    except Exception as error:  # noqa: BLE001
        failed = type(error).__name__
    if failed:
        say("WARNING: this process could not be closed to other programs of your user (%s): they can read the keys in its memory%s"
            % (failed, ", and in /proc those given in a variable" if sys.platform.startswith("linux") else ""))


def parse_upstreams(values, parser):
    upstreams = {}
    for value in values:
        url, _, service = value.partition("=")
        parts = urllib.parse.urlsplit(url)
        try:
            port = parts.port
        except ValueError:
            port = None
        if parts.scheme != "http" or parts.netloc != "127.0.0.1:%s" % port or parts.path not in ("", "/") or service not in SERVICES:
            parser.error("--allow-test-upstream wants http://127.0.0.1:PORT=service")
        upstreams[parts.netloc] = service
    return upstreams


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--only", default=",".join(SERVICES), help="comma list of " + ",".join(SERVICES))
    parser.add_argument("--ttl-hours", type=float, default=8.0)
    for service in SERVICES:
        parser.add_argument("--cap-" + service, type=int, default=CAPS[service], help="most calls this session (default %d)" % CAPS[service])
    parser.add_argument("--cap-cloud-job-starts", type=int, default=MOST_CLOUD_JOB_STARTS,
                        help="most Cloud Jobs started this session (default %d)"
                        % MOST_CLOUD_JOB_STARTS)
    parser.add_argument("--key-file", action="append", default=[], metavar="SERVICE=PATH",
                        help="read this service's key from a file, or from standard input with the path -; 1Password is not asked for it")
    parser.add_argument("--allow-test-upstream", action="append", default=[], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    wanted = list(dict.fromkeys(s.strip() for s in args.only.split(",") if s.strip()))
    if not wanted or any(s not in SERVICES for s in wanted):
        parser.error("--only takes a comma list of " + ",".join(SERVICES))
    if not 0 < args.ttl_hours <= 24:
        parser.error("--ttl-hours must be above 0 and at most 24")
    if args.allow_test_upstream and OP == REAL_OP:
        parser.error("--allow-test-upstream is for rehearse.py only: it is refused when the real 1Password CLI is in use")
    upstreams = parse_upstreams(args.allow_test_upstream, parser)
    harden()
    given = take_given_keys()
    try:
        given.update(key_from_file(value) for value in args.key_file)
    except ValueError as error:
        parser.error(str(error))

    # take the port before asking 1Password, so that a taken port does not cost a prompt
    server = Server(("127.0.0.1", args.port), Handler, bind_and_activate=False)
    try:
        server.server_bind()
    except OSError as error:
        say("cannot use port %d (%s): is a helper already running?" % (args.port, error.strerror))
        server.server_close()
        return 1
    asked = [service for service in wanted if service not in given]
    if len(asked) < len(wanted):
        say("keys given without 1Password: %s" % ", ".join(service for service in wanted if service in given))
    if asked:
        say("reading keys from 1Password (approve the prompts): %s" % ", ".join(asked))
    keys = read_keys(wanted, given)
    if not keys:
        say("no key could be read; not starting")
        server.server_close()
        return 1
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / ("helper-%s.log" % time.strftime("%Y%m%d-%H%M%S"))
    with os.fdopen(os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as log_file:
        caps = {s: getattr(args, "cap_" + s) for s in CAPS}
        server.state = state = State(keys, caps, args.ttl_hours * 3600, upstreams, log_file)
        server.server_activate()
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, lambda *_: state.stop.set())
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        say("listening on http://127.0.0.1:%d" % server.server_address[1])
        say("ready: %s%s" % (", ".join("%s (up to %d calls)" % (s, caps[s]) for s in keys),
                             "" if len(keys) == len(wanted) else "; UNAVAILABLE: " + ", ".join(s for s in wanted if s not in keys)))
        say("stops at %s" % time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(state.end_wall)))
        say("log: %s" % log_path)
        say("in the shell that runs the scripts: export KICK3D_KEYHELPER=http://127.0.0.1:%d" % server.server_address[1])
        while state.left() > 0 and not state.stop.wait(min(0.2, state.left())):
            pass
        say("stopped: %s" % ("asked to" if state.stop.is_set() else "time limit reached"))
        time.sleep(0.2)     # let the answer to /stop get out
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
