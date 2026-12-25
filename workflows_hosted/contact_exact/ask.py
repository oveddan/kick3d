"""One question about each of some pictures, to Roboflow's hosted Gemini block, through the key helper. Every answer is kept on disk by its content."""
import base64
import hashlib
import json
import re
import threading
import time

import shots  # noqa: F401  (first: it sets the paths)
import client
import cv2

KEEP = shots.OUT / "answers"
URL = "https://serverless.roboflow.com/workflows/run"
SPEC = {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}, {"type": "WorkflowParameter", "name": "prompt"}],
        "steps": [{"type": "roboflow_core/google_gemini@v8", "name": "ask", "images": "$inputs.image", "task_type": "unconstrained", "prompt": "$inputs.prompt", "model_version": "gemini-4-argon",
                   "thinking_level": "low", "max_tokens": 6000, "api_key": "rf_key:account", "max_concurrent_requests": 8}],
        "outputs": [{"type": "JsonField", "name": "answer", "selector": "$steps.ask.output"}]}
count, lock = {"requests": 0, "model": 0, "seconds": 0.0}, threading.Lock()


class Stop(SystemExit):
    pass


def post(spec, inputs, timeout=300):
    """-> (rows, seconds). A 402 or a refusal of the helper stops the whole program."""
    body = json.dumps({"specification": spec, "inputs": inputs}).encode()
    for k in range(3):
        t = time.time()
        status, head, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, timeout)
        with lock:
            count["requests"] += 1
        if status == 200:
            return json.loads(data)["outputs"], time.time() - t
        text = data[:1200].decode("utf8", "replace")
        if status == 402 or "402" in text[:600] and "credit" in text.lower() or any(h.lower() == "x-keyhelper-error" for h in head):
            raise Stop("STOP: %d %s" % (status, text))
        if k == 2 or not (status >= 500 or status == 429 or "webexec server" in text or "Modal endpoint" in text):
            raise RuntimeError("HTTP %d %s" % (status, text))
        time.sleep(3)


def b64(jpg):
    return {"type": "base64", "value": base64.b64encode(jpg).decode()}


def jpg(picture, quality=88):
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def read(text):
    try:
        return json.loads(re.search(r"\{.*\}", str(text), re.S).group(0))
    except (AttributeError, ValueError):
        return {}


def ask(pictures, prompt, log=None):
    """[answer dict per picture], one model call each, one request. `log` gets (model calls, seconds) as they were when first asked."""
    KEEP.mkdir(parents=True, exist_ok=True)
    data = [p if isinstance(p, bytes) else jpg(p) for p in pictures]
    paths = [KEEP / (hashlib.sha1(prompt.encode() + d).hexdigest()[:20] + ".json") for d in data]
    todo = [i for i, p in enumerate(paths) if not p.is_file()]
    if todo:
        rows, s = post(SPEC, {"image": [b64(data[i]) for i in todo], "prompt": prompt})
        with lock:
            count["model"] += len(todo)
            count["seconds"] += s
        for i, r in zip(todo, rows):
            paths[i].write_text(json.dumps({"answer": r["answer"], "seconds": round(s, 2)}))
    kept = [json.loads(p.read_text()) for p in paths]
    if log is not None:
        log.append((len(kept), max(k["seconds"] for k in kept)))
    return [read(k["answer"]) for k in kept]
