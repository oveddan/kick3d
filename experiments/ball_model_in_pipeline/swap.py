"""The two ball detectors, and the swap: the model's name is replaced in the body of a request, on its way out.

Every hosted Workflow of the pipeline is sent as its whole definition, from the JSON in this repo, with each
request (pipeline/workflows_hosted/hosted.py). So another detector needs no change of a file here or of
anything saved at Roboflow, and every other step of the definition stays the same.
"""
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"current": "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1",
          "new": "3d-sports/kick-pose-v9-ball-match-2-1-rfdetr-small-t1"}
LOCK = threading.Lock()


def swapped(body: bytes, tag: str) -> bytes:
    """The request with the detector of `tag` in place of today's. Nothing else changes."""
    return body.replace(('"%s"' % MODELS["current"]).encode(), ('"%s"' % MODELS[tag]).encode())


def use_model(tag: str, log: Path) -> None:
    """From now on this process asks the detector of `tag`. Each request gets a line in `log`: which detector, how many
    pictures, how it ended."""
    sys.path.insert(0, str(ROOT / "tools/keyhelper"))
    import client
    send = client.request

    def request(method, url, headers=None, body=None, timeout=120):  # type: ignore[no-untyped-def]
        started, has_detector = time.time(), bool(body) and MODELS["current"].encode() in body
        status = None
        try:
            answer = send(method, url, headers, swapped(body, tag) if has_detector else body, timeout)
            status = answer[0]
            return answer
        finally:
            pictures = body.count(b'"type": "base64"') if body else 0
            with LOCK, open(log, "a") as lines:
                lines.write(json.dumps(dict(detector=MODELS[tag] if has_detector else None, to=url.split("?")[0], pictures=pictures,
                                            status=status, seconds=round(time.time() - started, 2))) + "\n")

    client.request = request
