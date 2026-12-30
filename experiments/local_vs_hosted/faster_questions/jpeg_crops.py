"""The hosted Workflows after the contact, with their crops as sent now, as JPEG 90 and as JPEG 80.

    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B .../jpeg_crops.py FOLDER_OF_RECORDED_CALLS
Compares every number of the answers with those of a repeat of the unchanged call.
"""
import base64
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools/keyhelper"), str(ROOT / "pipeline/workflows_run")]
import client  # noqa: E402
import run as chain  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
NAMES = ("kick3d-picture", "kick3d-motion-joints", "kick3d-ball-looks", "kick3d-ball-streaks")


def recoded(value: Any, quality: int | None) -> Any:
    """The inputs with every JPEG made again at this quality, if that makes it smaller."""
    if quality is None:
        return value
    if isinstance(value, dict):
        return {key: recoded(each, quality) for key, each in value.items()}
    if isinstance(value, list):
        return [recoded(each, quality) for each in value]
    if isinstance(value, str) and value.startswith("/9j/"):
        picture = cv2.imdecode(np.frombuffer(base64.b64decode(value), np.uint8), cv2.IMREAD_COLOR)
        jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        text = base64.b64encode(jpeg.tobytes()).decode()
        return text if len(text) < len(value) else value
    return value


def numbers(value: Any, name: str = "") -> Iterator[tuple[str, float]]:
    """Every number of an answer, with its place."""
    if isinstance(value, dict):
        for key, each in value.items():
            yield from numbers(each, name + "." + key)
    elif isinstance(value, list):
        for place, each in enumerate(value):
            yield from numbers(each, name + "[%d]" % place)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield name, float(value)


def main() -> None:
    """Every recorded call of these four."""
    for file in sorted(Path(sys.argv[1]).glob("*.json")):
        call = json.loads(file.read_text())
        if call["name"] not in NAMES:
            continue
        definition = json.loads((ROOT / "pipeline" / chain.STEPS[call["name"]][1]).read_text())
        first, line = None, "%s %s:" % (file.stem[:3], call["name"])
        for quality in (None, None, 90, 80):
            body = json.dumps(dict(specification=definition,
                                   inputs=recoded(copy.deepcopy(call["inputs"]), quality))).encode()
            started = time.time()
            status, _, data = client.request("POST", URL, {"Content-Type": "application/json"},
                                             body, 300)
            seconds = time.time() - started
            answer = json.loads(data)["outputs"] if status == 200 else data[:200]
            found = dict(numbers(answer))
            first = first or found
            same = set(found) == set(first)
            # coordinates are in pixels; values up to 1 are confidences
            changes = [abs(found[key] - first[key]) for key in found if key in first
                       and abs(first[key]) > 1]
            line += "  %s %.2f MB %.2f s most change %.2f px, middle %.2f%s" % (
                quality or "now", len(body) / 1e6, seconds, max(changes, default=0),
                sorted(changes)[len(changes) // 2] if changes else 0, "" if same else " OTHER SHAPE")
        print(line, flush=True)


if __name__ == "__main__":
    main()
