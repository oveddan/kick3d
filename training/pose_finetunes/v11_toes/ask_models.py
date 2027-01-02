"""Ask hosted models for the scored pictures; an answer is kept and never asked twice.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    $SDK_PYTHON ask_models.py [model ...]       # names of models.json; default: all that are hosted

Uses the key helper's way for the Roboflow SDK, which is where it allows this workspace's models.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import requests

import places
from places import DATA, HERE, WORK

sys.path.insert(0, str(DATA / "training/exp_unlabelled"))
from shared import sdk  # noqa: E402

VITPOSE = "ViTPose"             # asked by score.py, on this machine
REQUESTS_AT_ONCE = 5
LOWEST_CONFIDENCE = 5           # percent, of a player; as in all earlier rounds


def main(names: list[str]) -> None:
    """Each model, each picture without a stored answer."""
    _, _, key = sdk()
    from roboflow.config import SERVERLESS_URL      # only right after sdk() has set the addresses
    models, pictures = places.read(HERE / "models.json"), places.read(WORK / "scored.json")
    for name in names or [name for name in models if models[name].get("model")]:
        missing = [picture for picture in pictures if not answer_path(name, picture).is_file()]
        address = f"{SERVERLESS_URL}/{models[name]['model']}"
        with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
            list(pool.map(lambda picture: ask(address, key, answer_path(name, picture), DATA / picture["path"]), missing))
        print(name, len(missing), "asked,", len(pictures), "stored", flush=True)


def answer_path(name: str, picture: dict[str, Any]) -> Path:
    """Where an answer is kept."""
    return WORK / "answers" / name / picture["group"].replace(": ", "_").replace(" ", "_") / f"{picture['name']}.json"


def ask(address: str, key: str, target: Path, picture: Path) -> None:
    """One request; stops if it is refused."""
    jpeg = (picture.read_bytes() if picture.suffix == ".jpg"
            else cv2.imencode(".jpg", cv2.imread(str(picture)), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    for attempt in range(3):
        answer = requests.post(address, params=dict(api_key=key, confidence=LOWEST_CONFIDENCE, keypoint_confidence=0),
                               files={"file": ("picture.jpg", jpeg, "image/jpeg")}, timeout=300)
        if answer.status_code == 200:
            places.write(target, answer.json())
            return
        if answer.status_code < 500 or attempt == 2:
            raise SystemExit(f"STOP: {address} HTTP {answer.status_code} {answer.text[:300]}")


if __name__ == "__main__":
    main(sys.argv[1:])
