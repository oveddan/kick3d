"""Collect every shot of the seven clips with its stored verdicts, and embed a frame or two of it.

From the project root, for each embedding model (a definition file in this folder):
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/embeddings/failures/embed_shots.py clip
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/embeddings/failures/embed_shots.py perception_encoder

Writes, all under out/ (not in git):
    shots.json          a row for each shot: see `Shot`
    frames/<name>.jpg   the pictures that are sent (footage); the name is made by `picture_name`
    <model>.npz         one embedding for each picture, under the picture's name

Frame numbers count from 0 at the start of the clip's video. What is already in out/ is not made or
asked for again, so a second run makes no calls; delete out/ to use another stored run.
"""
import json
import sys
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_hosted"), str(ROOT / "pipeline/workflows_hosted/contact_exact")]
import clips  # noqa: E402
import hosted  # noqa: E402
import shots as film_shots  # noqa: E402

RUN = ROOT / "pipeline/workflows_run/out/run5"     # the stored run all labels come from
OUT = HERE / "out"
SHOTS_FILE = OUT / "shots.json"
FRAMES = OUT / "frames"

PICTURE_WIDTH = 640         # pixels; both models shrink a picture to 336 or less themselves
PICTURES_PER_REQUEST = 8    # chosen by hand: a request stays under about 1 MB

# The two moments of a shot that are embedded.
MIDDLE = "middle"
CONTACT = "contact"

# What the stored run says about a shot's camera. Only a kick shot with a contact frame is tried.
SOLVED = "solved"
REFUSED = "refused"
NOT_TRIED = "not tried"

Event = dict[str, Any]              # one line of a run's events.jsonl; its keys depend on the step
Embedding = NDArray[np.float32]     # shape (length,), as the model gives it


class Shot(TypedDict):
    """One shot of a clip, with what the stored run made of it."""
    clip: str
    shot: int                       # counts from 0 within the clip
    kind: str                       # the picking step's word: live, replay_main_action, ...
    is_kick_shot: bool
    camera: str                     # SOLVED, REFUSED or NOT_TRIED
    camera_why: list[str]           # the reasons stored with a refusal
    frames: dict[str, int]          # {moment: frame number}; CONTACT only where one was found


def main() -> None:
    """Embed the frames of all shots with the model named on the command line."""
    model = sys.argv[1]
    FRAMES.mkdir(parents=True, exist_ok=True)
    shots = collect_shots()
    SHOTS_FILE.write_text(json.dumps(shots, indent=1))
    save_pictures(shots)
    embed_pictures(model, all_picture_names(shots))


# ---- the shots and their labels
def collect_shots() -> list[Shot]:
    """Every shot of every clip, in the order of the clips and of the video."""
    return [shot for clip in clips.NAME for shot in shots_of_clip(clip)]


def shots_of_clip(clip: str) -> list[Shot]:
    """The rows of one clip, read from its stored events."""
    lines = (RUN / clip / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    cuts = [event for event in events if event["step"] == "cuts"][-1]
    picks = events_by_shot(events, "pick")
    contacts = events_by_shot(events, "contact")
    cameras = events_by_shot(events, "camera")
    return [
        shot_row(clip, number, cut, picks[number], contacts.get(number), cameras.get(number))
        for number, cut in enumerate(cuts["shots"])
    ]


def events_by_shot(events: list[Event], step: str) -> dict[int, Event]:
    """{shot number: its event of this step}; shots without one are left out."""
    return {event["shot"]: event for event in events if event["step"] == step}


def shot_row(clip: str, number: int, cut: list[Any], pick: Event, contact: Event | None,
             camera: Event | None) -> Shot:
    """One row. cut: [first frame, last frame, how the shot begins]."""
    first_frame, last_frame = cut[:2]
    frames = {MIDDLE: (first_frame + last_frame) // 2}
    if contact and contact["frame"] is not None:
        frames[CONTACT] = contact["frame"]
    # A shot without a contact frame also gets a stored refusal, but no picture of it was looked at.
    was_tried = camera is not None and CONTACT in frames
    return Shot(
        clip=clip,
        shot=number,
        kind=pick["kind"],
        is_kick_shot=pick["picked"],
        camera=camera_verdict(camera) if was_tried else NOT_TRIED,
        camera_why=(camera.get("why") or []) if was_tried else [],
        frames=frames,
    )


def camera_verdict(camera: Event) -> str:
    """The stored yes or no in this file's words."""
    return SOLVED if camera["accepted"] else REFUSED


# ---- the pictures
def picture_name(shot: Shot, moment: str) -> str:
    """The name of a shot's picture in out/frames/ and of its embedding."""
    return f"{shot['clip']}_{shot['shot']}_{moment}"


def all_picture_names(shots: list[Shot]) -> list[str]:
    """The name of every picture there is to embed."""
    return [picture_name(shot, moment) for shot in shots for moment in shot["frames"]]


def picture_path(name: str) -> Path:
    """Where a picture is kept."""
    return FRAMES / f"{name}.jpg"


def save_pictures(shots: list[Shot]) -> None:
    """Cut the frames that are not in out/frames/ yet out of the videos, PICTURE_WIDTH wide."""
    for shot in shots:
        for moment, frame_number in shot["frames"].items():
            path = picture_path(picture_name(shot, moment))
            if not path.is_file():
                film = film_shots.film(shot["clip"])
                picture = film.grab([frame_number], PICTURE_WIDTH)[frame_number]
                cv2.imwrite(str(path), picture)


# ---- the embeddings
def embeddings_path(model: str) -> Path:
    """Where the embeddings of a model are kept."""
    return OUT / f"{model}.npz"


def load_embeddings(model: str) -> dict[str, Embedding]:
    """{picture name: embedding}; empty if the model has not been asked yet."""
    path = embeddings_path(model)
    if not path.is_file():
        return {}
    with np.load(path) as stored:
        return dict(stored)


def embed_pictures(model: str, names: list[str]) -> None:
    """Ask for the embeddings that are not stored yet, and store them after each request."""
    embeddings = load_embeddings(model)
    missing = [name for name in names if name not in embeddings]
    for start in range(0, len(missing), PICTURES_PER_REQUEST):
        batch = missing[start:start + PICTURES_PER_REQUEST]
        embeddings.update(ask_for_embeddings(model, batch))
        np.savez(embeddings_path(model), **embeddings)
    print(f"{model}: {len(embeddings)} embeddings stored, {len(hosted.calls)} hosted calls made")


def ask_for_embeddings(model: str, names: list[str]) -> dict[str, Embedding]:
    """One hosted request with several pictures. Raises RuntimeError if the service refuses it."""
    pictures = [hosted.image(picture_path(name)) for name in names]
    # hosted.run looks for the definition from its own folder
    definition = f"../../experiments/embeddings/failures/{model}"
    rows, _ = hosted.run(definition, {"image": pictures})
    return {
        name: np.array(row["embedding"], np.float32)
        for name, row in zip(names, rows, strict=True)
    }


if __name__ == "__main__":
    main()
