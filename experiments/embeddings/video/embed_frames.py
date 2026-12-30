"""Embed frames of every shot with a hosted image model, whole and cut round the kicker.

From the project root, after follow_kicker.py, for each model (a definition in experiments/embeddings/failures):
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/embeddings/video/embed_frames.py clip
    (and the same with perception_encoder)

Writes, all under out/ (not in git):
    pictures/<name>.jpg     the pictures that are sent (footage)
    <model>.npz             one embedding for each picture, under the picture's name
What is stored is not made or asked for again.
"""
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import follow_kicker
import kicks

hosted = kicks.embed_shots.hosted

PICTURES = kicks.OUT / "pictures"
WHOLE = "whole"                 # the whole picture, over the wide stretch
KICKER = "kicker"               # a square round the kicker, over the narrow stretch

SECONDS_BETWEEN_SAMPLES = 0.06  # as often as the stored joints: every 3rd frame at 60 a second
PICTURE_SIZE = 336              # pixels of the longer side; what the larger model takes in
JPEG_QUALITY = 90
PICTURES_PER_REQUEST = 48       # chosen by hand: about 1 MB
MOST_CALLS = 140                # for one model; the experiment may make 300
CALLS_AT_ONCE = 4


def main() -> None:
    """Embed all pictures with the model named on the command line."""
    model = sys.argv[1]
    PICTURES.mkdir(parents=True, exist_ok=True)
    names = [name for shot in kicks.all_shots() for name in save_pictures_of_shot(shot)]
    print(f"{len(names)} pictures", flush=True)
    embed_missing(model, names)


def picture_name(shot: kicks.Shot, kind: str, frame: int) -> str:
    """The name of a picture and of its embedding. kind: WHOLE or KICKER."""
    return f"{shot.name}_{kind}_{frame:05d}"


def picture_path(name: str) -> Path:
    """Where a picture is kept."""
    return PICTURES / f"{name}.jpg"


# ---- the pictures
def save_pictures_of_shot(shot: kicks.Shot) -> list[str]:
    """Cut what is missing out of the video; the names of all pictures of the shot."""
    whole_frames = sampled_frames(shot)
    track = follow_kicker.load_track(shot)
    whole_names = [picture_name(shot, WHOLE, frame) for frame in whole_frames]
    kicker_names = [picture_name(shot, KICKER, frame) for frame in track]
    names = whole_names + kicker_names
    if not all(picture_path(name).is_file() for name in names):
        pictures = kicks.film_shots.film(shot.clip).grab([*whole_frames, *track])
        for name, frame in zip(whole_names, whole_frames):
            save_picture(name, pictures[frame])
        for name, (frame, joints) in zip(kicker_names, track.items()):
            save_picture(name, square_round_kicker(pictures[frame], joints))
    return names


def sampled_frames(shot: kicks.Shot) -> list[int]:
    """The frames of the wide stretch that are embedded, always with its last one."""
    first, last = kicks.wide_range(shot)
    step = max(1, int(SECONDS_BETWEEN_SAMPLES * shot.frames_per_second))
    return sorted({*range(first, last + 1, step), last})


def square_round_kicker(picture: follow_kicker.ColourImage,
                        joints: follow_kicker.JointPixels) -> follow_kicker.ColourImage:
    """The part of the picture round his joints, with room on every side."""
    left, top, right, bottom = follow_kicker.box_round(joints)
    longer_side = max(right - left, bottom - top)
    reach = longer_side * (0.5 + follow_kicker.MARGIN)
    column, row = (left + right) / 2, (top + bottom) / 2
    first_column, first_row = max(0, int(column - reach)), max(0, int(row - reach))
    return picture[first_row:int(row + reach), first_column:int(column + reach)]


def save_picture(name: str, picture: follow_kicker.ColourImage) -> None:
    """Store a picture, its longer side PICTURE_SIZE pixels."""
    scale = PICTURE_SIZE / max(picture.shape[:2])
    smaller = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(picture_path(name)), smaller, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


# ---- the embeddings
def load_embeddings(model: str) -> dict[str, kicks.embed_shots.Embedding]:
    """{picture name: embedding}; empty if the model has not been asked yet."""
    path = kicks.OUT / f"{model}.npz"
    if not path.is_file():
        return {}
    with np.load(path) as stored:
        return dict(stored)


def embed_missing(model: str, names: list[str]) -> None:
    """Ask for what is not stored, some calls side by side, and store after each round of calls."""
    embeddings = load_embeddings(model)
    missing = [name for name in names if name not in embeddings]
    batches = list(in_groups(missing, PICTURES_PER_REQUEST))
    if len(batches) > MOST_CALLS:
        raise RuntimeError(f"{len(batches)} calls are needed, {MOST_CALLS} are allowed")
    for batches_of_round in in_groups(batches, CALLS_AT_ONCE):
        with ThreadPoolExecutor(CALLS_AT_ONCE) as workers:
            asked = [workers.submit(ask_for_embeddings, model, batch) for batch in batches_of_round]
        for answer in asked:
            embeddings.update(answer.result())
        np.savez(kicks.OUT / f"{model}.npz", **embeddings)
        print(f"{model}: {len(embeddings)} stored, {len(hosted.calls)} hosted calls", flush=True)


def in_groups(items: list, size: int) -> Iterator[list]:
    """The items in their order, `size` at a time."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def ask_for_embeddings(model: str,
                       names: list[str]) -> dict[str, kicks.embed_shots.Embedding]:
    """One hosted request. Raises RuntimeError if the service refuses it.

    The function of this name in embed_shots.py reads its pictures from its own folder.
    """
    pictures = [hosted.image(picture_path(name)) for name in names]
    rows, _ = hosted.run(f"../../experiments/embeddings/failures/{model}", {"image": pictures})
    return {name: np.array(row["embedding"], np.float32)
            for name, row in zip(names, rows, strict=True)}


if __name__ == "__main__":
    main()
