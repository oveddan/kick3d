"""One picture a shot: the frames round the contact that was found, with the ball and the boot drawn,
and the two signs plotted under them. Made from the kept looks, so it is free.

    pipeline/workflow/.venv/bin/python -I -B experiments/contact_by_ball/strips.py \\
        --project FOLDER [--clips FILE] [--out FOLDER] [NAME:SHOT ...]
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pipeline/workflows_run")]
import contact_by_ball_looks as looks  # noqa: E402
from contact_by_ball import Contact, contact_from_looks  # noqa: E402
from stored_shots import Shot, read_run  # noqa: E402

TILE = 300  # pixels
ACROSS, BEFORE = 7, 7  # tiles in a row; pictures shown before the contact
TILES = 14
PLOT_HEIGHT, PLOT_BEFORE, PLOT_AFTER = 300, 45, 30  # pixels; pictures
MARGIN = 60
CROP_IN_BALLS = 16  # the side of a tile, at least
CROP_IN_HEIGHTS = 1.1  # and in heights of the kicker
# Blue-green-red. The same color in the pictures and in the plot.
BALL, BOOT, CHOSEN, INK, PALE = (0, 140, 255), (200, 120, 0), (40, 160, 40), (40, 40, 40), (215,) * 3
FONT = cv2.FONT_HERSHEY_SIMPLEX


def strip(film: Any, contact: Contact, title: str, by_model: int | None, middle: int) -> Any:
    """The picture for one shot. middle: the frame shown in the middle if no contact was found."""
    evidence = contact.evidence
    if evidence is None:
        return None
    center = middle if contact.frame is None else contact.frame
    frames = [frame for frame in range(center - BEFORE, center - BEFORE + TILES)
              if evidence.frames[0] <= frame <= evidence.frames[-1]]
    pictures = looks.read_pictures(film, frames)
    tiles = [tile_of(pictures[frame], frame, contact, by_model) for frame in frames]
    tiles += [np.full((TILE, TILE, 3), 255, np.uint8)] * (TILES - len(tiles))
    rows = [np.hstack(tiles[start:start + ACROSS]) for start in range(0, TILES, ACROSS)]
    width = rows[0].shape[1]
    head = np.full((40, width, 3), 255, np.uint8)
    cv2.putText(head, title, (10, 27), FONT, 0.65, INK, 1, cv2.LINE_AA)
    return np.vstack([head, *rows, plot(contact, center, by_model, width)])


def in_words(contact: Contact) -> str:
    """The answer in one line."""
    if contact.frame is None:
        return "%s, %s" % (contact.verdict, contact.why)
    return "%s at %d (%d to %d)%s" % (contact.verdict, contact.frame, contact.first, contact.last,
                                      ", " + contact.why if contact.why else "")


def tile_of(picture: Any, frame: int, contact: Contact, by_model: int | None) -> Any:
    """One picture cut round the boot, the ball ringed and the boot drawn from ankle to toe."""
    evidence = contact.evidence
    at = int(np.flatnonzero(evidence.frames == frame)[0])
    foot = 0 if contact.foot == "left" else 1
    points = np.concatenate([evidence.ankles[:, foot], evidence.ankles[:, 1 - foot]])
    near = evidence.ankles[max(at - 3, 0):at + 4].reshape(-1, 2)
    near = near[~np.isnan(near).any(axis=1)]
    known = points[~np.isnan(points).any(axis=1)]
    middle = np.median(near if len(near) else known, axis=0) if len(known) else np.array(
        picture.shape[1::-1]) / 2
    half = max(CROP_IN_BALLS / 2 * evidence.ball_width, 40)
    left, top = (int(edge) for edge in middle - half)
    size = int(2 * half)
    padded = cv2.copyMakeBorder(picture, size, size, size, size, cv2.BORDER_CONSTANT)
    part = padded[top + size:top + 2 * size, left + size:left + 2 * size]
    if part.shape[0] != size or part.shape[1] != size:
        return np.full((TILE, TILE, 3), 200, np.uint8)
    tile = cv2.resize(part, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    scale = TILE / size

    def place(point: Any) -> tuple[int, int]:
        return tuple(int(value) for value in np.round((np.asarray(point) - [left, top]) * scale))

    if not np.isnan(evidence.ball[at]).any():
        cv2.circle(tile, place(evidence.ball[at]), int(0.75 * evidence.ball_width * scale), BALL, 1,
                   cv2.LINE_AA)
    ankle, toe = evidence.ankles[at, foot], evidence.toes[at, foot]
    if not np.isnan(ankle).any():
        cv2.circle(tile, place(ankle), 3, BOOT, -1, cv2.LINE_AA)
        if not np.isnan(toe).any():
            cv2.line(tile, place(ankle), place(toe), BOOT, 1, cv2.LINE_AA)
    label = str(frame) + (" model" if frame == by_model else "")
    cv2.putText(tile, label, (8, 22), FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (8, 22), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    edge = CHOSEN if frame == contact.frame else PALE
    cv2.rectangle(tile, (1, 1), (TILE - 2, TILE - 2), edge, 5 if frame == contact.frame else 1)
    return tile


def plot(contact: Contact, center: int, by_model: int | None, width: int) -> Any:
    """Distance from boot to ball, and the ball's speed, over the pictures round the contact."""
    evidence = contact.evidence
    image = np.full((PLOT_HEIGHT, width, 3), 255, np.uint8)
    foot = 0 if contact.foot == "left" else 1
    first, last = center - PLOT_BEFORE, center + PLOT_AFTER
    left, right, top, bottom = MARGIN, width - MARGIN, 30, PLOT_HEIGHT - 35

    def across(frame: float) -> int:
        return int(left + (frame - first) / (last - first) * (right - left))

    if contact.first is not None:
        image[top:bottom, across(contact.first):max(across(contact.last), across(contact.first) + 2)
              ] = (225, 240, 225)
        cv2.line(image, (across(contact.frame), top), (across(contact.frame), bottom), CHOSEN, 2)
    if by_model is not None and first <= by_model <= last:
        cv2.line(image, (across(by_model), bottom - 12), (across(by_model), bottom), INK, 2)
        cv2.putText(image, "model", (across(by_model) + 4, bottom - 4), FONT, 0.4, INK, 1,
                    cv2.LINE_AA)
    for frame in range(first - first % 5 + 5, last + 1, 5):
        cv2.line(image, (across(frame), bottom), (across(frame), bottom + 4), INK, 1)
        cv2.putText(image, str(frame), (across(frame) - 18, bottom + 20), FONT, 0.42, INK, 1,
                    cv2.LINE_AA)
    cv2.line(image, (left, bottom), (right, bottom), INK, 1)
    shown = (evidence.frames >= first) & (evidence.frames <= last)
    for values, most, color, name, at in (
            (evidence.distance[:, foot], 8.0, BOOT, "distance from boot to ball, in balls (0 to 8)", left),
            (evidence.speed, None, BALL, "speed of the ball, in balls a picture", left + 430)):
        known = shown & ~np.isnan(values)
        highest = most or max(float(np.percentile(values[known], 97)), 0.5) if known.any() else 1.0
        cv2.putText(image, name + ("" if most else " (0 to %.1f)" % highest), (at, 20), FONT, 0.5,
                    color, 1, cv2.LINE_AA)
        before = None
        for frame, value in zip(evidence.frames[known], values[known]):
            point = (across(frame), int(bottom - min(value / highest, 1.0) * (bottom - top)))
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)
            if before is not None and frame - before[0] == 1:
                cv2.line(image, before[1], point, color, 1, cv2.LINE_AA)
            before = frame, point
    return image


def main() -> None:
    """A strip for each shot named, or for all that were looked at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--clips", type=Path, default=HERE / "clips.json")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("shots", nargs="*", help="like 7fq5-PfVlCg:9, the shot counted from 0")
    chosen = parser.parse_args()
    (chosen.out / "strips").mkdir(parents=True, exist_ok=True)
    drawn = 0
    for clip in json.loads(chosen.clips.read_text()):
        video, frames_per_second, shots = read_run(
            chosen.project / "app/explorer/runs" / clip["run"])
        film = None
        for shot in shots:
            name = "%s:%d" % (clip["truth"], shot.number)
            file = chosen.out / "looks" / ("%s_%d_%d.json" % (clip["truth"], shot.number, shot.rough))
            if (chosen.shots and name not in chosen.shots) or not file.exists():
                continue
            film = film or looks.open_film(chosen.project / video)
            contact = contact_from_looks(json.loads(file.read_text()), frames_per_second, shot.rough)
            title = "%s, shot %d of the page: %s" % (
                clip["name"], shot.number + 1, in_words(contact))
            made = strip(film, contact, title, shot.by_model, shot.rough)
            if made is not None:
                picture = chosen.out / "strips" / ("%s_%d.jpg" % (clip["truth"], shot.number))
                cv2.imwrite(str(picture), made, [cv2.IMWRITE_JPEG_QUALITY, 88])
                print(picture)
                drawn += 1
    if not drawn:
        raise SystemExit("Nothing to draw: no kept detections in %s for what was asked" % (
            chosen.out / "looks"))


if __name__ == "__main__":
    main()
