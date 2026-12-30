"""The ball looked for in whole pictures: every EVERY seconds, each picture in six tiles.

Needs only a view's cut and its contact frame, no camera, no clock and no other view, so it can run
as soon as the live run has a view's camera. Every request goes out at once. The detector and the hosted
definition are ball_search.py's; only the crops are larger. Writes tiles_SHOT.json for each view:
{picture: [{"xy", "conf", "wide", "by"}]}, a picture without a ball having an empty list.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import clip  # noqa: F401
from shared import OUT, cv2, np, video
from ask_workflow import ask
from ball_search import LOOKS
from clip import CLIP
from file_io import write_json
from goal_look import middle_and_width
from hosted import image as as_input

EVERY = 0.16  # seconds
TILE_WIDTH, TILE_HEIGHT = 680, 580  # pixels; they overlap by 60 and 80
ACROSS, DOWN = 3, 2
PICTURE_WIDTH, PICTURE_HEIGHT = 1920, 1080
JPEG_QUALITY = 80
PICTURES_IN_REQUEST = 4  # times six tiles
REQUESTS_AT_ONCE = 6  # for each view


def corners() -> list[tuple[int, int]]:
    """The left top corners of the tiles."""
    return [(int(left), int(top))
            for top in np.linspace(0, PICTURE_HEIGHT - TILE_HEIGHT, DOWN)
            for left in np.linspace(0, PICTURE_WIDTH - TILE_WIDTH, ACROSS)]


def frames_of(shot: int) -> list[int]:
    """The pictures looked at, counted from the shot's contact both ways."""
    first, last = CLIP.shot_range[shot]
    stride = max(1, round(EVERY * CLIP.frames_per_second / CLIP.shot_speed.get(shot, 1.0)))
    contact = CLIP.kick_frame[shot]
    return sorted([*range(contact, first - 1, -stride), *range(contact + stride, last + 1, stride)],
                  key=lambda frame: abs(frame - contact))


def ask_about(tiles: list[tuple[int, tuple[int, int], bytes]]) -> list[tuple[int, dict]]:
    """One request. Returns (picture, find) for every ball seen."""
    whole = [0, 0, TILE_WIDTH, TILE_HEIGHT]
    rows = ask(LOOKS, dict(
        image=[as_input(image) for _, _, image in tiles], crop=[whole] * len(tiles),
        sam3_rule=["never"] * len(tiles), corner=[list(corner) for _, corner, _ in tiles],
        place=[{}] * len(tiles)))
    found = []
    for (frame, _, _), row in zip(tiles, rows):
        for find in row["found"]["finds"]:
            middle, width = middle_and_width(find["ring"], (0, 0))
            found.append((frame, dict(xy=np.round(middle, 2).tolist(), conf=find["conf"],
                                      wide=round(float(width), 2), by=find["by"])))
    return found


def tiles_of(picture: Any, frame: int) -> list[tuple[int, tuple[int, int], bytes]]:
    """A picture's tiles as JPEG."""
    made = []
    for left, top in corners():
        crop = picture[top:top + TILE_HEIGHT, left:left + TILE_WIDTH]
        made.append((frame, (left, top), cv2.imencode(
            ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()))
    return made


def look_through(shot: int) -> int:
    """One view. Reads a few pictures at a time and sends them while the next are read."""
    frames, source = frames_of(shot), video()
    seen: dict[int, list] = {frame: [] for frame in frames}
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        waiting = []
        for start in range(0, len(frames), PICTURES_IN_REQUEST):
            pictures = source.grab(frames[start:start + PICTURES_IN_REQUEST])
            tiles = [tile for frame, picture in sorted(pictures.items())
                     for tile in tiles_of(picture, frame)]
            waiting.append(pool.submit(ask_about, tiles))
        for answer in waiting:
            for frame, find in answer.result():
                seen[frame].append(find)
    write_json(OUT / ("tiles_%d.json" % shot), {str(frame): seen[frame] for frame in sorted(seen)})
    return sum(map(bool, seen.values()))


def main() -> None:
    """All views side by side."""
    with ThreadPoolExecutor(len(CLIP.shots)) as pool:
        for shot, count in zip(CLIP.shots, pool.map(look_through, CLIP.shots)):
            print("shot", shot, "something like a ball in", count, "of", len(frames_of(shot)))
