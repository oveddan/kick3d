"""The toes of a finished k3d- file against the pictures: numbers for each view, and sheets.

Run by app/scene_format/add_toes.py, with the clip in the environment; the file's name is the argument.
The body and toes are put through the file's own cameras, as the page does. Prints JSON:
{shot: the distance of the drawn toes, and for comparison of the ankles, from the found ones}.
Sheets go to out_toes/CLIP/check/: one a player, and one of the kicking foot around the shot.
"""
import json
import sys
from pathlib import Path
from typing import NamedTuple

from shared import HERE, cv2, np, video

# Last in line: other folders have files with the same names as some of app/scene_format/.
sys.path.append(str(HERE.parents[1] / "app/scene_format"))
import compared  # noqa: E402
import drawn  # noqa: E402
from fields import JOINT_NAMES  # noqa: E402
from sources import SOURCE_BY_NAME  # noqa: E402

from file_io import read_json  # noqa: E402
from scene_types import (  # noqa: E402
    ANKLES, ColourImage, FrameIndex, JsonDict, PixelPoints, PixelPoint, Points3D, Seconds)
from toes import FOLDER, SIDES, spread  # noqa: E402

SHEETS = FOLDER / "check"
# A body of a sheet is the 17 joints, then the left and the right toe.
LEFT_TOE, RIGHT_TOE = len(JOINT_NAMES), len(JOINT_NAMES) + 1
TOES = [LEFT_TOE, RIGHT_TOE]
# (from, to) in a body: shoulders, trunk, arms, legs.
LIMBS = [
    (5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15),
    (12, 14), (14, 16)]
# Blue, green, red: the page has no fixed colours for sides, so these are this file's own.
SIDE_COLOURS = {"left": (255, 200, 0), "right": (80, 80, 255)}  # light blue, light red
BODY_COLOUR = (200, 255, 200)
LABEL_COLOUR = (0, 255, 255)

CELL = 300  # pixels, width and height of one crop on a sheet
INSTANTS_ON_SHEET = 7  # spread over a player's time
# Seconds from the shot, in the sheet of the kicking foot.
AROUND_SHOT = (-0.10, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08)
BODY_MARGIN = 1.25  # side of a crop, in heights of the drawn body
FOOT_CROP_METRES = 1.1  # side of a crop of the kicking foot


class Moment(NamedTuple):
    """One picture of a view, with what is drawn on it."""

    shot: int
    frame: FrameIndex
    time: Seconds
    body: PixelPoints  # shape (19, 2), pixels; NaN where a place is not known
    pixels_per_metre: float


def main() -> None:
    """Draws the sheets and prints the numbers."""
    scene = read_json(SOURCE_BY_NAME[sys.argv[1]].file)
    seen = read_json(FOLDER / "toes_seen.json")
    SHEETS.mkdir(exist_ok=True)
    print(json.dumps({view["shot"]: compare_view(scene, view, seen) for view in scene["views"]}))
    source = video()
    for player in scene["players"]:
        draw_player(scene, player, seen, source)
        if player["kicking_foot"]:
            draw_kicking_foot(scene, player, seen, source)


# ---- The numbers

def compare_view(scene: JsonDict, view: JsonDict, seen: JsonDict) -> JsonDict:
    """How far toes and ankles are drawn from where they were found in one view, in pixels."""
    distances = [
        pair for player in scene["players"]
        for moment in moments_of(scene, view, player)
        if (found := found_in(seen, player, moment)) is not None
        for pair in distances_of_feet(moment, found)
    ]
    toes = [toe for _, toe, _ in distances]
    return dict(
        toes=len(toes),
        toe_px=spread(toes),
        ankle_px=spread([ankle for ankle, _, _ in distances]),
        toe_cm=spread([toe * centimetres for _, toe, centimetres in distances]),
    )


def distances_of_feet(moment: Moment, found: JsonDict) -> list[tuple[float, float, float]]:
    """(ankle's distance, toe's distance, centimetres a pixel) of each foot with both toes known.

    The picture may name left and right the other way round: its ankles say which foot is which.
    """
    ankles, toes = feet_as_drawn(moment, found)
    centimetres = 100 / moment.pixels_per_metre
    return [
        (distance(moment.body[ankle], ankles[side]), distance(moment.body[toe], toes[side]),
         centimetres)
        for side, (ankle, toe) in enumerate(zip(ANKLES, TOES))
        if not np.isnan([moment.body[toe], toes[side], moment.body[ankle]]).any()
    ]


def feet_as_drawn(moment: Moment, found: JsonDict) -> tuple[PixelPoints, PixelPoints]:
    """The ankles and toes found in a picture, with left and right as the 3D body has them."""
    ankles = np.array(found["ankles"], float)
    toes = np.array([[np.nan] * 2 if toe is None else toe for toe in found["toes"]], float)
    drawn = moment.body[ANKLES]
    as_named = np.nansum(np.linalg.norm(drawn - ankles, axis=1))
    exchanged = np.nansum(np.linalg.norm(drawn - ankles[::-1], axis=1))
    return (ankles, toes) if as_named <= exchanged else (ankles[::-1], toes[::-1])


def distance(pixel: PixelPoint, other: PixelPoint) -> float:
    """How far two pixels are apart."""
    return float(np.linalg.norm(pixel - other))


def found_in(seen: JsonDict, player: JsonDict, moment: Moment) -> JsonDict | None:
    """What was found of a player's feet in a picture, or None."""
    return seen[player["role"]].get(str(moment.shot), {}).get(str(moment.frame))


# ---- What is drawn where

def moments_of(scene: JsonDict, view: JsonDict, player: JsonDict) -> list[Moment]:
    """Every picture of a view at whose time the player has a body."""
    bodies = np.array([body_with_toes(player, instant) for instant in range(len(player["times"]))])
    size = np.array([scene["video"]["width"], scene["video"]["height"]])
    moments = []
    for time, frame, camera in compared.shown_moments(view):
        instants = drawn.moment_of_player(player["times"], time)
        if instants is not None:
            body = drawn.places_at(bodies, instants)
            scale = pixels_per_metre(camera, body)
            moments.append(Moment(
                view["shot"], int(frame), time, drawn.project(camera, body, size), scale))
    return moments


def body_with_toes(player: JsonDict, instant: int) -> Points3D:
    """The 17 joints and both toes at an instant, NaN where not known."""
    toes = player["toes"] or {side: [None] * len(player["times"]) for side in SIDES}
    places = [*player["joints"][instant], *(toes[side][instant] for side in SIDES)]
    return np.array([[np.nan] * 3 if place is None else place for place in places], float)


def pixels_per_metre(camera: list[float], body: Points3D) -> float:
    """How large a metre is in the picture at the distance of the body."""
    position, rotation, focal, _ = drawn.unpack_camera(camera)
    return float(focal / np.nanmean((body - position) @ rotation[2]))


# ---- The sheets: a row an instant, a column a view

def draw_player(scene: JsonDict, player: JsonDict, seen: JsonDict, source: object) -> None:
    """The whole body of a player at instants spread over his time."""
    times = np.linspace(player["times"][0], player["times"][-1], INSTANTS_ON_SHEET + 2)[1:-1]
    rows = [moments_near(scene, player, time) for time in times]
    draw_sheet(rows, player, seen, source, SHEETS / f"{player['id']}.jpg", None)


def draw_kicking_foot(scene: JsonDict, player: JsonDict, seen: JsonDict, source: object) -> None:
    """Both feet, close up around the kicking one, at instants around the shot."""
    rows = [moments_near(scene, player, time) for time in AROUND_SHOT]
    foot = ANKLES[SIDES.index(player["kicking_foot"])]
    draw_sheet(rows, player, seen, source, SHEETS / f"{player['id']}-kick.jpg", foot)


def moments_near(scene: JsonDict, player: JsonDict, time: Seconds) -> list[Moment | None]:
    """For each view its picture nearest to a time, or None if he has no body then."""
    longest_wait = 1 / scene["video"]["fps"]
    nearest = []
    for view in scene["views"]:
        moments = [
            moment for moment in moments_of(scene, view, player)
            if abs(moment.time - time) <= longest_wait]
        nearest.append(min(moments, key=lambda moment: abs(moment.time - time), default=None))
    return nearest


def draw_sheet(
        rows: list[list[Moment | None]], player: JsonDict, seen: JsonDict, source: object,
        file: Path, close_up_of: int | None) -> None:
    """Writes one sheet. close_up_of: the joint to look at closely; None for the whole body.

    source: the video reader of pipeline/live/video.py, which has no types.
    """
    moments = [moment for row in rows for moment in row if moment is not None]
    pictures = source.grab([moment.frame for moment in moments])
    drawn = [
        np.hstack([
            np.zeros((CELL, CELL, 3), np.uint8) if moment is None else draw_cell(
                pictures[moment.frame], moment, found_in(seen, player, moment), close_up_of)
            for moment in row])
        for row in rows]
    cv2.imwrite(str(file), np.vstack(drawn))


def draw_cell(
        picture: ColourImage, moment: Moment, found: JsonDict | None,
        close_up_of: int | None) -> ColourImage:
    """One crop: the body and toes from 3D as lines, the toes found in the picture as rings."""
    middle, side = window_round(moment, close_up_of)
    scale = CELL / side
    into_cell = np.array([[scale, 0, CELL / 2 - scale * middle[0]],
                          [0, scale, CELL / 2 - scale * middle[1]]])
    cell = cv2.warpAffine(picture, into_cell, (CELL, CELL), flags=cv2.INTER_CUBIC)
    body = (moment.body - middle) * scale + CELL / 2
    draw_body(cell, body)
    if found is not None:
        _, toes = feet_as_drawn(moment, found)
        draw_rings(cell, (toes - middle) * scale + CELL / 2)
    cv2.putText(cell, f"shot {moment.shot}  {moment.time:+.2f} s", (5, 16), 0, 0.5,
                LABEL_COLOUR, 1, cv2.LINE_AA)
    return cell


def window_round(moment: Moment, close_up_of: int | None) -> tuple[PixelPoint, float]:
    """The middle and side, in pixels of the picture, of what a crop shows."""
    if close_up_of is not None and not np.isnan(moment.body[close_up_of, 0]):
        return moment.body[close_up_of], FOOT_CROP_METRES * moment.pixels_per_metre
    lowest, highest = np.nanmin(moment.body, axis=0), np.nanmax(moment.body, axis=0)
    return (lowest + highest) / 2, BODY_MARGIN * float(max(highest - lowest))


def draw_body(cell: ColourImage, body: PixelPoints) -> None:
    """The limbs thin, and the feet in the colour of their side with a dot on the toe."""
    for start, end in LIMBS:
        draw_line(cell, body[start], body[end], BODY_COLOUR)
    for side, ankle, toe in zip(SIDES, ANKLES, TOES):
        draw_line(cell, body[ankle], body[toe], SIDE_COLOURS[side])
        if not np.isnan(body[toe, 0]):
            cv2.circle(cell, whole(body[toe]), 3, SIDE_COLOURS[side], -1, cv2.LINE_AA)


def draw_line(
        cell: ColourImage, start: PixelPoint, end: PixelPoint,
        colour: tuple[int, int, int]) -> None:
    """A line, if both ends are known."""
    if not np.isnan([start, end]).any():
        cv2.line(cell, whole(start), whole(end), colour, 1, cv2.LINE_AA)


def draw_rings(cell: ColourImage, toes: PixelPoints) -> None:
    """A ring round each toe that was found in the picture itself."""
    for side, toe in zip(SIDES, toes):
        if not np.isnan(toe[0]):
            cv2.circle(cell, whole(toe), 7, SIDE_COLOURS[side], 1, cv2.LINE_AA)


def whole(pixel: PixelPoint) -> tuple[int, int]:
    """A pixel in whole numbers, as cv2 wants it."""
    return int(round(float(pixel[0]))), int(round(float(pixel[1])))


if __name__ == "__main__":
    main()
