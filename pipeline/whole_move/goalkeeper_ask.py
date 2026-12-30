"""Everybody round the attacked goal in each view, and whom kick3d-who-goalkeeper names among them.

The people are found like the passer's (RF-DETR's stock pose model, paid, and the ViTPose service here),
but in the whole picture: the shirts of those further away say what the two teams wear. Only those near
the goal get a number. goalkeeper_rule.py chooses from the same people without a model.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import clip
from shared import OUT, cv2, np, video
import others_who
from ask_workflow import PAID, ask
from numbered_people import numbered_picture
from others_who import Seams, find_boxes, is_same_person, look_at_person
from people_finder import PeopleFinder
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH
from views import SHOTS, SightLine, nearest_frame, pixels_per_metre, place_and_miss

sys.path.append(str(clip.ROOT / "workflows_hosted"))
import hosted  # noqa: E402

DEFINITION = "workflows_hosted/who_goalkeeper/kick3d-who-goalkeeper"
MOST_FINDER_CALLS = 60  # in one run
MOST_NUMBERED = 18  # in one picture: two rows of crops
JPEG_QUALITY = 92
LIMIT_REACHED = ("HTTP 429", "HTTP 402")  # Roboflow's: too many requests or usage limit; not enough credits
NOT_ASKED = "NOT ASKED: Roboflow refused, the workspace's limit or credits were used up"

# ---- The tiles in which people are looked for: shares of the picture's width and height.
NEAR_TILES = [(0.0, 0.0, 0.55, 1.0), (0.45, 0.0, 1.0, 1.0)]
FAR_TILES = [(left, top, left + 0.4, top + 0.6) for top in (0.0, 0.4) for left in (0.0, 0.3, 0.6)]
# Pixels a metre at the goal. The model looks at a crop made small: a man under about 150 pixels is often
# missed in half a picture (Serie A's wide view: the goalkeeper himself).
FAR_BELOW = 80
CUT_EDGE = 3  # pixels
MIDDLE_OF_GOAL = np.array([0.0, 0.0, 1.0])

# ---- Who is on the pitch, metres. Hips can be this high, from lying to jumping.
HIPS_HEIGHTS = (0.15, 0.5, 0.92, 1.4)
PITCH_LENGTH, PITCH_HALF_WIDTH = 105.0, 34.0
BEHIND_GOAL, BESIDE_PITCH = 3.0, 1.0  # the net's depth; and over the touch line
SMALLEST_BODY, LARGEST_BODY = 0.4, 2.7  # the longer side of the box round his joints
HALF_GOAL = 3.66
NEAR_GOALMOUTH = 20.0  # metres: who may be further from it at every height has no number

SAME_MAN = 1.5  # metres: the views' places for him must be this near the one where their lines meet
LOWEST_HIPS, HIGHEST_HIPS = 0.0, 2.2  # metres; a goalkeeper dives and jumps


class Pick(NamedTuple):
    """The man that one view gives."""

    shot: int
    person: others_who.Person
    reason: str


class Crowd(NamedTuple):
    """Everybody in one view at one instant."""

    frame: int
    people: list[others_who.Person]  # all on the pitch
    near_goal: list[int]  # places in that list; number 1 in the picture is the first


def tiles(metre: float) -> list[tuple[list[int], Seams]]:
    """The crops people are looked for in; more of them where people are small."""
    made = []
    for left, top, right, bottom in (NEAR_TILES if metre >= FAR_BELOW else FAR_TILES):
        crop = [round(left * PICTURE_WIDTH), round(top * PICTURE_HEIGHT),
                round(right * PICTURE_WIDTH), round(bottom * PICTURE_HEIGHT)]
        made.append((crop, Seams(left=left > 0, right=right < 0.999)))
    return made


def is_cut_across(box: Any, crop: list[int]) -> bool:
    """Whether a box ends at a tile's upper or lower edge that is not the picture's."""
    _, top, _, bottom = crop
    return bool((top > 0 and box[1] < top + CUT_EDGE)
                or (bottom < PICTURE_HEIGHT and box[3] > bottom - CUT_EDGE))


def place_at_height(line: SightLine, height: float) -> Any:
    """Where a line of sight is at a height above the grass; NaN if it never is."""
    if abs(line.direction[2]) < 1e-6 or (height - line.start[2]) / line.direction[2] <= 0:
        return np.full(3, np.nan)
    return line.start + line.direction * (height - line.start[2]) / line.direction[2]


def from_goalmouth(place: Any) -> float:
    """Metres on the ground from the mouth of the attacked goal, between its posts."""
    return float(np.hypot(place[0], max(0.0, abs(place[1]) - HALF_GOAL)))


def places_on_pitch(person: others_who.Person, camera: Any) -> list[Any]:
    """Where he can be: his line of sight at the heights hips can have, if on the pitch and a man's size."""
    size = float(np.ptp(person.joints[5:], 0).max())
    return [place for height in HIPS_HEIGHTS
            if np.isfinite(place := place_at_height(person.hips_line, height)).all()
            and -BEHIND_GOAL < place[0] < PITCH_LENGTH + BEHIND_GOAL
            and abs(place[1]) < PITCH_HALF_WIDTH + BESIDE_PITCH
            and SMALLEST_BODY < size / pixels_per_metre(camera, place) < LARGEST_BODY]


def everybody(picture: Any, camera: Any, finder: PeopleFinder, frame: int) -> Crowd:
    """Everybody on the pitch in one picture, from left to right."""
    in_front = camera.depth(MIDDLE_OF_GOAL[None])[0] > 0
    metre = pixels_per_metre(camera, MIDDLE_OF_GOAL) if in_front else FAR_BELOW
    found = []
    for crop, seams in tiles(metre):
        found += [(sure, box) for sure, box in find_boxes(finder, picture, np.array(crop), seams, None)
                  if not is_cut_across(box, crop)]
    boxes: list[Any] = []
    for _, box in sorted(found, key=lambda each: -each[0]):
        if not any(is_same_person(box, other) for other in boxes):
            boxes.append(box)
    with ThreadPoolExecutor(8) as pool:
        looked = pool.map(lambda box: look_at_person(picture, camera, box), boxes)
    people, distances = [], []
    for person in sorted((each for each in looked if each), key=lambda person: person.box[0]):
        if places := places_on_pitch(person, camera):
            people.append(person)
            distances.append(min(map(from_goalmouth, places)))
    nearest = [place for place in np.argsort(distances) if distances[place] <= NEAR_GOALMOUTH]
    return Crowd(frame, people, sorted(int(place) for place in nearest[:MOST_NUMBERED]))


def crowds_at(seconds: float, cameras: dict, finder: PeopleFinder) -> dict[int, Crowd]:
    """{shot: everybody in it at one instant}, for the views that have a picture then."""
    source, crowds = video(), {}
    for shot in SHOTS:
        frame = nearest_frame(shot, seconds)
        if frame in cameras[shot]:
            crowds[shot] = everybody(source.grab([frame])[frame], cameras[shot][frame], finder, frame)
    return crowds


def note_paid(finder: PeopleFinder) -> None:
    """Writes the calls to the people finder where the paid requests are counted."""
    with open(PAID, "a") as file:
        file.write('{"definition": "rfdetr stock pose, direct", "seconds": 0}\n' * finder.paid_calls)


def ask_gemini(seconds: float, crowds: dict[int, Crowd]) -> tuple[list[Pick], dict]:
    """Whom the model names in each view, one question a view, all in one request; and what it said."""
    source, pictures, picks, said = video(), {}, [], {}
    for shot, crowd in crowds.items():
        if not crowd.near_goal:
            said[shot] = dict(people=0, number=None, reason="nobody was found near the goal")
            continue
        boxes = {number: crowd.people[place].box for number, place in enumerate(crowd.near_goal, 1)}
        pictures[shot] = numbered_picture(source.grab([crowd.frame])[crowd.frame], boxes)
        cv2.imwrite(str(OUT / ("asked_%d_%.1f.jpg" % (shot, seconds))), pictures[shot])
    if not pictures:
        return picks, said
    quality = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    encoded = [cv2.imencode(".jpg", picture, quality)[1].tobytes() for picture in pictures.values()]
    try:
        rows = ask(DEFINITION, dict(picture=[hosted.image(jpeg) for jpeg in encoded],
                                    people=[len(crowds[shot].near_goal) for shot in pictures]))
    except RuntimeError as error:
        if not any(limit in str(error) for limit in LIMIT_REACHED):
            raise
        print(error, flush=True)
        return picks, {shot: dict(people=len(crowds[shot].near_goal), number=None, reason=NOT_ASKED)
                       for shot in crowds}
    for shot, row in zip(pictures, rows):
        crowd = crowds[shot]
        said[shot] = dict(people=len(crowd.near_goal), **row)
        if row["number"] is not None:
            person = crowd.people[crowd.near_goal[row["number"] - 1]]
            picks.append(Pick(shot, person, row["reason"]))
    return picks, said


def same_man(picks: list[Pick]) -> tuple[Any, dict[int, float], bool]:
    """Where the views' lines to his hips meet, how far each view alone puts him from there, and
    whether that is one man. A view alone puts him where its line is at the height they meet at."""
    hips, _ = place_and_miss([pick.person.hips_line for pick in picks])
    apart = {pick.shot: float(np.nan_to_num(np.linalg.norm(
        place_at_height(pick.person.hips_line, hips[2]) - hips), nan=np.inf)) for pick in picks}
    return hips, apart, bool(
        max(apart.values()) <= SAME_MAN and LOWEST_HIPS <= hips[2] <= HIGHEST_HIPS)
