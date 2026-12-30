"""Which picture of one view shows the moment that the other views show at contact.

The contact frame of a view can be some pictures off: then the view shows the kicker in another pose
than the others and agrees with none of them. The body at contact, seen through that view's camera,
is held against his joints in each picture round contact: it fits one picture far better than its
neighbours, and that one is the contact. No pose model is asked and no picture is read.
"""
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Offset = int  # a picture counted from the contact frame of its shot

WIDTH, HEIGHT = 1920, 1080
FIRST_BODY_JOINT, JOINT_COUNT = 5, 17  # shoulders to ankles; the five before are of the face
# Joints 5 to 16 come in pairs, left then right. A view may name arms or legs the other way round.
ARMS_EXCHANGED = [6, 5, 8, 7, 10, 9]
LEGS_EXCHANGED = [12, 11, 14, 13, 16, 15]
ARMS, LEGS = list(range(5, 11)), list(range(11, 17))
FEWEST_JOINTS = 8  # of the 12

FURTHEST = 10  # pictures from the contact frame that was found
SUSPECT_MISS = 8.0  # % of his height: a view that misses the body by more may show another moment
NOT_HIM = 35.0  # % of his height in every picture: another kick, which no other frame mends
MOST_MISS_AFTER = 10.0  # % of his height
MOST_OF_MISS_LEFT = 0.6  # of what it was
MOST_MISS_OF_A_JOINT = 40.0  # % of his height: more counts as this much
FEWEST_VIEWS_OF_BODY = 2  # that a view is held against
MOST_ROUNDS = 2  # after a view has moved, another may stand out
LEAST_GAIN = 3.0  # % of his height, all views added up: less is chance
A_VIEW_OFF = 20.0  # % of his height: what a view that is not used counts as

Body = dict[str, Any]  # of the `body3d` event
ViewInNumbers = dict[str, Any]  # as view-to-numbers gives it
# Asks for the body at contact: takes views as kick3d-body wants them.
SolveBodies = Callable[[list[list[dict[str, Any]]]], list[Body]]


def find_moves(views: list[ViewInNumbers], body: Body, solve: SolveBodies
               ) -> dict[int, Offset]:
    """{shot: by how many pictures its contact should move}, only those that should. A good body
    is left as it is.

    body: at contact, as these views are. solve: gives the bodies of several sets of views at once.
    A view that misses the body is held against the body of the others alone. When it fits that one
    in another picture, the body is worked out with the view moved there, and the move that gives
    the best body stays. Two views that disagree can each be moved to the other: the bodies tell
    which is right, since only one of the moves pleases the rest.
    """
    moves: dict[int, Offset] = {}
    for _ in range(MOST_ROUNDS):
        if body["verdict"] == "good":
            break
        proposed = _propose_moves(views, moves, body, solve)
        if not proposed:
            break
        choices = [{**moves, shot: offset} for shot, offset in proposed.items()]
        bodies = solve([_at_contact(views, choice) for choice in choices])
        best_moves, best_body = min(zip(choices, bodies), key=lambda pair: misfit(pair[1]))
        if misfit(best_body) > misfit(body) - LEAST_GAIN:
            break
        moves, body = best_moves, best_body
    return {shot: offset for shot, offset in moves.items() if offset}


def misfit(body: Body) -> float:
    """How badly the views fit one body: their misses added up, % of his height."""
    if body["verdict"] == "refused":
        return float("inf")
    return sum((row.get("miss_pct") or 0.0) if row["used"] else A_VIEW_OFF
               for row in body["views"])


def _propose_moves(views: list[ViewInNumbers], moves: dict[int, Offset], body: Body,
                   solve: SolveBodies) -> dict[int, Offset]:
    """{shot: where it fits the body of the other views} for the views that miss this body."""
    points = _points(body)
    if points is None:
        return {}
    suspects = []
    for view in views:
        miss = miss_by_offset(points, view)
        at_contact = miss.get(moves.get(view["shot"], 0))
        if at_contact and at_contact >= SUSPECT_MISS and min(miss.values()) < NOT_HIM:
            suspects.append(view)
    if len(views) <= FEWEST_VIEWS_OF_BODY or not suspects:
        return {}
    bodies = solve([_at_contact([view for view in views if view is not suspect], moves)
                    for suspect in suspects])
    proposed = {}
    for suspect, body_of_others in zip(suspects, bodies):
        offset = _best_picture(body_of_others, suspect, moves.get(suspect["shot"], 0))
        if offset is not None:
            proposed[suspect["shot"]] = offset
    return proposed


def _best_picture(body: Body, view: ViewInNumbers, now: Offset) -> Offset | None:
    """The picture of this view that fits the body much better than the one at `now`, or None."""
    points = _points(body)
    if points is None or sum(row["used"] for row in body["views"]) < FEWEST_VIEWS_OF_BODY:
        return None
    miss = miss_by_offset(points, view)
    best = min(miss, key=miss.get)
    has_neighbours = best - 1 in miss and best + 1 in miss
    is_clear = miss[best] <= min(MOST_MISS_AFTER, MOST_OF_MISS_LEFT * miss[now])
    return best if best != now and has_neighbours and is_clear else None


def _points(body: Body) -> NDArray[np.float64] | None:
    """The joints, shape (17, 3), metres; None without enough of them."""
    if not body.get("joints"):
        return None
    points = np.array([[np.nan] * 3 if joint is None else joint for joint in body["joints"]],
                      float)[:JOINT_COUNT]
    found = np.isfinite(points[FIRST_BODY_JOINT:]).all(axis=1).sum()
    return points if found >= FEWEST_JOINTS else None


def _at_contact(views: list[ViewInNumbers], moves: dict[int, Offset]) -> list[dict[str, Any]]:
    """The views as kick3d-body wants them, each at its contact moved by `moves`."""
    rows = []
    for view in views:
        text = str(moves.get(view["shot"], 0))
        rows.append(dict(shot=view["shot"], score=view["score"],
                         camera=unpacked_camera(view["cameras"].get(text) or view["camera"]),
                         people=view["people"].get(text) or []))
    return rows


def unpacked_camera(camera: list[float]) -> dict[str, Any]:
    """The camera as contact-to-camera gives it. camera: 14 numbers, see `seen_by`."""
    return dict(position=camera[:3], rotation=[camera[3:6], camera[6:9], camera[9:12]],
                focal=camera[12], k1=camera[13])


def miss_by_offset(points: NDArray[np.float64], view: ViewInNumbers) -> dict[Offset, float]:
    """{offset: how far his joints there are from the body's, % of his height}, near contact.

    points: the body's joints, shape (17, 3), metres; NaN for one that was not found.
    """
    miss = {}
    for text, people in view["people"].items():
        offset, camera = int(text), view["cameras"].get(text)
        if camera and people and abs(offset) <= FURTHEST:
            seen = seen_by(camera, points)
            miss[offset] = min(miss_of_person(seen, person) for person in people)
    return miss


def seen_by(camera: list[float], points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pixels, shape (17, 2). camera: position 3, rotation by rows 9, focal length, lens bend."""
    position, rotation = np.array(camera[:3]), np.array(camera[3:12]).reshape(3, 3)
    focal, bend = camera[12:14]
    turned = (points - position) @ rotation.T
    flat = turned[:, :2] / turned[:, 2:]
    bent = flat * (1 + bend * (flat**2).sum(axis=1, keepdims=True))
    return bent * focal + [WIDTH / 2, HEIGHT / 2]


def miss_of_person(seen: NDArray[np.float64], person: dict[str, Any]) -> float:
    """How far this person's joints are from where the body's are seen, % of the body's height, in
    the better of the ways to name his arms and legs."""
    drawn = np.array(person["xy"], float)
    known = np.isfinite(seen).all(axis=1)
    known[:FIRST_BODY_JOINT] = False
    height = max(float(np.ptp(seen[known], axis=0).max()), 1.0)
    squares = []
    for joints, exchanged in ((ARMS, ARMS_EXCHANGED), (LEGS, LEGS_EXCHANGED)):
        there = known[joints]
        ways = [np.linalg.norm(drawn[order] - seen[joints], axis=1)[there]
                for order in (joints, exchanged)]
        capped = [np.minimum(100 * way / height, MOST_MISS_OF_A_JOINT)**2 for way in ways]
        squares.append(min(capped, key=np.sum))
    return float(np.sqrt(np.concatenate(squares).mean()))


def moved_box(box: list[float], people: dict[str, list[dict[str, Any]]],
              offset: Offset) -> list[float]:
    """The kicker's box, [left, top, right, bottom] in pixels, moved as far as his joints move from
    the contact picture to this one. people: {offset: people, the kicker first}."""
    if not people.get("0") or not people.get(str(offset)):
        return box
    middle, moved_middle = (np.mean(people[key][0]["xy"], axis=0) for key in ("0", str(offset)))
    return (np.array(box, float) + np.tile(moved_middle - middle, 2)).tolist()


def in_thousandths(box: list[float]) -> list[float]:
    """[top, left, bottom, right] in thousandths of the picture, as kick3d-contact-exact has it."""
    left, top, right, bottom = box
    return [round(1000 * edge / size, 1)
            for edge, size in ((top, HEIGHT), (left, WIDTH), (bottom, HEIGHT), (right, WIDTH))]
