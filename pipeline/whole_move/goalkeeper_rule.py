"""The goalkeeper by a plain rule, without a model: near the mouth of the attacked goal, in a shirt unlike
everybody else's.

One point for standing in the goalmouth, falling to none at FURTHEST metres; one for a shirt as unlike
the others' as TELLS_APART or more. The most points wins. It names nobody if nobody is near enough, or if
two come out about the same. The scorer, who is known, is not asked about. No number here was fitted to a clip: they are the length of the penalty area,
a colour distance that anybody sees, and an eighth of the most points one can have.
"""
from typing import Any

from shared import cv2, np, video
import joints as pose
from following import box_round_joints, shirt_pixels
from goalkeeper_ask import Crowd, Pick, from_goalmouth, place_at_height
from keeper_follow import SHIRT_DOWN
from ptz_track import transfer
from others_who import KNOWN_HIPS_LIMIT
from views import FRAMES_PER_SECOND, distance_to_line, speed_of

FURTHEST = 16.5  # metres from the goalmouth
BEHIND_LINE = 1.0  # metres: whoever stands further than this behind the goal line is staff or a photographer
STANDING_HIPS = 0.92  # metres
TELLS_APART = 40.0  # in CIELAB
CLEARLY_MORE = 0.25  # points
SHIRT_STEP, SHIRT_LOOKS = 0.08, 2  # seconds between the pictures a shirt is looked at in; so many each way
OTHERS_ALIKE = 2  # a man counts as alone in his shirt if at most one other wears one like it


def shirt_in(picture: Any, joints: Any) -> Any:
    """The middle colour of a shirt in CIELAB."""
    colour = np.median(shirt_pixels(picture, joints, SHIRT_DOWN), axis=0)
    return cv2.cvtColor(np.float32(colour[None, None]) / 255, cv2.COLOR_BGR2LAB)[0, 0]


def shirts_of(shot: int, crowd: Crowd, cameras: dict) -> list[Any]:
    """Everybody's shirt, the middle of a few pictures round the instant."""
    step = max(1, round(SHIRT_STEP * FRAMES_PER_SECOND / speed_of(shot)))
    frames = [crowd.frame + look * step for look in range(-SHIRT_LOOKS, SHIRT_LOOKS + 1)]
    pictures = video().grab([frame for frame in frames if frame in cameras])
    seen = [[shirt_in(pictures[crowd.frame], person.joints)] for person in crowd.people]
    for direction in (-1, 1):
        last = [person.joints for person in crowd.people]
        before = crowd.frame
        for look in range(1, SHIRT_LOOKS + 1):
            frame = crowd.frame + direction * look * step
            if frame not in pictures:
                break
            for place, joints in enumerate(last):
                if joints is None:
                    continue
                box = box_round_joints(transfer(cameras[before], cameras[frame], joints))
                try:
                    last[place] = pose.look_vitpose(
                        pictures[frame], [float(corner) for corner in box])["people"][0]["xy"]
                    seen[place].append(shirt_in(pictures[frame], last[place]))
                except (pose.PoseError, IndexError):
                    last[place] = None
            before = frame
    return [np.median(shirts, axis=0) for shirts in seen]


def place_of_scorer(crowd: Crowd, scorer: Any) -> int | None:
    """Which of the people is the scorer. scorer: his hips then, or None."""
    if scorer is None or not crowd.people:
        return None
    misses = [distance_to_line(scorer, person.hips_line) for person in crowd.people]
    nearest = int(np.argmin(misses))
    return nearest if misses[nearest] < KNOWN_HIPS_LIMIT else None


def points_in_view(shot: int, crowd: Crowd, cameras: dict, scorer: Any) -> list[dict]:
    """Everybody near the goalmouth but the scorer with his points, most first."""
    is_scorer = place_of_scorer(crowd, scorer)
    shirts, rows = shirts_of(shot, crowd, cameras), []
    for place, person in enumerate(crowd.people):
        stands = place_at_height(person.hips_line, STANDING_HIPS)
        away = from_goalmouth(stands)
        if place == is_scorer or not away <= FURTHEST or stands[0] < -BEHIND_LINE:  # NaN too
            continue
        unlike = sorted(float(np.linalg.norm(shirts[place] - other))
                        for index, other in enumerate(shirts) if index != place)
        # With fewer others than that, nobody can say what the teams wear.
        shirt = unlike[OTHERS_ALIKE - 1] if len(unlike) > OTHERS_ALIKE else 0.0
        rows.append(dict(
            place=place, from_goalmouth_m=round(away, 1), shirt_unlike=round(shirt),
            points=round(1 - away / FURTHEST + min(1.0, shirt / TELLS_APART), 2),
            number=crowd.near_goal.index(place) + 1 if place in crowd.near_goal else None))
    return sorted(rows, key=lambda row: -row["points"])


def by_rule(crowds: dict[int, Crowd], cameras: dict, scorer: Any) -> tuple[list[Pick], dict]:
    """Whom the rule names in each view, and why; no pick in a view where it abstains."""
    picks, said = [], {}
    for shot, crowd in crowds.items():
        rows = points_in_view(shot, crowd, cameras[shot], scorer)
        if not rows:
            said[shot] = dict(number=None, reason="nobody within %.1f m of the goalmouth" % FURTHEST)
            continue
        first = rows[0]
        said[shot] = dict(number=first["number"], best=rows[:3], reason=None)
        if len(rows) > 1 and first["points"] - rows[1]["points"] < CLEARLY_MORE:
            said[shot].update(number=None, reason="two are about as likely")
            continue
        reason = "%.1f m from the goalmouth, shirt %.0f from the others'" % (
            first["from_goalmouth_m"], first["shirt_unlike"])
        said[shot]["reason"] = reason
        picks.append(Pick(shot, crowd.people[first["place"]], reason))
    return picks, said
