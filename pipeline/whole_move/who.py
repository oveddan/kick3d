"""Step 6: who made each touch before the shot, and so who passed the ball.

The touches are gone through backwards from the shot. The person with a joint nearest the ball is
the toucher (a header counts, so any joint, not only ankles). The first one who is not the scorer
is the passer. The live run's scorer is known by his own hips, followed back in scorer.py.

People are found with RF-DETR's stock pose model through the key helper (paid) and their joints
with the ViTPose service on this machine, both as in pipeline/passer/back_touch.py. Writes who.json, and the
pass, the passer's boxes and the two players into state.json.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Any

import clip
from shared import OUT, np, video
from ask_workflow import PAID
from back_touch import match_people, people_near_ball
from clip import CLIP
from file_io import read_json, read_pickle, write_json
from people_finder import PeopleFinder
from tell import HOSTED_MODEL, tell
from verdicts import read, say
from views import (
    SHOTS, distance_to_line, exact_frame, hips_line, load_cameras, nearest_point_to_lines, place_and_miss)

SAME_PERSON = 0.6  # metres between hips
FARTHEST_TOUCH = 0.9  # metres from the nearest joint to the ball: further is nobody's touch
LATEST_TOUCH = -0.2  # seconds: touches nearer the shot than this are the shot itself
JOINT_AGREES = 0.35  # metres: with two views, a joint whose lines miss by more is not placed
ALL_AGREE = 0.15  # metres: with more, all of them place a joint if none misses by more than this,
TWO_AGREE = 0.1  # and otherwise every two whose lines come this near each other
MOST_FINDER_CALLS = 60
ALREADY_PLAYED = 8.0  # m/s: a ball this fast where its track begins is on its way from somebody
POINTS_AT_START = 8
MILES_AN_HOUR = 2.23694  # in a metre a second: reasons are shown on the page, which has speeds in mph
SURE_TOUCH = 0.4  # metres: a nearest joint further off than this leaves the toucher unsure
SURE_TOUCH_ALONE, NOBODY_ELSE = 0.5, 1.0  # the same if everybody else is further off than the second
CLEARLY_NEARER = 0.2  # metres by which the toucher must be nearer the ball than the next person


def scorer_hips(cameras: dict, poses: dict, seconds: float) -> Any:
    """His hips from the views that have him then; None with fewer than two."""
    lines = [line for shot in SHOTS if (line := hips_line(
        cameras[shot], poses[shot], exact_frame(shot, seconds))) is not None]
    return nearest_point_to_lines(lines) if len(lines) >= 2 else None


def is_scorer(hips: Any, cameras: dict, poses: dict, seconds: float) -> bool | None:
    """Whether hips in 3D are the scorer's. With one view: whether its line of sight passes by.

    None if no view has him then.
    """
    known = scorer_hips(cameras, poses, seconds)
    if known is not None:
        return bool(np.linalg.norm(known - hips) < SAME_PERSON)
    for shot in SHOTS:
        line = hips_line(cameras[shot], poses[shot], exact_frame(shot, seconds))
        if line is not None:
            return distance_to_line(hips, line) < SAME_PERSON
    return None


def nearest_joint(members: dict, ball: Any) -> float:
    """Metres from the ball to the nearest joint that the views agree on.

    One view often names the legs the wrong way round just when a foot meets the ball. A joint that
    all views together do not place is placed by any two that do.
    """
    distances = []
    for joint in range(17):
        lines = [person.line_to(joint) for person in members.values()]
        place, miss = place_and_miss(lines)
        if miss <= ALL_AGREE:
            distances.append(float(np.linalg.norm(place - ball)))
            continue
        for pair in combinations(lines, 2):
            place, miss = place_and_miss(list(pair))
            if miss <= (TWO_AGREE if len(lines) > 2 else JOINT_AGREES):
                distances.append(float(np.linalg.norm(place - ball)))
    return min(distances, default=np.inf)


def who_at(touch: dict, ball: Any, tools: tuple, pool: ThreadPoolExecutor) -> list[dict]:
    """Everybody whom two views show near the ball at a touch, nearest first."""
    source, cameras, poses, finder = tools
    seconds = touch["t"]

    def look(shot: int) -> Any:
        return people_near_ball(
            source, cameras[shot], finder, exact_frame(shot, seconds), ball)

    people = {shot: found for shot, found in zip(SHOTS, pool.map(look, SHOTS)) if found}
    listed = []
    for match in match_people(people):
        members = {shot: people[shot][place] for shot, place in match.group.items()}
        listed.append(dict(
            nearest_joint_m=round(nearest_joint(members, ball), 2),
            hips=np.round(match.hips, 2).tolist(),
            is_scorer=is_scorer(match.hips, cameras, poses, seconds),
            boxes={str(shot): [int(round(exact_frame(shot, seconds))), np.round(person.box).tolist()]
                   for shot, person in members.items()}))
    return sorted(listed, key=lambda person: person["nearest_joint_m"])


def speed_at_start(points: list[dict]) -> float:
    """The ball's speed where its track begins, m/s; 0 without a track."""
    first = points[:POINTS_AT_START]
    if len(first) < POINTS_AT_START:
        return 0.0
    velocity = np.polyfit([point["t"] for point in first], [point["xyz"] for point in first], 1)[0]
    return float(np.linalg.norm(velocity))


def why_unsure(people: list[dict]) -> str | None:
    """Why the nearest person may not be the one who touched the ball; None if he is."""
    distances = [person["nearest_joint_m"] for person in people]
    if len(people) > 1 and distances[1] - distances[0] < CLEARLY_NEARER:
        return "two people are about as near the ball (%.2f and %.2f m)" % tuple(distances[:2])
    alone = all(distance > NOBODY_ELSE for distance in distances[1:])
    if distances[0] > (SURE_TOUCH_ALONE if alone else SURE_TOUCH):
        return "the nearest person is %.2f m from the ball" % distances[0]
    if people[0]["is_scorer"] is None:
        return "no view has the scorer then, so it may have been him"
    return None


def say_who(seen: list[dict], passed: dict | None, answer: dict) -> None:
    """The verdict on the passer, and which touches nobody was near enough to have made."""
    speed, first = speed_at_start(answer["ball"]), min(
        [point["t"] for point in answer["ball"]], default=0.0)
    unsure = next((row for row in seen if row["by"] == "unsure"), None)
    if unsure:
        say("passer", "refused", "at %.2f s the ball is touched, but %s" % (unsure["t"], unsure["why"]))
    elif passed is None and speed > ALREADY_PLAYED:
        say("passer", "refused", "the ball already moves at %.0f mph where its track begins, at %.2f s: "
            "it was passed before that, by somebody not seen doing it" % (
                speed * MILES_AN_HOUR, first))
    elif passed is None:
        say("passer", "none", "no touch by anybody but the scorer in the %.1f s before the shot in "
            "which two views have the ball" % -min(first, 0.0))
    if passed is None and skipped_touches(seen):
        say("passer", "none", skipped_touches(seen))


def skipped_touches(seen: list[dict]) -> str | None:
    """The touches that nobody was near enough to have made, in words. For a passer who is found
    scene.py adds this to his verdict, once there is one."""
    times = ["%.2f s" % row["t"] for row in seen if row["by"] is None]
    return ("the ball also changes speed at %s with nobody seen within %.1f m of it, which is not "
            "taken for a touch" % (", ".join(times), FARTHEST_TOUCH)) if times else None


def tell_passer(seen: list[dict], passed: dict | None) -> None:
    """The event, from what was said about the passer."""
    said = read().get("passer", {})
    verdict = "found" if passed else said.get("verdict", "none")
    what = {"found": "The person nearest the ball at the touch before the scorer's is the passer.",
            "none": "Nobody but the scorer touches the ball in what the views show.",
            "refused": "Who passed it cannot be said for certain."}[verdict]
    tell("whole_passer", HOSTED_MODEL, what, verdict=verdict,
         time=passed["t"] if passed else None,
         distance=passed["people"][0]["nearest_joint_m"] if passed else None,
         why=skipped_touches(seen) if passed else "; ".join(said.get("why", [])) or None,
         scorer_touches=[dict(time=row["t"], distance=row["people"][0]["nearest_joint_m"])
                         for row in seen if row["by"] == "scorer"])


def main() -> None:
    """Goes back through the touches until one is not the scorer's."""
    cameras, poses = load_cameras(), read_pickle(OUT / "long_joints.pkl")["scorer"]
    answer = read_json(OUT / "ball.json")
    finder = PeopleFinder(OUT / "people", MOST_FINDER_CALLS)
    touches = [touch for touch in answer["touches"]
               if touch["t"] < LATEST_TOUCH and touch["kind"] != "bounce"]
    tools = (video(), cameras, poses, finder)
    seen, passed = [], None
    with ThreadPoolExecutor(len(SHOTS)) as pool:
        for touch in reversed(touches):
            ball = np.array(touch["place"])
            people = who_at(touch, ball, tools, pool)
            row = dict(t=touch["t"], change_ms=touch["change_ms"], people=people[:4], by=None)
            seen.append(row)
            if not people or people[0]["nearest_joint_m"] > FARTHEST_TOUCH:
                continue
            unsure = why_unsure(people)
            if unsure:
                row["by"], row["why"] = "unsure", unsure
                break
            row["by"] = "scorer" if people[0]["is_scorer"] else "passer"
            if row["by"] == "passer":
                passed = row
                break
    with open(PAID, "a") as file:
        file.write('{"definition": "rfdetr stock pose, direct", "seconds": 0}\n' * finder.paid_calls)
    write_json(OUT / "who.json", seen, indent=1)
    for row in seen:
        print(row["t"], row["by"], [(person["nearest_joint_m"], person["is_scorer"], person["hips"],
                                     list(person["boxes"])) for person in row["people"]])
    say_who(seen, passed, answer)
    tell_passer(seen, passed)
    state = read_json(clip.STATE_FILE)
    state["touches"] = [[row["t"], row["by"]] for row in seen if row["by"] in ("scorer", "passer")]
    state.pop("pass_time", None)
    if passed is not None:
        person = passed["people"][0]
        state["pass_time"] = passed["t"]
        state["passer_hips"] = person["hips"]
        state["passer_boxes"] = person["boxes"]
        state["skipped_touches"] = skipped_touches(seen)
    write_json(clip.STATE_FILE, state, indent=1)
    print("window", CLIP.earliest, CLIP.latest, "pass", state.get("pass_time"),
          "paid", finder.paid_calls)
