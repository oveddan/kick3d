"""Step 5b: points and touches from the sightings, by the hosted definition kick3d-ball-track.

Writes ball.json: the definition's answer, times in seconds from the shot. After the shot nobody can
make the ball much faster than it left the foot: points that say so are of another ball or a wrong
meeting, and are left out. Where the views lose the ball on its way to the goal, its flight is carried on
(ball_flight.py), apart from the measured points: "flight" of ball.json. The move ends
where the ball ends: state.json's window.
"""
import math
import os

import ball_flight
import clip
from shared import OUT, np
from ask_workflow import ask
from ball_clocks import KNOWN_NEAR, NEAR_PATH, settle_clocks
from ball_search import STEP_SECONDS
from clip import CLIP
from file_io import read_json, write_json
from tell import HOSTED_WORKFLOW, tell
from verdicts import FASTEST_BALL, LONGEST_BALL_HOLE, say

TRACK = "workflows_run/hosted/kick3d-ball-track"


SPEED_FROM = 0.35  # seconds after the shot from which its speed is taken
FEWEST_FOR_SPEED = 4  # points
FASTER_THAN_SHOT, SPEED_ERROR = 1.5, 5.0  # times the shot's speed, plus m/s: two points are not exact
MOST_WILD = 2  # points after the shot left out without a word on the ball
ONE_TOUCH = 0.25  # seconds: two touches so near each other are one
PATHS_MEET = 0.6  # metres between the path before a touch and the one after it
CLEAR_KICK = 10.0  # m/s by which the ball's velocity changes over a hole in its path: somebody kicked it
EACH_SIDE, EACH_SIDE_SECONDS = 4, 0.25  # points and seconds beside a hole from which its velocity is taken
SPARE_BALL_OUT = os.environ.get("KICK3D_WHOLE_SPARE_BALL") != "0"
KICK_IN_HOLE = os.environ.get("KICK3D_WHOLE_KICK_IN_HOLE") != "0"
SPARE_LIES_WITHIN = 0.5  # metres: a ball that stays this near one place lies still
FEWEST_OF_SPARE = 3  # points there
MOVED_BEFORE = 1.0  # metres in the as many points before the jump: that ball was on its way
SPARE_BALL_LINE = 0.4  # metres from a line of sight to the spare ball: the find is of it
SAME_LINE = 0.2  # metres between two lines of sight of one view, as far away as the ball: of a ball that lies still
MOST_FILLED = 2  # instants in a row without a place that are filled, as many as kick3d-ball-track fills (its `fill`)
FILLED = "filled"  # the `kind` of such a place in ball.json; in the scene it is "fitted", like all that is not measured
LEAST_AFTER, REST_AFTER = 0.6, 0.2  # seconds after the shot, and after the last ball point, still shown


def fastest_after_shot(after: list[dict]) -> float:
    """The most that two points after the shot may say, m/s."""
    first = [point for point in after if point["t"] <= SPEED_FROM]
    if len(first) < FEWEST_FOR_SPEED:
        return FASTEST_BALL
    velocity = np.polyfit([point["t"] for point in first], [point["xyz"] for point in first], 1)[0]
    return min(FASTEST_BALL, FASTER_THAN_SHOT * float(np.linalg.norm(velocity)) + SPEED_ERROR)


def keep_possible(answer: dict) -> list[float]:
    """Keeps, from the shot on, the most points that one ball can have been at. Returns the others' times."""
    after = [point for point in answer["ball"] if point["t"] >= 0]
    if not after:
        return []
    fastest = fastest_after_shot(after)
    length, before = [1] + [0] * (len(after) - 1), [None] * len(after)
    for later in range(1, len(after)):
        for earlier in range(later):
            seconds = after[later]["t"] - after[earlier]["t"]
            apart = np.linalg.norm(np.subtract(after[later]["xyz"], after[earlier]["xyz"]))
            if length[earlier] and apart <= fastest * seconds and length[earlier] >= length[later]:
                length[later], before[later] = length[earlier] + 1, earlier
    index, kept = int(np.argmax(length)), set()
    while index is not None:
        kept.add(after[index]["t"])
        index = before[index]
    times = sorted(kept)
    ends = [earlier for earlier, later in zip(times, times[1:]) if later - earlier > LONGEST_BALL_HOLE]
    if ends:  # what comes after a long hole was not followed there: it can be anything
        kept = {seconds for seconds in kept if seconds <= ends[0]}
    dropped = [point["t"] for point in after if point["t"] not in kept]
    answer["ball"] = [point for point in answer["ball"] if point["t"] not in dropped]
    last = max(kept)
    answer["touches"] = [touch for touch in answer["touches"] if touch["t"] <= last]
    return dropped


def merge_touches(touches: list[dict], places: dict[float, list]) -> list[dict]:
    """Touches shortly after each other become one, where the paths before and after them meet.

    Nobody touches a ball twice in ONE_TOUCH seconds: the ball is hidden by the foot or the head, or
    lost for a moment, and the change of its speed is found on both sides of that. Each touch gets its
    "place".
    """
    touches = [dict(touch, place=places[min(places, key=lambda each: abs(each - touch["t"]))])
               for touch in sorted(touches, key=lambda each: each["t"])]
    merged: list[dict] = []
    while touches:
        first = touches.pop(0)
        for number in range(len(touches) - 1, -1, -1):  # the furthest that is one touch with it
            last = touches[number]
            if (last["t"] - first["t"] > ONE_TOUCH or last["t"] >= -ONE_TOUCH
                    or {first["kind"], last["kind"]} != {"touch"}):
                continue
            one = one_touch(first, last)
            if one:
                first, touches = one, touches[number + 1:]
                break
        merged.append(first)
    return merged


def one_touch(first: dict, last: dict) -> dict | None:
    """The touch between the path before the first and the path after the last, if they meet."""
    tried = np.linspace(first["t"], last["t"], 21)[:, None]
    coming = first["place"] + (tried - first["t"]) * np.array(first["before_ms"])
    going = np.array(last["place"]) + (tried - last["t"]) * np.array(last["after_ms"])
    apart = np.linalg.norm(coming - going, axis=1)
    best = int(apart.argmin())
    if apart[best] > PATHS_MEET:
        return None
    change = np.linalg.norm(np.subtract(last["after_ms"], first["before_ms"]))
    return dict(first, t=round(float(tried[best, 0]), 3), change_ms=round(float(change), 1),
                place=np.round((coming[best] + going[best]) / 2, 3).tolist(),
                after_ms=last["after_ms"], of=[first["t"], last["t"]])


def velocity_of(points: list[dict]) -> np.ndarray:
    """The straight line through points, m/s."""
    return np.polyfit([point["t"] for point in points], [point["xyz"] for point in points], 1)[0]


def is_possible(one: dict, other: dict) -> bool:
    """Whether a ball can go from one point to a later one."""
    return math.dist(one["xyz"], other["xyz"]) <= FASTEST_BALL * (other["t"] - one["t"])


def wild_points(points: list[dict]) -> list[float]:
    """The times of single points before the shot that no ball reaches from the one before them or leaves for the
    one after, while it can go straight between those two: at a kick two views can show different moments.

    One at a time, the longest way round first: beside a wrong point a good one looks impossible too."""
    kept, wild = list(points), []
    while True:
        ways_round = [
            (math.dist(before["xyz"], point["xyz"]) + math.dist(point["xyz"], after["xyz"])
             - math.dist(before["xyz"], after["xyz"]), number)
            for number, (before, point, after) in enumerate(zip(kept, kept[1:], kept[2:]), start=1)
            if after["t"] < 0 and is_possible(before, after)
            and not (is_possible(before, point) and is_possible(point, after))]
        if not ways_round:
            return sorted(wild)
        wild.append(kept.pop(max(ways_round)[1])["t"])


def without_wild_points(answer: dict) -> dict:
    """The answer without its wild points and the touches at them."""
    wild = wild_points(answer["ball"])
    if wild:
        print("single points where no ball can have been, left out:", wild)
    return dict(answer, ball=[point for point in answer["ball"] if point["t"] not in wild], touches=[
        touch for touch in answer["touches"]
        if all(abs(touch["t"] - seconds) > STEP_SECONDS / 2 for seconds in wild)])


def with_short_holes_filled(answer: dict) -> dict:
    """The answer with a place, FILLED and not measured, at every instant of a short hole that no touch is in,
    nor the shot, at 0.

    It is on the straight way between the measured places on both sides: in so short a time gravity bends the way
    by 2 cm. The definition fills such holes itself, but not where they are beside a touch."""
    points, filled, touched = answer["ball"], [], [0.0, *(touch["t"] for touch in answer["touches"])]
    for earlier, later in zip(points, points[1:]):
        missing = round((later["t"] - earlier["t"]) / STEP_SECONDS) - 1
        is_touched = any(earlier["t"] < seconds < later["t"] for seconds in touched)
        is_measured = earlier["kind"] == later["kind"] == "measured"
        if not 1 <= missing <= MOST_FILLED or is_touched or not is_measured or not is_possible(earlier, later):
            continue
        for number in range(1, missing + 1):
            share = number / (missing + 1)
            place = (1 - share) * np.array(earlier["xyz"]) + share * np.array(later["xyz"])
            filled.append(dict(t=round(earlier["t"] + number * STEP_SECONDS, 3), xyz=np.round(place, 3).tolist(),
                               kind=FILLED, views=[], miss_cm={}))
    if not filled:
        return answer
    print("short holes filled, not measured, at:", [point["t"] for point in filled])
    return dict(answer, ball=sorted([*points, *filled], key=lambda point: point["t"]),
                quality=dict(answer["quality"], filled=[point["t"] for point in filled]))


def kicks_in_holes(points: list[dict], touches: list[dict]) -> list[dict]:
    """Clear kicks where the ball is hidden for a moment: the definition looks for them only where it is seen."""
    found = []
    for number, (earlier, later) in enumerate(zip(points, points[1:]), start=1):
        hole = later["t"] - earlier["t"]
        is_told = any(earlier["t"] - ONE_TOUCH < touch["t"] < later["t"] + ONE_TOUCH
                      and touch["change_ms"] >= CLEAR_KICK for touch in touches)
        if not 1.5 * STEP_SECONDS < hole <= ONE_TOUCH or later["t"] > -ONE_TOUCH or is_told:
            continue
        coming = [point for point in points[:number] if point["t"] >= earlier["t"] - EACH_SIDE_SECONDS]
        going = [point for point in points[number:] if point["t"] <= later["t"] + EACH_SIDE_SECONDS]
        if min(len(coming), len(going)) < EACH_SIDE:
            continue
        before, after = (velocity_of(side) for side in (coming[-EACH_SIDE:], going[:EACH_SIDE]))
        if np.linalg.norm(after - before) < CLEAR_KICK:
            continue
        ends = [dict(t=end["t"], place=end["xyz"], kind="touch", height=round(end["xyz"][2], 2),
                     before_ms=np.round(before, 1).tolist(), after_ms=np.round(after, 1).tolist())
                for end in (earlier, later)]
        kick = one_touch(*ends)
        if kick:
            found.append(kick)
    return found


def spare_balls(points: list[dict]) -> list[list[float]]:
    """Where a second ball lies: the path jumps there before the shot, faster than a ball can, and stays."""
    points, places = [point for point in points if point["t"] < 0], []
    for number, (earlier, later) in enumerate(zip(points, points[1:]), start=1):
        if np.linalg.norm(np.subtract(later["xyz"], earlier["xyz"])) <= FASTEST_BALL * (later["t"] - earlier["t"]):
            continue
        lying = []
        for point in points[number:]:
            if np.linalg.norm(np.subtract(point["xyz"], later["xyz"])) > SPARE_LIES_WITHIN:
                break
            lying.append(point["xyz"])
        coming = points[max(0, number - len(lying)):number]
        moved = np.linalg.norm(np.subtract(coming[-1]["xyz"], coming[0]["xyz"]))
        if len(lying) >= FEWEST_OF_SPARE and moved > MOVED_BEFORE:
            places.append(np.median(lying, axis=0).tolist())
    return places


def is_find_of(ray: list, camera: list, place: list) -> bool:
    """Whether a line of sight passes the ball that lies at `place`."""
    direction = np.array(ray) / np.linalg.norm(ray)
    return bool(np.linalg.norm(np.cross(direction, np.subtract(place, camera))) < SPARE_BALL_LINE)


def without_spare_balls(answer: dict, sightings: list[dict], instants: list[float]) -> dict:
    """The answer to the same request without the finds of balls that lie about, if it jumps less."""
    places = spare_balls(answer["ball"])
    if not places:
        return answer
    fewer = [dict(row, finds=[find for find in row["finds"] if not any(
        is_find_of(find["ray"], row["pos"], place) for place in places)]) for row in sightings]
    second = ask(TRACK, dict(sightings=fewer, instants=instants))[0]
    is_better = len(spare_balls(second["ball"])) < len(places)
    print("another ball lies at", np.round(places, 2).tolist(), "the path without it is",
          "taken" if is_better else "no better")
    return second if is_better else answer


def without_lying_balls(sightings: list[dict], rough: dict[str, list]) -> list[dict]:
    """The sightings without the finds, before the shot, of a ball that lies still while the ball in play moves.

    In each view: finds that are not near the rough path, on one line of sight in FEWEST_OF_SPARE pictures or more,
    between which the path goes on. Such a ball, seen by two views, gives a place as good as the right one."""
    path = sorted((dict(t=float(seconds), xyz=place) for seconds, place in rough.items()), key=lambda each: each["t"])
    wild = wild_points(path)
    path = [point for point in path if point["t"] not in wild]
    if not path:
        return sightings
    times, places = np.array([point["t"] for point in path]), np.array([point["xyz"] for point in path])
    beside_path: dict[str, list[dict]] = {}
    for row in sightings:
        if row["t"] >= 0 or np.abs(times - row["t"]).min() > KNOWN_NEAR:
            continue
        place = np.array([np.interp(row["t"], times, column) for column in places.T])
        to_ball = place - row["pos"]
        for find in row["finds"]:
            direction = np.array(find["ray"]) / np.linalg.norm(find["ray"])
            if np.linalg.norm(np.cross(direction, to_ball)) > NEAR_PATH:
                beside_path.setdefault(row["shot"], []).append(dict(
                    find=find, t=row["t"], place=place, direction=direction, away=np.linalg.norm(to_ball)))
    lying = []
    for of_view in beside_path.values():
        for seen in of_view:
            same = [other for other in of_view if seen["away"] * np.linalg.norm(
                np.cross(seen["direction"], other["direction"])) < SAME_LINE]
            moved = max(math.dist(seen["place"], other["place"]) for other in same)
            if len({other["t"] for other in same}) >= FEWEST_OF_SPARE and moved > MOVED_BEFORE:
                lying.append(id(seen["find"]))
    if lying:
        print("finds of a ball that lies still while the ball in play moves, left out:", len(lying))
    return [dict(row, finds=[find for find in row["finds"] if id(find) not in lying]) for row in sightings]


def follow_flight(answer: dict, sightings: list[dict]) -> None:
    """Leaves out the points after the shot that the ball cannot have come to, and carries its flight on."""
    thrown = ball_flight.throw_out_unreachable(answer)
    if thrown:
        print("not where the ball can have come to after the shot, left out:", thrown)
    if len(thrown) > MOST_WILD:
        say("ball", "rough", "after the shot %d points, the first at %.2f s, are where the ball cannot have "
            "come to, and are left out" % (len(thrown), thrown[0]))
    flight = answer["flight"] = ball_flight.carry_on(answer, sightings)
    print("flight", {key: value for key, value in flight.items() if key != "points"})
    if flight["points"]:
        words = ball_flight.in_words(flight)
        say("ball", "good", words, "the ball: " + words)


def main() -> None:
    """The clocks from the ball, then one request, without any picture; a second if another ball lies about."""
    settle_clocks()
    sightings = [{key: row[key] for key in ("shot", "t", "pos", "finds")}
                 for row in read_json(OUT / "sightings.json")]
    for row in sightings:
        row["shot"] = str(row["shot"])
        row["finds"] = [{"ray": find["ray"]} for find in row["finds"]]
    steps = {round(row["t"] / STEP_SECONDS) for row in sightings}
    instants = [round(step * STEP_SECONDS, 3) for step in range(min(steps), max(steps) + 1)]
    if SPARE_BALL_OUT:
        sightings = without_lying_balls(sightings, read_json(OUT / "ball_rough.json"))
    answer = ask(TRACK, dict(sightings=sightings, instants=instants))[0]
    if SPARE_BALL_OUT:
        answer = without_spare_balls(answer, sightings, instants)
    dropped = keep_possible(answer)
    if dropped:
        print("left out after the shot:", dropped)
    if len(dropped) > MOST_WILD:
        say("ball", "rough", "after the shot %d points, the first at %.2f s, are where one ball cannot "
            "have been, and are left out" % (len(dropped), dropped[0]))
    if answer["ball"]:
        if KICK_IN_HOLE:
            answer = without_wild_points(answer)
            answer["touches"] += kicks_in_holes(answer["ball"], answer["touches"])
        answer["touches"] = merge_touches(
            answer["touches"], {point["t"]: point["xyz"] for point in answer["ball"]})
        if ball_flight.IS_ON:
            follow_flight(answer, sightings)
        answer = with_short_holes_filled(answer)
    write_json(OUT / "ball.json", answer, indent=1)
    shown = answer["ball"] + answer.get("flight", {}).get("points", [])
    last = max((point["t"] for point in shown), default=0.0)
    state = read_json(clip.STATE_FILE)
    state["window"][1] = round(min(state["window"][1], max(LEAST_AFTER, last + REST_AFTER)), 2)
    write_json(clip.STATE_FILE, state, indent=1)
    tell("whole_touches", HOSTED_WORKFLOW,
         "Where the ball suddenly changes speed, somebody touched it.",
         [TRACK.rsplit("/", maxsplit=1)[-1]], points=len(answer["ball"]), late={
             shot: frames / CLIP.frames_per_second
             for shot, frames in read_json(OUT / "clocks.json")["late"].items()}, touches=[
             dict(time=touch["t"], change=touch["change_ms"], kind=touch["kind"],
                  place=touch["place"])
             for touch in answer["touches"] if "place" in touch])
    print("points", len(answer["ball"]), "of", len(instants))
    print("quality", str(answer["quality"])[:600])
    for touch in answer["touches"]:
        print("touch", touch)
