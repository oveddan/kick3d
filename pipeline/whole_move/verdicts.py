"""A verdict on each part of the move: "good", "rough", "refused" or, for the passer, "none".

Every step that can tell that something is wrong writes it here, in plain words. The file is
FOLDER/verdicts.json: {part: {"verdict", "why": [...]}}; the worst verdict given to a part stays.
"""
import math
from typing import NoReturn

import clip
from file_io import read_json, write_json
from verdict_rules import PARTS, WORSE, is_strict, worst_of

FILE = clip.FOLDER / "verdicts.json"


def read() -> dict:
    """What has been said so far."""
    return read_json(FILE) if FILE.exists() else {}


def say(part: str, verdict: str, why: str | None = None, plain: str | None = None,
        leave_out: bool = False) -> None:
    """Adds a verdict on a part, with its reason. plain: the same in one line for the viewer.
    leave_out: there is nothing of it that could be shown (`show_what_there_is`)."""
    said = read()
    entry = said.setdefault(part, dict(verdict=verdict, why=[]))
    entry["verdict"] = max(entry["verdict"], verdict, key=WORSE.index)
    if why and why not in entry["why"]:
        entry["why"].append(why)
    if plain and plain not in entry.setdefault("plain", []):
        entry["plain"].append(plain)
    if leave_out:
        entry["left_out"] = True
    write_json(FILE, said, indent=1)


def refuse_all(why: str) -> NoReturn:
    """Nothing can be made: every part is refused for the same reason, and the step ends."""
    for part in PARTS:
        say(part, "refused", why)
    raise SystemExit("refused: " + why)


def show_what_there_is(there: set[str]) -> set[str]:
    """Turns refusals into something to show, unless KICK3D_WHOLE_STRICT=1: a refused part that is there is
    "rough" and shown, one that is not is "none" and left out, both with their reasons. The scorer cannot be
    left out: without a body of him the whole stays refused. there: the parts that have something to show.
    Returns the parts to leave out."""
    said = read()
    if is_strict():
        return set()
    for part, entry in said.items():
        if entry["verdict"] == "none" and entry["why"] and not entry.get("plain"):
            entry["plain"] = ["no %s: %s" % (part, "; ".join(entry["why"]))]
        if entry["verdict"] != "refused":
            continue
        if part == "scorer":
            entry["verdict"] = "rough" if part in there else "refused"
            entry.pop("left_out", None)
            continue
        entry["left_out"] = entry.get("left_out", False) or part not in there
        entry["verdict"] = "none" if entry["left_out"] else "rough"
        if not entry.get("plain"):
            entry["plain"] = ["%s: %s" % ("no " + part if entry["left_out"] else "the " + part,
                                          "; ".join(entry["why"]))]
    write_json(FILE, said, indent=1)
    return {part for part, entry in said.items() if entry.get("left_out")}


# ---- The rules for the finished parts, the same for every clip
GOOD_SHARE, LEAST_SHARE = 0.85, 0.6  # of the instants from the pass to the shot with a ball point
LONGEST_BALL_HOLE = 0.4  # seconds
LEAST_AFTER_SHOT = 0.4  # seconds of the ball after the shot
FASTEST_BALL = 45.0  # m/s: no pass or shot is faster, so such a jump is another ball or a wrong meeting
ROUND_TOUCH = 0.2  # seconds a man's body must reach on each side of his touch, or on the one side he has
GOOD_MISS_CM, MOST_BODY_MISS_CM = 3.0, 8.0  # middle distance of the views' joints from the body
GOOD_LIMB_SPREAD = 5.0  # percent that a limb's length varies
LONGEST_BODY_HOLE = 0.5  # seconds
MOST_LEFT_OUT = 0.25  # of the 2D poses of a view


def longest_hole(times: list[float]) -> float:
    """The longest time between two instants that follow each other."""
    return max((later - earlier for earlier, later in zip(times, times[1:])), default=0.0)


def judge_way(quality: dict) -> None:
    """What was wrong on the ball's way (ball_repair.py), and what still is: numbers and times, in words."""
    repaired = quality.get("repaired", [])
    for rows, done in (([row for row in repaired if row["moved_m"] is not None], "its way between the places beside it"),
                       ([row for row in repaired if row["moved_m"] is None], "a hole")):
        if rows:
            said = "at %s s it was measured where no ball can have been; there it is now %s" % (
                ", ".join("%.2f" % row["t"] for row in rows), done)
            say("ball", "good", said, "the ball: " + said)
    if quality.get("jumps_left"):
        say("ball", "rough", "%d places are still where no ball can have been" % quality["jumps_left"])
    turns = quality.get("unexplained_turns", [])
    if turns:
        said = "it turns in the air at %s s with nobody near it" % ", ".join("%.2f" % turn["t"] for turn in turns)
        say("ball", "rough", said, "the ball: " + said)


def judge_ball(answer: dict, first: float, step: float) -> list[float]:
    """The ball from `first` (the pass, or where its track begins) to the shot, and after it.
    Returns when it jumps on its way to the shot."""
    judge_way(answer.get("quality", {}))
    points = [point for point in answer["ball"] if first - step / 2 <= point["t"] <= step / 2]
    times = [point["t"] for point in points if point["kind"] != "interpolated"]
    jumps = [later["t"] for earlier, later in zip(points, points[1:])
             if math.dist(earlier["xyz"], later["xyz"]) > FASTEST_BALL * (later["t"] - earlier["t"])]
    if jumps:
        say("ball", "rough", "it jumps faster than a ball can at %s s" % ", ".join(
            "%.2f" % seconds for seconds in jumps))
    share = len(times) / (round(-first / step) + 1)
    hole = longest_hole([first, *times, 0.0])
    said = "%.0f%% of the instants from %.2f s to the shot are measured, longest hole %.2f s" % (
        100 * share, first, hole)
    after = [0.0, *(
        point["t"] for point in answer["ball"] if point["t"] > step / 2 and point["kind"] != "interpolated")]
    if longest_hole(after) > LONGEST_BALL_HOLE or after[-1] < LEAST_AFTER_SHOT:
        say("ball", "rough", "after the shot it is known until %.2f s, longest hole %.2f s" % (
            after[-1], longest_hole(after)))
    if share < LEAST_SHARE or not times:
        say("ball", "refused", said, "the ball is only seen for %.0f%% of the time from %.2f s to the shot" % (
            100 * share, first))
    elif share < GOOD_SHARE or hole > LONGEST_BALL_HOLE:
        say("ball", "rough", said)
    else:
        say("ball", "good", said + "; after it known until %.2f s" % after[-1])
    return jumps


def middle_miss(rows: list[dict]) -> float:
    """The middle distance of the views' joints from the bodies, cm."""
    misses = sorted(miss for row in rows for miss in row["miss_cm"].values() if miss is not None)
    return misses[len(misses) // 2] if misses else float("inf")


def judge_man(role: str, made: dict, touch: float) -> None:
    """One man's motion round his touch. How well the views agree is read from the triangulated body also
    where one body was fitted to it: the fit cannot change its limbs, so it would always pass there."""
    times, measured = made["times"], made.get("before", made)
    if not times:
        why = "; ".join(map(str, made["why"] or []))
        say(role, "refused", "no body could be made: %s" % why,
            "no %s: his body could not be made" % role, leave_out=True)
        return
    middle, middle_fitted = middle_miss(measured["rows"]), middle_miss(made["rows"])
    if times[0] > touch - ROUND_TOUCH or times[-1] < touch + ROUND_TOUCH:
        say(role, "refused", "his body is only known from %.2f to %.2f s, not all round the touch "
            "at %.2f s" % (times[0], times[-1], touch), "the %s is shown from %.2f to %.2f s; his touch is at "
            "%.2f s" % (role, times[0], times[-1], touch))
    if middle > MOST_BODY_MISS_CM:
        say(role, "refused", "the views' joints are %.1f cm from his body" % middle, leave_out=True)
    elif middle_fitted > MOST_BODY_MISS_CM:
        say(role, "refused", "the views' joints are %.1f cm from the body fitted to them" % middle_fitted,
            leave_out=True)
    limbs = measured["checks"].get("limbs keep their length", {}).get("value") or {}
    spread = max((side[1] for sides in limbs.values() for side in sides), default=0.0)
    if spread > GOOD_LIMB_SPREAD:
        say(role, "rough", "a limb's length varies by %.0f%%%s" % (
            spread, " before one body is fitted" if made.get("solved") else ""))
    if longest_hole(times) > LONGEST_BODY_HOLE:
        say(role, "rough", "a hole of %.2f s in his motion" % longest_hole(times))
    if middle > GOOD_MISS_CM:
        say(role, "rough", "the views' joints are %.1f cm from his body" % middle)
    for shot, left_out in made["dropped"].items():
        share = left_out / max(1, made["poses"][shot])
        if share > MOST_LEFT_OUT:
            say(role, "rough", "in view %s, %.0f%% of his 2D poses do not fit the other views and are "
                "left out" % (shot, 100 * share))
    for why in made.get("placed_why") or []:
        say(role, "rough", why)
    say(role, "good", "body from %.2f to %.2f s, %.1f cm from the views' joints" % (
        times[0], times[-1], middle_fitted))


def overall() -> tuple[str, list[str]]:
    """The verdict on the whole: refused if any part is; and what was refused, in words."""
    said = read()
    refused = ["%s: %s" % (part, "; ".join(said[part]["why"])) for part in said
               if said[part]["verdict"] == "refused"]
    return worst_of([part["verdict"] for part in said.values()]), refused
