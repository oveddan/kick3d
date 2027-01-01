"""What changes in the ball with the other detector: the numbers, and the two tables.

An instant is 0.04 s, the step of the whole move's ball (ball_search.STEP_SECONDS): 25 a second in every film.
"""
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

import swap

STEP_SECONDS = 0.04
FASTEST_BALL = 45.0  # m/s, as in pipeline/whole_move/verdicts.py: a faster step is no ball
ON_PATH = 0.4  # meters from a line of sight to the path: the find is the ball of the path (SPARE_BALL_LINE there)
NEAR_IN_TIME = 0.1  # seconds to the next place of the path on each side
CLEARLY_APART = 0.5  # meters
Places = dict[int, list[float]]  # by instant, counted from the shot


def places_of(answer: dict) -> Places:
    """The measured places of a ball.json. A flight that was calculated on is not in them."""
    return {round(point["t"] / STEP_SECONDS): point["xyz"] for point in answer["ball"] if point["kind"] == "measured"}


def holes(places: Places) -> list[int]:
    """The lengths of the stretches without a place, between the first and the last, in instants."""
    steps = sorted(places)
    return [later - earlier - 1 for earlier, later in zip(steps, steps[1:]) if later - earlier > 1]


def jumps(places: Places) -> list[float]:
    """The times at which the path goes on faster than any ball, seconds."""
    steps = sorted(places)
    return [round(later * STEP_SECONDS, 2) for earlier, later in zip(steps, steps[1:])
            if math.dist(places[earlier], places[later]) > FASTEST_BALL * (later - earlier) * STEP_SECONDS]


def share_placed(places: Places, other: Places) -> float | None:
    """The share of the instants with a place, from the first to the last place that either path has."""
    both = [*places, *other]
    return len(places) / (max(both) - min(both) + 1) if both else None


def apart(places: Places, other: Places) -> dict[int, float]:
    """Meters between the two paths at the instants that both have."""
    return {step: math.dist(places[step], other[step]) for step in sorted(set(places) & set(other))}


def place_at(places: Places, seconds: float) -> list[float] | None:
    """The path at a picture's own time, between its places on both sides; None in a hole."""
    steps = [step for step in places if abs(step * STEP_SECONDS - seconds) <= NEAR_IN_TIME]
    before = [step for step in steps if step * STEP_SECONDS <= seconds]
    after = [step for step in steps if step * STEP_SECONDS >= seconds]
    if not before or not after:
        return None
    first, last = max(before), min(after)
    share = 0.0 if first == last else (seconds / STEP_SECONDS - first) / (last - first)
    return [(1 - share) * one + share * two for one, two in zip(places[first], places[last])]


def found_by(row: dict, places: Places) -> str:
    """Who saw the ball of the path in one picture: "detector", "sam3" (the detector did not), "nobody", or "no path"."""
    place = place_at(places, row["t"])
    if place is None:
        return "no path"
    models = {find["by"] for find in row["finds"] if np.linalg.norm(
        np.cross(np.array(find["ray"]) / np.linalg.norm(find["ray"]), np.subtract(place, row["pos"]))) < ON_PATH}
    return "detector" if "detector" in models else "sam3" if models else "nobody"


def read(file: Path) -> Any:
    return json.loads(file.read_text())


def one_move(folder: Path, other: Path) -> dict[str, Any]:
    """One detector's whole move, beside the other's."""
    answer, state, seen_by = read(folder / "ball.json"), read(folder / "state.json"), read(folder / "who.json")
    places, rows = places_of(answer), read(folder / "sightings.json")
    who = [found_by(row, places) for row in rows]
    gaps, verdicts = holes(places), read(folder / "verdicts.json") if (folder / "verdicts.json").exists() else {}
    tiles = [finds for file in folder.glob("tiles_*.json") for finds in read(file).values()]
    return dict(
        whole_pictures=len(tiles), whole_pictures_with_a_find=sum(map(bool, tiles)), close_looks=len(rows),
        by_detector=who.count("detector"), by_sam3_only=who.count("sam3"), by_nobody=who.count("nobody"),
        placed=len(places), share=share_placed(places, places_of(read(other / "ball.json"))),
        first=min(places, default=0) * STEP_SECONDS, last=max(places, default=0) * STEP_SECONDS,
        holes=len(gaps), longest_hole=max(gaps, default=0), jumps=jumps(places),
        touches=[[touch["t"], touch["kind"]] for touch in answer["touches"]], pass_time=state.get("pass_time"),
        people=[[row["t"], row["by"]] for row in seen_by], ball_verdict=verdicts.get("ball", {}).get("why", []),
        flight_until=max([point["t"] for point in answer.get("flight", {}).get("points", [])], default=None),
        late=read(folder / "clocks.json")["late"])


def one_kick(folder: Path) -> dict[str, Any]:
    """One detector's ball at the kick."""
    answer = read(folder / "kick.json")
    ball, looks = answer["ball"], answer["looks"]
    contact, launch = ball.get("contact") or {}, ball.get("launch") or {}
    return dict(looks=len(looks), saw_detector=sum(bool(look["detector"]) for look in looks),
                used_detector=sum(look["centre_from"] == "detector" for look in looks),
                used_sam3=sum(look["centre_from"] == "sam3" for look in looks), asked_sam3=sum(look["asked_sam3"] for look in looks),
                verdict=ball["verdict"], why=ball.get("why"), place=contact.get("position"), miss_cm=contact.get("miss_cm"),
                speed=launch.get("speed_ms"), velocity=launch.get("velocity"), track=len(ball.get("track") or []),
                foot=ball.get("kicking_foot") or answer["foot_of_motion"])


def both_kicks_there(folder: Path) -> bool:
    """Whether a run has the kick of both detectors, the ones that MODELS names now."""
    for tag in ("current", "new"):
        swap.check_detector(folder / tag, tag)
    return all((folder / tag / "kick.json").exists() for tag in ("current", "new"))


def both_moves(folder: Path) -> dict[str, Any] | None:
    """The row of a move, or None if a side is missing."""
    sides = {"current": folder / "current", "new": folder / "new"}
    for tag, side in sides.items():
        swap.check_detector(side, tag)
    if not all((side / "who.json").exists() for side in sides.values()):
        return None
    meters = apart(*(places_of(read(side / "ball.json")) for side in sides.values()))
    values = list(meters.values())
    return dict(current=one_move(sides["current"], sides["new"]), new=one_move(sides["new"], sides["current"]), common=len(values),
                middle_apart=median(values) if values else None, most_apart=max(values, default=None),
                instants_apart=sum(value > CLEARLY_APART for value in values),
                apart_at=[round(step * STEP_SECONDS, 2) for step, value in meters.items() if value > CLEARLY_APART])


def two(row: dict, form: Any) -> str:
    """Both detectors in one cell, today's first."""
    return "%s / %s" % (form(row["current"]), form(row["new"]))


def write_table(moves: list, kicks: list, all_moves: list, all_kicks: list) -> None:
    """results.json and results.md: one row a clip, then how the other runs of the same clips came out."""
    here = Path(__file__).resolve().parent
    of_moves = {move.clip: dict(run=move.name, **row) for move in moves if (row := both_moves(here / "out/whole" / move.name))}
    of_kicks = {}
    for kick in kicks:
        folder = here / "out/kick" / kick.name
        if both_kicks_there(folder):
            of_kicks[kick.clip] = dict(run=kick.name, current=one_kick(folder / "current"), new=one_kick(folder / "new"))
    lines = ["# Both detectors through the same ball steps", "", "Each cell: today's detector / the new one.", "", "## The whole move", "",
             "| clip | pictures looked at, whole + close | close looks where the detector had the ball | only SAM 3 had it | instants placed | share | holes, longest | jumps | apart: middle, most (m) | instants over 0.5 m apart, of those both have | pass |",
             "|" + "---|" * 11]
    for clip, row in of_moves.items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %d of %d | %s |" % (
            clip, two(row, lambda side: "%d + %d" % (side["whole_pictures"], side["close_looks"])), two(row, lambda side: side["by_detector"]),
            two(row, lambda side: side["by_sam3_only"]), two(row, lambda side: side["placed"]),
            two(row, lambda side: "%.0f%%" % (100 * side["share"]) if side["share"] is not None else "none"),
            two(row, lambda side: "%d, %d" % (side["holes"], side["longest_hole"])), two(row, lambda side: len(side["jumps"])),
            "%.2f, %.2f" % (row["middle_apart"], row["most_apart"]) if row["common"] else "no common instant",
            row["instants_apart"], row["common"], two(row, lambda side: side["pass_time"])))
    lines += ["", "## The kick (the live run's ball step)", "",
              "| clip | pictures looked at | with a find of the detector | center from the detector | center from SAM 3 | verdict | ball speed m/s | contact places apart (m) | foot |", "|" + "---|" * 9]
    for clip, row in of_kicks.items():
        places = [row[tag]["place"] for tag in ("current", "new")]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            clip, *(two(row, lambda side, name=name: side[name]) for name in ("looks", "saw_detector", "used_detector", "used_sam3", "verdict", "speed")),
            "%.2f" % math.dist(*places) if all(places) else "not both", two(row, lambda side: (side["foot"] or "none").removesuffix("_ankle"))))
    repeats, kick_repeats = {}, {}
    for move in all_moves:
        if row := both_moves(here / "out/whole" / move.name):
            repeats.setdefault(move.clip, []).append(dict(run=move.name, **row))
    for kick in all_kicks:
        folder = here / "out/kick" / kick.name
        if both_kicks_there(folder):
            kick_repeats.setdefault(kick.clip, []).append({tag: one_kick(folder / tag) for tag in ("current", "new")})
    lines += ["", "## All stored runs of the same clips", "", "Middle over the runs, least to most in brackets.", "",
              "| clip | moves | share placed | jumps, all runs | most instants over 0.5 m apart | kicks | kicks good | kicks refused |", "|" + "---|" * 8]
    for clip in dict.fromkeys([*repeats, *kick_repeats]):
        runs, shots = repeats.get(clip, []), kick_repeats.get(clip, [])

        def spread(tag: str, runs: list = runs) -> str:
            shares = [100 * run[tag]["share"] for run in runs if run[tag]["share"] is not None]
            return "%.0f%% (%.0f to %.0f)" % (median(shares), min(shares), max(shares)) if shares else "none"
        lines.append("| %s | %d | %s / %s | %s | %s | %d | %s | %s |" % (
            clip, len(runs), spread("current"), spread("new"), "%d / %d" % tuple(sum(len(run[tag]["jumps"]) for run in runs) for tag in ("current", "new")),
            max((run["instants_apart"] for run in runs), default="none"), len(shots),
            *("%d / %d" % tuple(sum(shot[tag]["verdict"] == verdict for shot in shots) for tag in ("current", "new")) for verdict in ("good", "refused"))))
    (here / "results.md").write_text("\n".join(lines) + "\n")
    (here / "results.json").write_text(json.dumps(dict(moves=of_moves, kicks=of_kicks), indent=1) + "\n")
    print("\n".join(lines))
