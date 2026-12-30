"""Whether other clocks, or the same views throughout, take the bend out of the ball's path.

Stages `check` and `hold` of resync.py. Times are seconds from the shot on goal, on the scene's
ball clock.
"""
import json

from shared import OUT, ROOT, np
from file_io import read_json, rounded, write_json
from keeper import body_between, joint_distances, known_only, nearest_first
from resync_kinks import error_of, find_kinks
from resync_reconstruction import (
    MEETING_REACH, Agreed, BallPlaces, flight_check, load_goal_ball, meet_at_touch,
    meet_with_clocks, meet_with_fixed_views, places_by_time, sight_from)
from resync_sightings import SHIFT, TWIN, Recorded, load_recorded, own_frame
from scene_types import JsonDict, Metres, Point3D, Seconds, Shot, Vector3D
from views import FRAMES_PER_SECOND, PASS_TIME, SHOTS, SightLine, distance_to_line

# Numbers without another source were chosen by hand on this clip.

# ---- Stage `check`
# The events that the clocks are read from. The keeper is left out: he is the test.
CLOCK_EVENTS = ("pass", "trap", "shot", "bounce")
SEE_KEEPER_TOUCH = (0, 8)  # shots 6 and 9 lose the ball at the touch

# ---- Stage `hold`. The three tests were set before the result was seen.
KEEPER_TOUCH = 0.2256  # the kinks of shots 0 and 8
NOISE = 0.016  # metres: the scatter of the points round a free flight
LARGEST_DEPARTURE_CM = 200 * NOISE  # 1. from free flight before the touch: twice the noise
LARGEST_WORSENING_CM = 1.0  # 2. of the views' middle miss, from the shot to 0.5 s
LARGEST_TIME_MOVE = 0.01  # 3. of any other touch: half a frame
HELD_INSTANTS = [step / 50 for step in range(5, 18)]
EARLY_INSTANTS = [step / 50 for step in range(2, 26)]
HOLD_STRETCH = (0.02, 0.5)  # the points that speeds come from
JOINTS_LISTED = 3
# The other touches: {name: time}, and the stretches round one.
OTHER_TOUCHES = {"trap": -0.61, "shot": 0.0, "bounce": 1.165}
NEAR_TOUCH = 0.1
JUST_BEFORE = 0.005
# KNOWN ISSUE (2026-12-28): these three stretches are seconds from the shot, not from the touch,
# so they only suit the shot itself.
# The views change near no other touch in this clip, so they are used for no other.
OTHER_STRETCH = (-0.32, 0.17)
OTHER_BEFORE, OTHER_AFTER = (-0.21, -0.03), (0.01, 0.15)
FLAT_MEETING_STEPS = 2001


# ---- Stage `check`: the clocks the kinks ask for

def check() -> None:
    """Does the bend go with those clocks, and do the views agree better? Writes out/resync.json."""
    kinks = find_kinks()
    late = clocks_from_kinks(kinks)
    asked = {shot: SHIFT[shot] + late[shot] for shot in SHOTS}
    touch = float(np.mean([
        kinks["keeper"][shot]["at_s"] - late[shot] / FRAMES_PER_SECOND
        for shot in SEE_KEEPER_TOUCH
    ]))
    left = {event: lateness_left(event, by_shot, late) for event, by_shot in kinks.items()}
    result = dict(
        kinks=kinks, late_pictures=late, left_pictures=left, keeper_touch_s=touch, applied=False,
        tried={})
    recorded = load_recorded()
    for name, shift in (("scene clocks", SHIFT), ("kink clocks", asked)):
        result["tried"][name] = try_clocks(recorded, shift, touch)
        print(name, result["tried"][name])
    print("late", late, "\nleft", left, "\nkeeper", touch)
    write_json(OUT / "resync.json", result, indent=1)


def clocks_from_kinks(kinks: dict[str, dict[Shot, JsonDict]]) -> dict[Shot, float]:
    """How late each view is, in frames, by the kinks of CLOCK_EVENTS.

    One lateness per view, adding up to zero, and one time per event are fitted together.
    """
    rows = []
    times = []
    for event_number, event in enumerate(CLOCK_EVENTS):
        for shot_number, shot in enumerate(SHOTS):
            kink = kinks[event][shot]
            weight = 1 / error_of(kink)
            of_shot = np.eye(len(SHOTS))[shot_number]
            of_event = np.eye(len(CLOCK_EVENTS))[event_number]
            rows.append(np.r_[of_shot, of_event] * weight)
            times.append(kink["at_s"] * FRAMES_PER_SECOND * weight)
    # A heavy row that keeps the sum of the four at zero.
    rows.append(np.r_[np.ones(len(SHOTS)) * 1e3, np.zeros(len(CLOCK_EVENTS))])
    times.append(0)
    fitted = np.linalg.lstsq(np.array(rows), np.array(times), rcond=None)[0]
    return {shot: float(late) for shot, late in zip(SHOTS, fitted)}


def lateness_left(
        event: str, by_shot: dict[Shot, JsonDict], late: dict[Shot, float]) -> dict[Shot, float]:
    """How late each view's kink still is, in frames, once its clock is corrected."""
    corrected = {
        shot: by_shot[shot]["at_s"] * FRAMES_PER_SECOND - late[shot] for shot in SHOTS}
    sure_views = SEE_KEEPER_TOUCH if event == "keeper" else SHOTS
    mean = np.mean([corrected[shot] for shot in sure_views])
    return {shot: round(float(time - mean), 2) for shot, time in corrected.items()}


def try_clocks(recorded: Recorded, shift: dict[Shot, float], touch: Seconds) -> JsonDict:
    """How well the views agree with these clocks, and how far the ball is off its free flight."""
    four_views = meet_with_clocks(recorded, shift, touch)
    three_views = meet_with_clocks(recorded, shift, touch, (0, 8, 9))
    moves = np.array([
        three_views[time].place - met.place for time, met in four_views.items()
        if 0.035 < time < 0.185 and time in three_views and len(met.used) == 4
    ])
    return dict(
        miss_cm_middle_worst={
            "shot to keeper": middle_and_worst_miss(four_views, 0.015, 0.21),
            "after the keeper": middle_and_worst_miss(four_views, 0.25, 0.51),
        },
        leaving_shot_6_out_moves_the_ball_cm=rounded(100 * moves.mean(0), 1),
        off_the_flight_cm={
            "four views": off_flight_at_keeper(four_views),
            "shots 0, 8, 9 all the way": off_flight_at_keeper(three_views),
        },
    )


def middle_and_worst_miss(agreed: Agreed, start: Seconds, end: Seconds) -> list[float]:
    """The middle and the largest miss of the lines of sight between two times, cm."""
    misses = [
        miss for time, met in agreed.items() if start < time < end
        for _, miss in met.used.values()
    ]
    return [round(100 * float(np.median(misses)), 1), round(100 * float(max(misses)), 1)]


def off_flight_at_keeper(agreed: Agreed) -> dict[Seconds, float]:
    """How far the ball is off its free flight just before the keeper touches it, cm."""
    off = flight_check({time: met.place for time, met in agreed.items()}).off
    return {
        time: round(100 * float(np.linalg.norm(vector)), 1) for time, vector in off.items()
        if 0.15 < time < 0.23
    }


# ---- Stage `hold`: the same views throughout a touch

def hold() -> None:
    """The keeper's touch from the views that see all of it, and the three tests."""
    points = {point["t"]: point for point in load_goal_ball()}
    old = places_by_time(list(points.values()))
    recorded = load_recorded()
    shots = [
        shot for shot in SHOTS if all(shot in points[time]["shots"] for time in HELD_INSTANTS)]
    print("views in every point from 0.10 to 0.34 s:", shots)

    result = dict(views=shots)
    for label, with_new in (
            ("fixed views", True), ("fixed views, without the 28 new sightings", False)):
        early = meet_with_fixed_views(
            recorded, old, shots, EARLY_INSTANTS, KEEPER_TOUCH, HOLD_STRETCH, with_new)
        now = {time: place for time, place in old.items() if 0 <= time <= HOLD_STRETCH[1]}
        held = {time: met.place for time, met in early.items()}
        # The current points are printed beside both, to compare.
        for name, places in (("current points", now), (label, held)):
            result[name] = describe_bend(places)
            print(name, json.dumps(result[name]))

    agreed = meet_with_fixed_views(
        recorded, old, shots, HELD_INSTANTS, KEEPER_TOUCH, HOLD_STRETCH)
    print("the left-out views from these points, cm "
          "(their picture as it is, up to half a picture off)",
          {shot: middle_distance(recorded, agreed, shot) for shot in (6, 9)})
    result["step_cm"] = steps_where_views_change(agreed, old)
    result["other_touches"] = {
        name: hold_other_touch(name, time, recorded, points, old)
        for name, time in OTHER_TOUCHES.items()
    }
    tests = run_tests(result, agreed, points)
    result.update(tests=tests, applied=False)
    do_all_hold = all(test["ok"] for test in tests.values())
    print(json.dumps(tests), "ALL HOLD" if do_all_hold else "NOT APPLIED")
    write_json(OUT / "resync_hold.json", result, indent=1)


def describe_bend(places: BallPlaces) -> JsonDict:
    """How far some points are off their free flight, and where they put the keeper's contact."""
    flight = flight_check(places)
    contact_time, contact, apart, velocity_before, velocity_after = meet_at_touch(
        places, KEEPER_TOUCH)
    off_cm = {time: 100 * np.linalg.norm(vector) for time, vector in flight.off.items()}
    times = sorted(places)
    return dict(
        off_cm={time: round(float(off), 1) for time, off in off_cm.items() if 0.09 < time < 0.35},
        sure_cm={
            time: round(100 * sure, 1) for time, sure in flight.sure.items() if 0.09 < time < 0.23},
        scatter_cm=round(100 * flight.scatter, 1),
        largest_before_cm=round(
            max(off for time, off in off_cm.items() if 0.09 < time < KEEPER_TOUCH), 1),
        contact=dict(
            t=round(contact_time, 4),
            xyz=rounded(contact, 2),
            paths_apart_cm=round(100 * apart, 1),
            heading_climb_before=heading_and_climb(velocity_before),
            heading_climb_after=heading_and_climb(velocity_after),
            keeper=keeper_joints_near(contact, contact_time),
        ),
        heading_step_by_step={
            time: heading_and_climb(places[time] - places[time_before])[0]
            for time_before, time in zip(times, times[1:]) if 0.11 < time < 0.35
        },
    )


def heading_and_climb(velocity: Vector3D) -> list[float]:
    """Seen from above, the angle from straight at the goal; and the climb. Degrees."""
    into_pitch, along_goal, upwards = velocity
    heading = np.degrees(np.arctan2(-along_goal, -into_pitch))
    climb = np.degrees(np.arctan2(upwards, np.hypot(into_pitch, along_goal)))
    return [round(float(heading), 1), round(float(climb), 1)]


def keeper_joints_near(place: Point3D, seconds: Seconds) -> list[list[str | float]]:
    """The keeper's joints nearest a place at a time, as [name, metres]."""
    scene = read_json(ROOT / "live/out/scenes/seriea-pass-long.json")
    keeper = next(player for player in scene["players"] if player["role"] == "keeper")
    distances = known_only(joint_distances(body_between(keeper, seconds), place))
    return nearest_first(distances, JOINTS_LISTED)


def middle_distance(recorded: Recorded, agreed: Agreed, shot: Shot) -> float:
    """The middle distance of the points from the lines of sight of a view not used for them, cm."""
    distances = []
    for seconds, met in agreed.items():
        frame = int(round(own_frame(shot, seconds)))
        for sighting in recorded.sightings[shot].get(frame, [])[:1]:
            sight = sight_from(recorded.cameras[shot][frame], sighting)
            line = SightLine(sight["pos"], sight["ray"])
            distances.append(100 * distance_to_line(met.place, line))
    return round(float(np.median(distances)), 1)


def steps_where_views_change(agreed: Agreed, old: BallPlaces) -> dict[Seconds, list[float]]:
    """How far the points jump at both ends of the held stretch, cm for each axis; also printed."""
    steps = {}
    for seconds in (HELD_INSTANTS[0], HELD_INSTANTS[-1]):
        step = agreed[seconds].place - old[seconds]
        print("step where the set changes", seconds, "s:", np.round(100 * step, 1),
              "cm, in all %.1f" % (100 * np.linalg.norm(step)))
        steps[seconds] = rounded(100 * step, 1)
    return steps


def hold_other_touch(
        name: str, touch: Seconds, recorded: Recorded, points: dict[Seconds, JsonDict],
        old: BallPlaces) -> JsonDict:
    """The same rule at another touch: do the views change there, and does it move the touch?"""
    views = {time: point["shots"] for time, point in points.items()}
    if name == "trap":
        views = {**views_before_trap(), **views}
    near = {
        time: shots for time, shots in sorted(views.items()) if abs(time - touch) <= NEAR_TOUCH}
    sets = {tuple(shots) for shots in near.values()}
    print(name, "sets of views within 0.1 s:", sets)
    result = dict(sets=sorted(map(list, sets)))
    if len(sets) <= 1:  # none at all where the ball was not measured round the touch
        return result

    kept = [shot for shot in SHOTS if all(shot in shots for shots in near.values())]
    agreed = meet_with_fixed_views(
        recorded, old, kept, list(near), touch - JUST_BEFORE, OTHER_STRETCH)
    moved = {
        time: round(100 * float(np.linalg.norm(met.place - old[time])), 1)
        for time, met in agreed.items()
    }
    touch_before = meet_from_above(old, touch)
    touch_after = meet_from_above(
        {**old, **{time: met.place for time, met in agreed.items()}}, touch)
    print("  kept", kept, "points move, cm", moved, "touch at", touch_before, "->", touch_after)
    return dict(
        result, kept=kept, moved_cm=moved, touch_before=touch_before[0],
        touch_after=touch_after[0])


def views_before_trap() -> dict[Seconds, list[Shot]]:
    """{time: the views of the point} from the pass to the trap, in our numbers of the shots."""
    return {
        round(point["t"] + PASS_TIME, 4): sorted(TWIN[shot][0] for shot in point["views"])
        for point in read_json(OUT / "ball3d.json")["points"] if point["kind"] == "measured"
    }


def meet_from_above(places: BallPlaces, touch: Seconds) -> tuple[Seconds, Metres]:
    """When the paths before and after a touch come nearest seen from above, and how near.

    Straight lines on both sides: the same way for old and new points.
    """
    lines = []
    for start, end in (OTHER_BEFORE, OTHER_AFTER):
        times = np.array([
            time for time in sorted(places) if start <= time <= end])
        on_ground = np.array([places[time][:2] for time in times])
        lines.append(np.polyfit(times - touch, on_ground, 1))
    (velocity_before, place_before), (velocity_after, place_after) = lines
    since_touch = np.linspace(-MEETING_REACH, MEETING_REACH, FLAT_MEETING_STEPS)
    apart = np.outer(since_touch, velocity_before - velocity_after) + place_before - place_after
    gaps = np.linalg.norm(apart, axis=1)
    return float(touch + since_touch[int(np.argmin(gaps))]), float(gaps.min())


def run_tests(
        result: JsonDict, agreed: Agreed, points: dict[Seconds, JsonDict]) -> dict[str, JsonDict]:
    """The three tests set beforehand, each with its numbers and whether it holds."""
    departure = result["fixed views"]["largest_before_cm"]
    old_misses = []
    new_misses = []
    for time, point in points.items():
        if 0 <= time <= HOLD_STRETCH[1]:
            stored = list(point["miss_cm"].values())
            old_misses += stored
            if time in agreed:
                new_misses += [100 * miss for _, miss in agreed[time].used.values()]
            else:
                new_misses += stored
    old_miss = float(np.median(old_misses))
    new_miss = float(np.median(new_misses))
    time_moves = [
        abs(touch["touch_after"] - touch["touch_before"])
        for touch in result["other_touches"].values() if "touch_after" in touch
    ]
    largest_time_move = max(time_moves, default=0.0)
    return dict(
        departure=dict(
            cm=departure, limit=LARGEST_DEPARTURE_CM, ok=bool(departure <= LARGEST_DEPARTURE_CM)),
        miss=dict(
            cm=[old_miss, round(new_miss, 1)],
            ok=bool(new_miss - old_miss <= LARGEST_WORSENING_CM)),
        other_touches=dict(
            s=round(largest_time_move, 4), ok=bool(largest_time_move <= LARGEST_TIME_MOVE)),
    )
