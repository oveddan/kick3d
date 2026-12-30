"""The ball from the start of the window to the net, for clips without a long pass, and the clocks.

It only puts together the steps made for Serie A: back_ball.py's search back from the shot,
goal_look.py's search after it, and goal_ball.py's 3D. One free flight after the shot, with a clock
shift for each view, gives the clocks: the ball goes 40 cm in a picture there, so a small shift
shows. The clocks in out/clocks.json are replaced with these.

Paid calls through the key helper; answers are kept in out/back_cache and out/ball_goal_cache.
Writes out/window_ball.json and out/window_ball_seen.pkl, and changes out/clocks.json.

    KICK3D_CLIP=yamal KICK3D_KEYHELPER=http://127.0.0.1:8796 \\
        pipeline/workflow/.venv/bin/python -B pipeline/passer/window_ball.py [again]

With `again` nothing is looked for: what the last run saw, kept in out/window_ball_looks.pkl, is
placed with the cameras and clocks there are now. That is for cameras changed by fit_views.py.
"""
import json
import sys

from shared import OUT, np, video
import back_ball
import ball
import goal_look
import touches
import window_net
from clip import CLIP
from file_io import read_json, read_pickle, rounded, write_json, write_pickle
from flight import path as flight_path
from goal_ball import (
    FLIGHT_STEPS, FREE_END, FREE_START, SPARE_BEFORE, Looks, Solution, crossing_time,
    describe_point, in_pictures, place_on, solve)
from scene_types import JsonDict, Point3D, Seconds, Shot
from views import FRAMES_PER_SECOND, SightLine, distance_to_line, frames_late, load_cameras

# Metres a line of sight may pass from the fitted flight; chosen by hand. The views' clocks may still
# be a picture out when it is used, and the ball goes 40 cm in a picture.
NEAR_FLIGHT = 0.8
AFTER_KICK = 0.2  # seconds of flight before and after the kick that tell where it was
CURVE_DEGREE = 3  # of the curve that fills the gaps in the flight


LOOKS_FILE = OUT / "window_ball_looks.pkl"  # everything seen, for `again`


def main() -> None:
    """Looks for the ball before and after the shot, solves its path and the clocks."""
    cameras = load_cameras()
    if "again" in sys.argv:
        run = read_pickle(LOOKS_FILE)
        run["seen"] = window_net.aimed_again(run["seen"], cameras)
    else:
        run = look_everywhere(cameras)
        write_pickle(LOOKS_FILE, run)
    write_pickle(OUT / "window_ball_seen.pkl", run)
    seen = run["seen"]
    solution = solve(seen)
    points = [
        describe_point(step, solution, seen[step])
        for step in sorted(seen) if step in solution.places]
    filled, flight_facts = fill_flight(points)
    write_json(OUT / "window_ball.json", dict(
        points=filled, facts=dict(describe_run(seen, solution, points), **flight_facts)), indent=1)
    write_clocks(solution)


def look_everywhere(cameras: back_ball.CamerasByShot) -> JsonDict:
    """What each view gave in the whole window (`seen`), the paid calls, and the errors."""
    errors = []
    seen_before, calls_before_shot = look_before_shot(cameras, errors)
    seen_after, calls_after_shot = look_after_shot(cameras, errors)
    seen = {**seen_before, **seen_after}
    calls = dict(before_the_shot=calls_before_shot, after_the_shot=calls_after_shot)
    print("calls in this run", calls, "errors", sorted(set(errors)))

    solution = solve(seen)
    seen, calls["along_the_flight"] = look_along_flight(cameras, seen, solution, errors)
    print("calls along the flight", calls["along_the_flight"])
    return dict(seen=seen, calls=calls, errors=errors)


def look_before_shot(cameras: back_ball.CamerasByShot, errors: list[str]) -> tuple[Looks, JsonDict]:
    """What each view gave from the shot back to the start of the window, and the paid calls."""
    finders = (ball.Detector(back_ball.ANSWERS), ball.Sam(back_ball.ANSWERS))
    eyes = back_ball.Eyes(video(), cameras, finders, errors)
    back_to = CLIP.earliest if CLIP.first_search_to is None else CLIP.first_search_to
    first_step = int(np.ceil(back_to * FRAMES_PER_SECOND))
    steps = list(range(-back_ball.STEP, first_step, -back_ball.STEP))
    seen, _ = back_ball.search_back(eyes, steps, goal_look.LAUNCH_PLACE)
    # goal_ball.py wants an empty list, not None, where the ball is outside the picture.
    for looks in seen.values():
        for look in looks.values():
            look["found"] = look["found"] or []
    return seen, count_calls(finders)


def look_after_shot(cameras: goal_look.CamerasByShot, errors: list[str]) -> tuple[Looks, JsonDict]:
    """What each view gave from the shot to the net, and the paid calls."""
    finders = (ball.Detector(goal_look.ANSWERS), ball.Sam(goal_look.ANSWERS))
    pictures = goal_look.read_pictures(video())

    def look(seconds: Seconds, guess: Point3D) -> dict[Shot, goal_look.LookInView]:
        return goal_look.look_in_all_views(
            cameras, pictures, finders, seconds, guess, errors, calls_before=0)

    return goal_look.follow_after_shot(look), count_calls(finders)


def look_along_flight(
        cameras: goal_look.CamerasByShot, seen: Looks, solution: Solution,
        errors: list[str]) -> tuple[Looks, JsonDict]:
    """Looks again after the free stretch, where the fitted flight carries on to.

    The first search can lose the ball near the goal and stay on something else white. Sightings
    after the shot that pass further than NEAR_FLIGHT from the flight are taken out.
    Returns all looks, those before the shot unchanged, and the paid calls.
    """
    finders = (ball.Detector(goal_look.ANSWERS), ball.Sam(goal_look.ANSWERS))
    pictures = goal_look.read_pictures(video())
    kept = {step: looks for step, looks in seen.items() if step <= 0}
    for step in goal_look.steps_after_shot()[1:]:
        seconds = step / FRAMES_PER_SECOND
        looks = seen[step]
        if CLIP.bounce_time is not None and seconds < FREE_START:
            kept[step] = looks  # the fitted flight begins after the bounce
            continue
        place = place_on_flight(solution, seconds)
        if seconds > FREE_END:
            looks = goal_look.look_in_all_views(
                cameras, pictures, finders, seconds, place, errors, calls_before=0)
        kept[step] = {
            shot: {**look, "found": sightings_near(look["found"], place)}
            for shot, look in looks.items()}
    return kept, count_calls(finders)


def points_at_shot(points: list[JsonDict]) -> list[JsonDict]:
    """The kick itself, for a clip in which no two views agree on the ball at time 0.

    The touch rule (touches.py) gives the instant and the place where the paths before and after it
    meet, which can be a picture off time 0. Returns that corner and the point at 0, both "fitted".
    """
    times, places = touches.ball_arrays(points)
    changes = touches.strongest_changes(
        touches.speed_changes(times, places, touches.WINDOW), touches.WINDOW,
        touches.SPEED_CHANGE_LIMIT)
    change = min(changes, key=lambda change: abs(change.time))
    kick = window_net.meeting(times, places, change._replace(time=0.0), side=AFTER_KICK)
    after = (times > 0) & (times <= AFTER_KICK)
    at_zero = touches.fit_free_flight(times[after], places[after], 0.0).place
    print("the kick by the ball's path: %.3f s at" % kick.time, rounded(kick.place, 2),
          "paths %.0f cm apart" % (100 * kick.paths_apart))
    return [
        dict(t=round(kick.time, 4), xyz=rounded(kick.place, 3), kind="fitted"),
        dict(t=0.0, xyz=rounded(at_zero, 3), kind="fitted")]


def place_on_flight(solution: Solution, seconds: Seconds) -> Point3D:
    """Where the free flight fitted by goal_ball.py is at an instant, also before or after it."""
    # The fitted flight starts SPARE_BEFORE before the free stretch; steps back are negative.
    since_start = seconds - FREE_START + SPARE_BEFORE
    return flight_path(solution.flight[:10], np.array([0.0, since_start]), FLIGHT_STEPS)[-1]


def sightings_near(found: list[goal_look.Sighting], place: Point3D) -> list[goal_look.Sighting]:
    """The sightings whose line of sight passes close enough to a place."""
    return [
        sighting for sighting in found
        if distance_to_line(place, SightLine(sighting["pos"], sighting["ray"])) < NEAR_FLIGHT]


def fill_flight(points: list[JsonDict]) -> tuple[list[JsonDict], JsonDict]:
    """Fills the pictures of the flight without a measured point, and ends it at the goal line.

    A curve through the measured points gives the place, and `kind` is then "fitted", not
    "measured". Up to where the curve leaves the ball's place at the shot, the ball stays there.
    Before a bounce on the way nothing is filled in here: window_net.py does it.
    Returns all points in order of time, and what the curve says.
    """
    # Points beyond the goal line are not the flight: the net has the ball there.
    is_in_goal = points[-1]["xyz"][0] < 0
    flight_end = FREE_END if is_in_goal or CLIP.bounce_time is not None else np.inf
    in_flight = [point for point in points if FREE_START <= point["t"] <= flight_end]
    at_shot = next((point for point in points if point["t"] == 0), None)
    if at_shot is None:
        points = sorted([*points, *points_at_shot(points)], key=lambda point: point["t"])
        at_shot = next(point for point in points if point["t"] == 0)
    times = np.array([point["t"] for point in in_flight])
    places = np.array([point["xyz"] for point in in_flight])
    curve = [np.poly1d(np.polyfit(times, places[:, axis], CURVE_DEGREE)) for axis in range(3)]
    misses = np.linalg.norm(
        np.stack([axis_curve(times) for axis_curve in curve], 1) - places, axis=1)
    if CLIP.bounce_time is None:
        leaves_foot = crossing_time(curve[0] - at_shot["xyz"][0], 0.0, (-FREE_START, FREE_START))
        first_step = 0
    else:
        leaves_foot = float(times[0])
        first_step = int(np.ceil(leaves_foot * FRAMES_PER_SECOND))
    # The ball may fly on behind the line before the net has it, so the line is looked for from the
    # start of the flight.
    line_time = crossing_time(curve[0], 0.0, (float(times[0]), CLIP.last_ball_time))

    filled = {point["t"]: point for point in points}
    last_step = int(line_time * FRAMES_PER_SECOND)
    steps = range(first_step, last_step + 1)
    for seconds in [step / FRAMES_PER_SECOND for step in steps] + [line_time]:
        place = place_on(curve, seconds) if seconds > leaves_foot else at_shot["xyz"]
        filled.setdefault(round(seconds, 4), dict(
            t=round(seconds, 4), xyz=place, kind="fitted"))
    facts = dict(
        fitted=len(filled) - len(points),
        curve_miss_cm=[round(100 * float(each), 1) for each in (np.median(misses), misses.max())],
        last_measured=in_flight[-1]["t"],
        goal_line=dict(t=round(line_time, 3), xyz=place_on(curve, line_time), kind="fitted"),
        leaves_foot_s=round(leaves_foot, 3),
        speed_at_first_flight_point_ms=round(float(np.linalg.norm([
            np.polyder(axis_curve)(times[0]) for axis_curve in curve])), 1),
    )
    print(json.dumps(facts))
    return [filled[seconds] for seconds in sorted(filled)], facts


def count_calls(finders: tuple[goal_look.Finder, ...]) -> JsonDict:
    """The paid calls of each finder in this run."""
    return {finder.name: finder.calls for finder in finders}


def describe_run(seen: Looks, solution: Solution, points: list[JsonDict]) -> JsonDict:
    """How many instants were measured, how well the views agree, and the clocks."""
    misses = [miss for point in points for miss in point["miss_cm"].values()]
    facts = dict(
        instants=len(seen),
        measured=len(points),
        first=points[0]["t"],
        last=points[-1]["t"],
        miss_cm_middle=round(float(np.median(misses)), 1),
        miss_cm_worst=max(misses),
        clock_shift_pictures=in_pictures(solution.clock_shifts),
        one_flight_misses_cm=solution.flight_misses,
        not_measured_at=[
            round(step / FRAMES_PER_SECOND, 3) for step in sorted(seen)
            if step not in solution.places],
    )
    print(json.dumps(facts))
    return facts


def write_clocks(solution: Solution) -> None:
    """Replaces the clocks in out/clocks.json with those of the flying ball."""
    path = OUT / "clocks.json"
    before = read_json(path)
    from_joints = before.get("from_joints", before)  # kept as it is on a second run
    late = {
        shot: frames_late(shot) - seconds * FRAMES_PER_SECOND
        for shot, seconds in solution.clock_shifts.items()}
    print("late, frames", {shot: round(frames, 2) for shot, frames in late.items()})
    write_json(path, dict(
        late=late, how="the flying ball (window_ball.py)", from_joints=from_joints), indent=1)


if __name__ == "__main__":
    main()
