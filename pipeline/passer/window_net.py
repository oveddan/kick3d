"""The ball from the shot to the post, into the net and off it, for clips without a long pass.

window_ball.py stops at the goal line. Here every picture from the shot to CLIP.last_net_time is
looked at again, with what the play itself says:

- the ball stays near its own path: within what it can travel since the last place found;
- two or more views must agree on one place, within goal_ball.py's limit;
- once over the line it is inside the goal, with a little slack;
- what passes near CLIP.not_the_ball, a thing known to lie beside the goal, is left out.

Besides the sightings that window_ball.py stored, those of motion_finder.py are used, which sees the
ball behind the net and as a streak. Nothing here is paid for, unless CLIP.ask_finders_in_net asks
the paid ball finders too, for a ball that lies still in the net or a net that moves with it.

The events come from the ball alone, by the touch rule of touches.py: a sudden change of its
velocity. The change nearest the goal line that leaves it at a post is "post", the next one "net".

Writes out/window_net.json, and puts its sightings into out/window_ball_seen.pkl.

    KICK3D_CLIP=yamal pipeline/workflow/.venv/bin/python -B pipeline/passer/window_net.py [again]

With `again` nothing is looked for: what the last run saw, kept in out/window_net_looks.pkl, is
placed with the cameras and clocks there are now. That is for cameras changed by fit_views.py.
"""
import json
import sys
from typing import NamedTuple

from shared import OUT, np, video
import back_ball
import ball
import goal_look
import touches
from clip import CLIP
from file_io import read_json, read_pickle, rounded, write_json, write_pickle
from goal_ball import (
    ROUNDS, Looks, Places, Solution, ball_path, describe_point, find_places)
from goal_look import (
    CONTACT_FRAME, LookInView, Sighting, agree, frame_at, seconds_after_contact, views_with_finds)
from motion_finder import NEIGHBOURS, Grey, find_moving_white, whiteness
from ptz_track import Camera
from scene_types import (
    BALL_RADIUS, FrameIndex, JsonDict, Metres, Point3D, Points3D, Seconds, Shot, Times)
from views import (
    FRAMES_PER_SECOND, SHOTS, CamerasByShot, SightLine, distance_to_line, load_cameras,
    speed_of, without_repeats)

LOOKS_FILE = OUT / "window_net_looks.pkl"  # everything seen, for `again`

# Every number below without another source was chosen by hand on the Lamine Yamal clip.

# ---- The goal, metres.
HALF_WIDTH = 3.66
BAR_HEIGHT = 2.44
POST_RADIUS = 0.06
NET_DEPTH = 2.6  # with the net pushed out
SLACK = 0.15

# ---- Following the ball.
FAST = 30.0  # m/s, as in back_ball.py
PLACE_ERROR = 0.3  # metres added to what it can travel, as in back_ball.py
REACH = 0.9  # metres round the expected place that are searched for movement
NEAR_FLIGHT = 0.4  # metres from the flight that window_ball.py found, while there is one
NEAR_CHAIN = 0.35  # metres a line of sight may pass from the first round's place, in the later ones
NEAR_OTHER_THING = 0.3
# Pictures after the shot where the search starts: in the one before, the ball is still on the foot.
FIRST_STEP = 2
STRAY = CLIP.ball_stray  # metres from the line between its neighbours: such a point is left out
HOLD_LONGEST = 0.1  # seconds: a longer hole is not filled

# ---- Events.
CORNER_APART = 0.6  # pictures: an event nearer than this to a measured point adds no point
AT_POST = 0.35  # metres from the post's middle to the ball's where the two paths meet
SIDE = 0.10  # seconds of path used on each side of an event
# The two paths are compared from this many seconds before the change to as many after it, at this
# many moments: half a millisecond apart.
MEETING_REACH = 0.03
MOMENTS_TRIED = 121


class Event(NamedTuple):
    """A sudden change in the ball's path."""

    time: Seconds
    place: Point3D
    change: touches.SpeedChange
    paths_apart: Metres  # how near the paths before and after come to each other


def main() -> None:
    """Follows the ball into the net, finds the events and writes the files."""
    cameras = load_cameras()
    first = read_json(OUT / "window_ball.json")
    searcher = Searcher(cameras, first["points"], "again" in sys.argv)
    seen, chain = searcher.follow()
    if not searcher.kept_looks:
        write_pickle(LOOKS_FILE, seen)
    print("calls", {finder.name: finder.calls for finder in searcher.finders}, searcher.errors)
    keep_near_chain(seen, chain)
    places = chain
    for _ in range(ROUNDS):
        places = find_places(seen, dict.fromkeys(SHOTS, 0.0), ball_path(places), chain, None)
    kept = without_strays(places)
    if CLIP.strays_leave_flight:
        strays = {step / FRAMES_PER_SECOND for step in places if step not in kept}
        first["points"] = [point for point in first["points"] if point["t"] not in strays]
    places = kept

    solution = Solution(places, dict.fromkeys(SHOTS, 0.0), None, None)
    before_shot = [point for point in first["points"] if point["t"] <= 0]
    measured = keep_first_points(first["points"], [
        describe_point(step, solution, seen[step]) for step in sorted(places)])
    events = find_events(measured)
    points = before_shot + fill_holes(before_shot[-1], measured, events)
    result = dict(points=points, events=events, facts=describe_run(measured, points))
    write_json(OUT / "window_net.json", result, indent=1)
    print(json.dumps(dict(events=events, facts=result["facts"])))

    stored = read_pickle(OUT / "window_ball_seen.pkl")
    stored["seen"].update(seen)
    write_pickle(OUT / "window_ball_seen.pkl", stored)


# ---- Following the ball

class Searcher:
    """Looks for the ball picture by picture, from the shot on."""

    def __init__(
            self, cameras: CamerasByShot, flight: list[JsonDict], again: bool = False) -> None:
        """flight: the points of window_ball.py; again: use what the last run saw."""
        self.cameras = cameras
        self.kept_looks = aimed_again(read_pickle(LOOKS_FILE), cameras) if again else {}
        self.last_step = int(CLIP.last_net_time * FRAMES_PER_SECOND)
        self.flight_times = np.array([point["t"] for point in flight])
        self.flight_places = np.array([point["xyz"] for point in flight])
        self.greys = {shot: self.read_greys(shot) for shot in SHOTS}
        self.known_finds = finds_by_frame(read_pickle(OUT / "window_ball_seen.pkl")["seen"])
        self.finders = (ball.Detector(goal_look.ANSWERS), ball.Sam(goal_look.ANSWERS))
        self.errors = []

    def read_greys(self, shot: Shot) -> dict[FrameIndex, Grey]:
        """All pictures of a shot that may be needed, as `whiteness` gives them."""
        first = frame_at(shot, 0) + NEIGHBOURS[0]
        last = frame_at(shot, CLIP.last_net_time) + NEIGHBOURS[-1]
        source = video()
        # One picture at a time: all of them in colour would fill the memory.
        return {
            frame: whiteness(source.grab([frame])[frame])
            for frame in range(first, last + 1) if frame in self.cameras[shot]}

    def follow(self) -> tuple[Looks, Places]:
        """What each view gave at every instant, and where the views roughly agree."""
        seen = {}
        chain = {}
        last_step, last_place = 0, self.flight_places[np.argmin(np.abs(self.flight_times))]
        for step in range(FIRST_STEP, self.last_step + 1):
            seconds = step / FRAMES_PER_SECOND
            is_flight = seconds <= self.flight_times[-1]
            guess = self.on_flight(seconds) if is_flight else last_place
            reach = NEAR_FLIGHT if is_flight else (
                PLACE_ERROR + FAST * (step - last_step) / FRAMES_PER_SECOND)
            seen[step] = self.look(step, guess, SHOTS if is_flight else CLIP.net_views)
            agreed = agree(
                views_with_finds(seen[step]), guess, reach, goal_look.ROUGH_LIMIT,
                is_allowed=None if is_flight else is_inside_goal)
            if agreed:
                chain[step] = agreed
                last_step, last_place = step, agreed.place
            print(step, "%.3f" % seconds, agreed and np.round(agreed.place, 2),
                  agreed and goal_look.misses_in_cm(agreed),
                  {shot: goal_look.short_finds(look) for shot, look in seen[step].items()},
                  flush=True)
        return seen, chain

    def on_flight(self, seconds: Seconds) -> Point3D:
        """Where window_ball.py has the ball, straight between its points."""
        return np.array([
            np.interp(seconds, self.flight_times, self.flight_places[:, axis])
            for axis in range(3)])

    def look(self, step: int, guess: Point3D, shots: tuple[Shot, ...]) -> dict[Shot, LookInView]:
        """The sightings of all finders in each view at one instant."""
        if self.kept_looks:
            return self.kept_looks[step]
        seconds = step / FRAMES_PER_SECOND
        looks = {}
        for shot in shots:
            frame = frame_at(shot, seconds)
            if frame not in self.greys[shot]:
                continue
            late = seconds_after_contact(shot, frame) - seconds
            found = find_moving_white(self.greys[shot], self.cameras[shot], frame, guess, REACH)
            found += self.known_finds.get((shot, frame), [])
            if CLIP.ask_finders_in_net and self.is_time_to_ask(step):
                # What a ball finder sees is a ball; what moves may be the net.
                found = self.ask_finders(shot, frame, guess) or found
            looks[shot] = LookInView(
                frame=frame, late=late, found=[each for each in found if not is_other_thing(each)])
        return looks


    def is_time_to_ask(self, step: int) -> bool:
        """Whether the ball finders are asked: after the flight, in every second picture."""
        return step / FRAMES_PER_SECOND > self.flight_times[-1] and step % 2 == 0

    def ask_finders(self, shot: Shot, frame: FrameIndex, guess: Point3D) -> list[Sighting]:
        """What the ball finders see round a place. Paid calls, unless the answer is kept."""
        picture = video().grab([frame])[frame]
        return back_ball.sightings(
            self.cameras[shot][frame], picture, guess, self.finders, self.errors) or []


def aimed_again(seen: Looks, cameras: CamerasByShot) -> Looks:
    """Stored looks with the lines of sight and the times that the cameras and clocks give now."""
    aimed = {}
    for step, looks in seen.items():
        aimed[step] = {}
        for shot, look in looks.items():
            if look["frame"] not in cameras[shot]:
                continue  # its cameras were left out there (fit_views.py)
            camera = cameras[shot][look["frame"]]
            frame = without_repeats(shot, look["frame"])
            late = ((frame - CONTACT_FRAME[shot]) * speed_of(shot) - step) / FRAMES_PER_SECOND
            found = [aim(sighting, camera) for sighting in look["found"]]
            aimed[step][shot] = {**look, "late": late, "found": found}
    return aimed


def aim(sighting: Sighting, camera: Camera) -> Sighting:
    """A sighting with the line of sight of another camera."""
    ray = camera.rays(np.array(sighting["xy"], float)[None])[0]
    return {**sighting, "pos": camera.position, "ray": ray / np.linalg.norm(ray)}


def finds_by_frame(seen: Looks) -> dict[tuple[Shot, FrameIndex], list[Sighting]]:
    """The ball finders' sightings that are already stored, by shot and frame."""
    return {
        (shot, look["frame"]): [each for each in look["found"] if each["by"] != "motion"]
        for looks in seen.values() for shot, look in looks.items()}


def is_other_thing(sighting: Sighting) -> bool:
    """Whether a line of sight passes the thing that is known not to be the ball."""
    return CLIP.not_the_ball is not None and distance_to_line(
        np.array(CLIP.not_the_ball), SightLine(sighting["pos"], sighting["ray"])) < NEAR_OTHER_THING


def is_inside_goal(place: Point3D) -> bool:
    """Whether a place is behind the line, between the posts, under the bar and before the net."""
    into_pitch, along_line, height = place
    return bool(
        -NET_DEPTH - SLACK < into_pitch < 2 * SLACK + CLIP.rolls_out_of_goal
        and abs(along_line) < HALF_WIDTH + SLACK
        and -SLACK < height < BAR_HEIGHT + SLACK)


def keep_near_chain(seen: Looks, chain: Places) -> None:
    """Leaves each view the one sighting nearest to where the first round has the ball."""
    for step, agreed in chain.items():
        for look in seen[step].values():
            by_distance = sorted(
                (distance_to_line(agreed.place, SightLine(each["pos"], each["ray"])), number)
                for number, each in enumerate(look["found"]))
            look["found"] = [
                look["found"][number] for distance, number in by_distance[:1]
                if distance < NEAR_CHAIN]


def without_strays(places: Places) -> Places:
    """The places without those far off the line between their neighbours, the worst one first."""
    kept = dict(places)
    while True:
        steps = sorted(kept)
        off_line = {
            step: float(np.linalg.norm(kept[step].place - between(kept, before, step, after)))
            for before, step, after in zip(steps, steps[1:], steps[2:])}
        worst = max(off_line, key=off_line.get)
        if off_line[worst] < STRAY:
            return kept
        print("left out", worst, "%.2f m off the line between its neighbours" % off_line[worst])
        del kept[worst]


def between(places: Places, before: int, step: int, after: int) -> Point3D:
    """The place at a step on the straight line between two others."""
    share = (step - before) / (after - before)
    return places[before].place * (1 - share) + places[after].place * share


# ---- Events

def find_events(measured: list[JsonDict]) -> list[JsonDict]:
    """"post" and "net", as far as the ball's path shows them."""
    times, places = touches.ball_arrays(measured)
    window = CLIP.net_event_window
    changes = touches.strongest_changes(
        touches.speed_changes(times, places, window), window, touches.SPEED_CHANGE_LIMIT)
    side = min(SIDE, window)
    found = [meeting(times, places, change, side) for change in changes]
    for event in found:
        print("change of path at %.3f s: %.1f m/s at" % (event.time, event.change.size),
              rounded(event.place, 2), "paths %.0f cm apart" % (100 * event.paths_apart))
    named = []
    for event in found:
        at_post = np.hypot(event.place[0], abs(event.place[1]) - HALF_WIDTH - POST_RADIUS)
        # If the clip has no bounce among its events, a low change on the way stays without a name.
        on_grass = touches.is_bounce(event.change, float(event.place[2]))
        off_line = event.place[0] > AT_POST or (
            event.place[0] < -BALL_RADIUS and CLIP.bounces_in_goal)
        if "bounce" in CLIP.ball_events and off_line and on_grass:
            named.append(describe_event("bounce", event))
        elif at_post < AT_POST and "post" not in [each["name"] for each in named]:
            named.append(describe_event("post", event))
        elif event.place[0] < -BALL_RADIUS:
            named.append(describe_event("net", event))
            break
    return named


def meeting(
        times: Times, places: Points3D, change: touches.SpeedChange, side: Seconds = SIDE) -> Event:
    """Where the paths before and after a change come nearest each other: the touch itself."""
    is_before = (times < change.time) & (times >= change.time - side)
    is_after = (times > change.time) & (times <= change.time + side)
    moments = change.time + np.linspace(-MEETING_REACH, MEETING_REACH, MOMENTS_TRIED)
    before, after = (
        np.array([touches.fit_free_flight(times[chosen], places[chosen], moment).place
                  for moment in moments])
        for chosen in (is_before, is_after))
    apart = np.linalg.norm(before - after, axis=1)
    nearest = int(np.argmin(apart))
    return Event(
        float(moments[nearest]), (before[nearest] + after[nearest]) / 2, change,
        float(apart[nearest]))


def describe_event(name: str, event: Event) -> JsonDict:
    """One event for the JSON file."""
    return dict(
        name=name, t=round(event.time, 3), xyz=rounded(event.place, 2),
        velocity_before=rounded(event.change.velocity_before, 1),
        velocity_after=rounded(event.change.velocity_after, 1),
        change_ms=round(event.change.size, 1), paths_apart_cm=round(100 * event.paths_apart, 1))


# ---- The points

def fill_holes(
        at_shot: JsonDict, measured: list[JsonDict], events: list[JsonDict]) -> list[JsonDict]:
    """The measured points, with short holes filled by straight lines marked "fitted".

    A hole with an event in it is filled by way of the event's place, so no line cuts the corner.
    """
    corners = [
        dict(t=event["t"], xyz=event["xyz"], kind="fitted") for event in events
        if all(abs(event["t"] - point["t"]) > CORNER_APART / FRAMES_PER_SECOND
               for point in measured)]
    known = sorted([at_shot, *measured, *corners], key=lambda point: point["t"])
    filled = []
    for before, after in zip(known, known[1:]):
        gap = after["t"] - before["t"]
        count = int(round(gap * FRAMES_PER_SECOND))
        for number in range(1, count if gap <= HOLD_LONGEST else 0):
            share = number / count
            place = np.array(before["xyz"]) * (1 - share) + np.array(after["xyz"]) * share
            filled.append(dict(
                t=round(before["t"] + share * gap, 4), xyz=rounded(place, 3), kind="fitted"))
    return sorted([*measured, *corners, *filled], key=lambda point: point["t"])


def keep_first_points(first: list[JsonDict], new: list[JsonDict]) -> list[JsonDict]:
    """The points window_ball.py measured after the shot, and the new ones at the other instants.

    The ball finders place the ball a little better than movement does, where they see it.
    """
    points = {
        point["t"]: point for point in first if point["t"] > 0 and point["kind"] != "fitted"}
    for point in new:
        points.setdefault(point["t"], point)
    return [points[seconds] for seconds in sorted(points)]


def describe_run(measured: list[JsonDict], points: list[JsonDict]) -> JsonDict:
    """How the ball was measured after the shot."""
    misses = [miss for point in measured for miss in point["miss_cm"].values()]
    return dict(
        measured=len(measured),
        fitted=sum(point["kind"] == "fitted" for point in points if point["t"] > 0),
        first=measured[0]["t"],
        last=measured[-1]["t"],
        miss_cm_middle=round(float(np.median(misses)), 1),
        miss_cm_worst=max(misses),
    )


if __name__ == "__main__":
    main()
