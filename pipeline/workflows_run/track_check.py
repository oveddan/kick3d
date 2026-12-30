"""kick3d-ball-track on the Serie A goal, against what the scripts in pipeline/passer/ made of the same
sightings.

Of pipeline/passer/ nothing is run again but its reading of stored answers. No paid finder calls.

    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/track_check.py input
        collects out/ball_track_input.json (reads the video; a finder answer that is not stored is
        an error)
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/track_check.py local [FOLDER]
        the definition on this laptop, compared. FOLDER: with copies of the two files it is
        compared with
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
            pipeline/workflows_run/track_check.py hosted
        one hosted call, compared with the local answer
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/track_check.py fixture
        the shot to the net, and this laptop's answer to it: tests/workflow_fixtures/ball_track.json

Times are seconds on the scene's clock: 0 is when the scorer's foot meets the ball. Positions are
metres on the pitch. "Pictures" counts pictures from the pass (negative before it) or, after the
trap, from the shot; "frame" is the number of a picture in the video.
"""
import json
import pickle
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from blocks_track import BallPoint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True

DEFINITION_FILE = HERE / "hosted/kick3d-ball-track.json"
OUT = HERE / "out"
INPUT_FILE = OUT / "ball_track_input.json"
LOCAL_ANSWER_FILE = OUT / "ball_track_local.json"
HOSTED_ANSWER_FILE = OUT / "ball_track_hosted.json"
FIXTURE_FILE = ROOT.parent / "tests/workflow_fixtures/ball_track.json"
SCENES = ROOT / "live/out/scenes"
PASSER_OUT = ROOT / "passer/out"

# ---- the pictures and the ball in them, as pipeline/passer/ball3d.py and back_ball.py have them, where the
# limits were chosen by hand; no measurement behind them is recorded
FRAME_WIDTH, FRAME_HEIGHT = 1920, 1080      # pixels of the video
BALL_DIAMETER = 0.22                        # metres
LEAST_CONFIDENCE = 0.3                      # of a finder, for something to count as the ball
SHORTEST_FIND = 0.5                         # ball diameters
LONGEST_FIND = 4.5                          # ball diameters: a moving ball is a long streak
LONGEST_FIND_EXTRA = 6                      # pixels more, for a very small ball
ROUGH_POINT_ERROR = 0.3                     # metres a rough point can be off
FLIGHT_SECONDS, FLIGHT_STEPS = 3.0, 1500    # how far and how finely the stored flight is followed
SPARE_PICTURES = 2                          # wanted before the pass and after the trap
SAME_CAMERA_AS = {2: 8, 3: 6}               # shots 2 and 3 of ball3d.py are the recordings of 8
                                            # and 6: one name for each camera

# ---- the clip in the fixture: from just before the shot into the net, seconds
FIXTURE_INSTANTS = (-0.2, 1.7)
FIXTURE_PICTURES = (-0.22, 1.75)            # a little wider: the end instants need their pictures

# ---- the comparison
STRETCHES = (                               # (after, up to, name), seconds
    (-9, 9, "all"),
    (-9, -3.38, "before the pass"),
    (-3.38, -0.605, "pass to trap"),
    (-0.605, 9, "trap to net"))
CM_PER_METRE = 100
FURTHEST_SHOWN = 14                         # rows

# ---- kinds of values
Row = dict[str, Any]                        # JSON, or a find or a sighting as pipeline/passer/ has them
Image = NDArray[np.uint8]                   # shape (height, width, 3), a whole picture of the video
FloatArray = NDArray[np.float64]            # its shape and unit are said where it is used
FromPasser = Any                            # a video, a camera or a finder of pipeline/passer/, which has no
                                            # types and is not importable before `prepare_passer`


class Distance(NamedTuple):
    """How far apart the two tracks are at one instant."""
    time: float                 # seconds
    apart: float                # centimetres
    kind: str                   # of our point: "measured" or "fitted"
    their_kind: str             # of the scripts' point
    views: list[str]            # that our point is made from


# ---- input: every find the scripts looked at, as lines of sight on one clock
def collect() -> None:
    """Write out/ball_track_input.json: the sightings and the instants of all three stretches.

    Ends the program without writing if a finder answer is not stored.
    """
    not_stored = prepare_passer()
    from shared import video
    errors: list[str] = []
    film = video()

    rows, instants = before_the_pass(film, errors)
    print("before the pass", len(rows), "rows; not stored", len(not_stored))
    flight_rows, flight_instants = pass_to_trap(film)
    print("pass to trap", len(flight_rows), "rows; not stored", len(not_stored))
    goal_rows, goal_instants = trap_to_net()

    rows = rows + flight_rows + goal_rows
    instants = instants + flight_instants + goal_instants
    find_count = sum(len(row["finds"]) for row in rows)
    print("trap to net", len(goal_rows), "rows;", len(instants), "instants;",
          find_count, "finds; not stored", len(not_stored), errors)
    if not_stored:
        raise SystemExit("some finder answers are not stored")
    write_input(rows, instants)


def prepare_passer() -> list[int]:
    """Load the scripts of pipeline/passer/ and make their ball finders fail where they would ask.

    Returns a list that gets one entry for every answer that was wanted and is not stored.
    """
    sys.path.insert(0, str(ROOT / "passer"))
    import shared  # noqa: F401  (first: it makes the folder of ball.py importable)
    import ball

    not_stored: list[int] = []

    def refuse(*_: object, **__: object) -> None:
        """In place of a paid call."""
        not_stored.append(1)
        raise RuntimeError("not stored")
    ball.Detector.ask = refuse
    ball.client.request = refuse
    return not_stored


def finders_reading(folder: Path) -> tuple[FromPasser, FromPasser]:
    """Our ball detector and SAM 3, both answering from this folder of stored answers."""
    import ball
    return ball.Detector(folder), ball.Sam(folder)


def sighting_row(shot: int, time: float, finds: list[Row], frame: int) -> Row:
    """One row of the definition's input (and `frame`, which the definition does not use).

    finds: [{pos, ray, conf, by, ...}] of this picture, as pipeline/passer/ has them. A picture in which
    nothing was found stays in: it is still that view's picture nearest the instant.
    """
    position = np.round(finds[0]["pos"], 4).tolist() if finds else None
    rays = [dict(ray=np.round(find["ray"], 7).tolist(), conf=round(float(find["conf"]), 3),
                 by=find["by"]) for find in finds]
    return dict(shot=shot, frame=frame, t=round(float(time), 5), pos=position, finds=rays)


def write_input(rows: list[Row], instants: list[float]) -> None:
    """Write the definition's input, in order of time."""
    OUT.mkdir(exist_ok=True)
    given = dict(sightings=sorted(rows, key=lambda row: (row["t"], row["shot"])),
                 instants=sorted(round(time, 4) for time in instants))
    text = json.dumps(given, separators=(",", ":"))
    INPUT_FILE.write_text(text)
    print("wrote out/ball_track_input.json", len(text), "characters")


# ---- the first stretch: back_ball.py
def before_the_pass(film: FromPasser, errors: list[str]) -> tuple[list[Row], list[float]]:
    """The search of back_ball.py, backwards from the pass, repeated on its stored answers.

    errors: the search adds to it what went wrong. Returns (sightings, instants).
    """
    import back_ball
    from flight import FPS

    cameras = back_ball.load()
    finders = finders_reading(PASSER_OUT / "back_cache")
    instant_count = json.loads((PASSER_OUT / "back_ball.json").read_text())["facts"]["instants"]
    scene = json.loads((SCENES / "seriea-pass.json").read_text())
    last_position = np.array(scene["ball"][0]["xyz"])       # the ball at the pass
    last_pictures = 0
    rows, instants = [], []
    for step in range(1, instant_count + 1):
        pictures = -back_ball.STEP * step
        found, new_rows = look_back(film, cameras, pictures, last_position, finders, errors)
        rows += new_rows
        instants.append(pictures / FPS + back_ball.ZERO)
        # the search goes on where the views meet, if the ball can have come from there
        reach = ROUGH_POINT_ERROR + back_ball.FAST * (last_pictures - pictures) / FPS
        meeting = back_ball.agree(found, last_position, reach, back_ball.ROUGH)
        if meeting:
            last_position, last_pictures = meeting[0], pictures
    return rows, instants


def look_back(film: FromPasser, cameras: dict[int, dict[int, FromPasser]], pictures: int,
              near: FloatArray, finders: tuple[FromPasser, FromPasser],
              errors: list[str]) -> tuple[dict[int, list[Row]], list[Row]]:
    """What all views see of the ball near a position, so many pictures from the pass.

    cameras: {shot: {frame: camera}}.
    Returns ({shot: its finds} for the shots that found something, a row for each picture there is).
    """
    import back_ball
    from flight import FPS

    found, rows = {}, []
    for shot in back_ball.SHOTS:
        frame, late = back_ball.picture(shot, pictures)
        image = film.grab([frame]).get(frame) if frame in cameras[shot] else None
        if image is None:
            continue
        camera = cameras[shot][frame]
        finds = back_ball.sightings(camera, image, near, finders, errors) or []
        rows.append(sighting_row(shot, pictures / FPS + late + back_ball.ZERO, finds, frame))
        if finds:
            found[shot] = finds
    return found, rows


# ---- the second stretch: ball3d.py
def pass_to_trap(film: FromPasser) -> tuple[list[Row], list[float]]:
    """The crops of ball3d.py round its stored flight. Returns (sightings, instants)."""
    from back_ball import ZERO
    from flight import FPS, VIEWS

    with open(PASSER_OUT / "joint.pkl", "rb") as file:
        fitted_cameras = pickle.load(file)
    flight_seconds, flight_positions = stored_flight()
    finders = finders_reading(PASSER_OUT / "ball_cache")
    points = json.loads((PASSER_OUT / "ball3d.json").read_text())["points"]
    pictures = [round(point["t"] * FPS) for point in points]
    rows = []
    for shot in VIEWS:
        rows += look_along_flight(film, fitted_cameras, shot, pictures, flight_seconds,
                                  flight_positions, finders)
    return rows, [count / FPS + ZERO for count in pictures]


def stored_flight() -> tuple[FloatArray, FloatArray]:
    """The flight fitted from the pass to the trap: seconds after the pass, and at each of them
    the position (metres, a row a time)."""
    from flight import path
    flight = np.array(json.loads((PASSER_OUT / "flight_z.json").read_text())["z"])
    seconds = np.linspace(0, FLIGHT_SECONDS, FLIGHT_STEPS)
    return seconds, path(flight, seconds, FLIGHT_STEPS)


def look_along_flight(film: FromPasser, fitted_cameras: Any, shot: int, pictures: list[int],
                      flight_seconds: FloatArray, flight_positions: FloatArray,
                      finders: tuple[FromPasser, FromPasser]) -> list[Row]:
    """What one shot sees of the ball in flight, a row for each picture with the ball inside it.

    fitted_cameras: the content of joint.pkl, handed on as it is.
    """
    from back_ball import ZERO
    from cameras import PASS
    from clocks import late
    from flight import FPS, TRAP
    from person import window_cameras

    cameras = window_cameras(film, fitted_cameras, shot, PASS[shot], SPARE_PICTURES,
                             TRAP + SPARE_PICTURES)
    frames = [PASS[shot] + count for count in pictures]
    images = film.grab([frame for frame in frames if frame in cameras])
    rows = []
    for count, frame in zip(pictures, frames):
        if frame not in images:
            continue
        since_pass = (count + late(shot)) / FPS
        in_flight = max(0, since_pass)
        position = np.array([np.interp(in_flight, flight_seconds, flight_positions[:, axis])
                             for axis in range(3)])
        finds = finds_near(images[frame], cameras[frame], position, finders)
        if finds is not None:
            name = SAME_CAMERA_AS.get(shot, shot)
            rows.append(sighting_row(name, since_pass + ZERO, finds, frame))
    return rows


def finds_near(image: Image, camera: FromPasser, position: FloatArray,
               finders: tuple[FromPasser, FromPasser]) -> list[Row] | None:
    """What the finders see of the ball in a small crop round where it should be.

    Returns [{pos, ray, conf, by, off}], `off` being metres from that position; None if the
    position is outside the picture.
    """
    import ball3d
    expected = camera.project(position[None])[0]
    ball_width = float(camera.focal * BALL_DIAMETER / camera.depth(position[None])[0])     # pixels
    is_inside = (expected > 0).all() and expected[0] < FRAME_WIDTH and expected[1] < FRAME_HEIGHT
    if not is_inside:
        return None
    crop, corner = crop_round(image, expected, ball3d.HALF)
    finds = []
    for finder in finders:
        finds += finds_of(finder, crop, corner, camera, expected, ball_width)
        # the second finder is asked only where the first gave nothing the script took
        if any(find["off"] < ball3d.NEAR for find in finds):
            break
    return finds


def crop_round(image: Image, centre: FloatArray, half_width: int) -> tuple[Image, tuple[int, int]]:
    """A square cut out round a pixel, moved inside the picture where it would stick out.

    Returns (the crop, its left and top in the picture).
    """
    width = 2 * half_width
    furthest_corner = [FRAME_WIDTH - width, FRAME_HEIGHT - width]
    left, top = (int(value) for value in np.clip(centre - half_width, 0, furthest_corner))
    return image[top:top + width, left:left + width], (left, top)


def finds_of(finder: FromPasser, crop: Image, corner: tuple[int, int], camera: FromPasser,
             expected: FloatArray, ball_width: float) -> list[Row]:
    """What one finder sees in a crop that is sure enough and has a ball's size: see `finds_near`.

    corner: left and top of the crop in the picture; ball_width: pixels.
    """
    longest = LONGEST_FIND * ball_width + LONGEST_FIND_EXTRA
    finds = []
    for outline, confidence in finder.masks(crop.copy()):
        corners = np.array(outline, float)
        lowest, highest = corners.min(0), corners.max(0)
        centre = (lowest + highest) / 2 + corner            # now in pixels of the whole picture
        has_ball_size = SHORTEST_FIND * ball_width < max(highest - lowest) < longest
        if confidence >= LEAST_CONFIDENCE and has_ball_size:
            off = float(np.linalg.norm(centre - expected)) / ball_width * BALL_DIAMETER
            direction = camera.rays(centre[None])[0]
            finds.append(dict(pos=np.array(camera.position), ray=direction, conf=confidence,
                              by=finder.name, off=off))
    return finds


# ---- the third stretch: goal_ball.py
def trap_to_net() -> tuple[list[Row], list[float]]:
    """The stored sightings of goal_look.py, on the clocks that goal_ball.py fits.

    Returns (sightings, instants).
    """
    import goal_ball
    from flight import FPS

    with open(PASSER_OUT / "ball_goal_seen.pkl", "rb") as file:
        seen = pickle.load(file)["seen"]        # {pictures: {shot: {frame, late, found}}}
    _, clock_shift, _, _ = goal_ball.solve(seen)            # {shot: seconds}
    in_pictures = {shot: round(shift * FPS, 3) for shot, shift in clock_shift.items()}
    print("clock shifts, pictures", in_pictures)
    rows = []
    for pictures in sorted(seen):
        for shot, look in seen[pictures].items():
            time = pictures / FPS + look["late"] - clock_shift[shot]
            rows.append(sighting_row(shot, time, look["found"], look["frame"]))
    return rows, [pictures / FPS for pictures in sorted(seen)]


# ---- the comparison with the scripts
def compare(answer: Row, scene: Row, touch: Row) -> None:
    """Print the definition's answer beside the scripts'.

    scene, touch: the content of seriea-pass-long.json and back_touch.json, of which only the
    ball and the touches are read.
    """
    ours = {round(point["t"], 3): point for point in answer["ball"]}
    theirs = {round(point["t"], 3): point for point in scene["ball"]}
    distances = distances_between(ours, theirs)
    print("points", len(ours), "the scripts'", len(theirs), "| both", len(distances),
          "| only here", sorted(set(ours) - set(theirs)),
          "| only the scripts'", sorted(set(theirs) - set(ours)))
    for after, up_to, name in STRETCHES:
        in_stretch = [distance.apart for distance in distances if after < distance.time <= up_to]
        print_stretch(name, np.array(in_stretch))
    furthest = sorted(distances, key=lambda distance: -distance.apart)[:FURTHEST_SHOWN]
    print("  furthest", [(distance.time, round(distance.apart, 1), *distance[2:])
                         for distance in furthest])
    print_touches(answer["touches"], touch["touches"])
    print("quality", json.dumps(answer["quality"]))
    for flight in answer["flights"]:
        print("flight", json.dumps(flight))


def distances_between(ours: dict[float, BallPoint],
                      theirs: dict[float, BallPoint]) -> list[Distance]:
    """The Distance at every time that both tracks have. ours, theirs: {time: point}."""
    distances = []
    for time in sorted(set(ours) & set(theirs)):
        point, their_point = ours[time], theirs[time]
        metres = float(np.linalg.norm(np.subtract(point["xyz"], their_point["xyz"])))
        distances.append(Distance(time, CM_PER_METRE * metres, point["kind"], their_point["kind"],
                                  point["views"]))
    return distances


def print_stretch(name: str, apart: FloatArray) -> None:
    """How many points of a stretch are how near to the scripts'. apart: centimetres."""
    within = "within 1 cm %3d, 2 cm %3d, 5 cm %3d" % (
        (apart <= 1).sum(), (apart <= 2).sum(), (apart <= 5).sum())
    print("  %-16s %3d points, %s; middle %.2f cm, most %.1f" % (
        name, len(apart), within, np.median(apart), apart.max()))


def print_touches(ours: list[Row], theirs: list[Row]) -> None:
    """Both lists of touches: time, kind, change of speed in m/s, height in metres.

    theirs: as back_touch.py writes them, with the ball's position under `ball`.
    """
    print("touches here ", [(touch["t"], touch["kind"], touch["change_ms"], touch["height"])
                            for touch in ours])
    print("the scripts' ", [(touch["t"], touch["kind"], touch["change_ms"], touch["ball"][2])
                            for touch in theirs])


# ---- running the definition
def ask_local_engine(given: Row) -> tuple[Row, float, list[Row]]:
    """The answer of the engine in this process: (answer, seconds, the requests it sent)."""
    # imported here: it closes this process off from the network, which the hosted call needs
    sys.path.insert(0, str(ROOT / "workflows_local"))
    import engine
    rows, seconds, sent = engine.run(json.loads(DEFINITION_FILE.read_text()), given)
    return engine.plain(rows)[0], seconds, sent


def check_local(given: Row, folder: Path | None) -> None:
    """Run the definition here, keep the answer and compare it.

    folder: where the scripts' two files are; None: where the scripts write them.
    """
    answer, seconds, sent = ask_local_engine(given)
    print("local", seconds, "s, requests sent", len(sent))
    LOCAL_ANSWER_FILE.write_text(json.dumps(answer))
    scene = json.loads(((folder or SCENES) / "seriea-pass-long.json").read_text())
    touch = json.loads(((folder or PASSER_OUT) / "back_touch.json").read_text())
    compare(answer, scene, touch)


def record_fixture(given: Row) -> None:
    """Write the test's fixture: a part of the input, and what the engine here answers to it now."""
    first_picture, last_picture = FIXTURE_PICTURES
    first_instant, last_instant = FIXTURE_INSTANTS
    part = dict(
        sightings=[row for row in given["sightings"] if first_picture <= row["t"] <= last_picture],
        instants=[time for time in given["instants"] if first_instant <= time <= last_instant])
    answer, _, _ = ask_local_engine(part)
    source = ("recorded here on 2026-12-28 by the local engine: "
              "the Serie A goal from just before the shot into the net")
    fixture = {"from": source, "input": part, "answer": answer}
    text = json.dumps(fixture, separators=(",", ":")) + "\n"
    FIXTURE_FILE.write_text(text)
    touches = [(touch["t"], touch["kind"]) for touch in answer["touches"]]
    print("ball_track", round(len(text) / 1000, 1), "kB", touches)


def check_hosted(given: Row) -> None:
    """One call to Roboflow, through the key helper; the answer is kept and compared with the
    local one."""
    sys.path.insert(0, str(ROOT / "workflows_hosted"))
    import hosted
    rows, seconds = hosted.run("../workflows_run/hosted/kick3d-ball-track", given, tries=1)
    answer = rows[0]
    HOSTED_ANSWER_FILE.write_text(json.dumps(answer))
    local = json.loads(LOCAL_ANSWER_FILE.read_text())
    equal_parts = {name: answer[name] == local[name] for name in local}
    print("hosted", round(seconds, 2), "s", hosted.calls,
          "| equal to the local answer:", answer == local, equal_parts)


def main() -> None:
    """Do what the first word on the command line says."""
    what = sys.argv[1]
    if what == "input":
        collect()
        return
    given = json.loads(INPUT_FILE.read_text())
    if what == "local":
        check_local(given, Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    if what == "fixture":
        record_fixture(given)
    if what == "hosted":
        check_hosted(given)


if __name__ == "__main__":
    main()
