"""kick3d-ball-track: sightings in, the ball's 3D track and what touched it out. One stored answer
from the real clip, the rest worked out by hand."""
import json

import numpy as np
import pytest
from tests.workflow_engine import (WORKFLOWS_RUN, Definition, Json, differences, engine,
                                   load_fixture, run_one_row)

DEFINITION_FILE = WORKFLOWS_RUN / "hosted/kick3d-ball-track.json"
SETTINGS = dict(instants=[], limit=0.12, rough_limit=0.25, gate=0.6, fastest=30.0, carry=0.02,
                fill=2, window=0.12, change=3.5, friction=0.7, low=0.2)     # see build_track.py

# ---- a ball made up here, seen by three cameras
CAMERAS = {"a": [30.0, -60, 15], "b": [-40.0, 5, 25], "c": [60.0, -50, 12]}     # metres
SECONDS_LATE = {"a": 0.0, "b": -0.008, "c": 0.006}      # their pictures against the instants
INSTANTS = [round(0.02 * index, 2) for index in range(51)]      # a second, 50 pictures a second
BOUNCE_TIME = 0.5               # seconds
BALL_RADIUS = 0.11              # metres: the height of its centre on the grass
HALF_GRAVITY = 4.905            # m/s2
SPEED_UP_AFTER_BOUNCE = 4       # m/s

# ---- how near an answer must be, metres
NEAR_ENOUGH = 0.03
NEAR_ENOUGH_FITTED = 0.05       # where nothing was seen
SAME_TIME = 0.01                # seconds: less than half the time between two instants


def definition() -> Definition:
    """The definition as it is in the file."""
    return json.loads(DEFINITION_FILE.read_text())


def track(**inputs: Json) -> dict[str, Json]:
    """The definition's answer to these inputs."""
    return run_one_row(definition(), **inputs)


def ball_at(time: float) -> list[float]:
    """The made-up ball: 20 m/s along the grass, falling from 1.3 m without air, up again with
    4 m/s after the bounce. x, y, z in metres."""
    if time < BOUNCE_TIME:
        height = BALL_RADIUS + HALF_GRAVITY * (BOUNCE_TIME ** 2 - time * time)
    else:
        since = time - BOUNCE_TIME
        height = BALL_RADIUS + SPEED_UP_AFTER_BOUNCE * since - HALF_GRAVITY * since ** 2
    return [20 - 20 * time, 3 * time, height]


def sighting(camera: str, time: float, place: list[float]) -> dict[str, Json]:
    """A row of the definition's input: this camera sees something at this place."""
    ray = np.array(place) - CAMERAS[camera]
    direction = (ray / np.linalg.norm(ray)).tolist()
    return dict(shot=camera, t=time, pos=CAMERAS[camera],
                finds=[dict(ray=direction, conf=0.9, by="by hand")])


def distance_from_truth(point: dict[str, Json]) -> float:
    """Metres from a point of the answer to the made-up ball at that time."""
    return float(np.linalg.norm(np.subtract(point["xyz"], ball_at(point["t"]))))


@pytest.fixture(scope="module")
def sightings() -> list[dict[str, Json]]:
    """The made-up ball as the three cameras see it, two of them a little out of step."""
    rows = []
    for instant in INSTANTS:
        for camera, late in SECONDS_LATE.items():
            rows.append(sighting(camera, instant + late, ball_at(instant + late)))
    return rows


def test_the_definition_compiles_with_the_settings_of_the_scripts() -> None:
    """A request that gives only sightings is answered with the values of pipeline/passer/."""
    engine.start(definition())
    defaults = {given["name"]: given["default_value"] for given in definition()["inputs"]
                if "default_value" in given}
    assert defaults == SETTINGS


def test_the_real_goal_gives_the_stored_answer() -> None:
    """The Serie A goal from the shot into the net: every number as recorded. The flights only
    nearly: with another SciPy the fit stops a hair elsewhere (Roboflow's: 0.01 in one push)."""
    stored = load_fixture("ball_track")
    answer, want = track(**stored["input"]), stored["answer"]
    flights, want_flights = answer.pop("flights"), want.pop("flights")
    assert not differences(answer, want)
    assert [stretch_of(flight) for flight in flights] == [
        stretch_of(flight) for flight in want_flights]
    for flight, want_flight in zip(flights, want_flights):
        assert np.allclose(flight["start"] + flight["velocity"],
                           want_flight["start"] + want_flight["velocity"], atol=NEAR_ENOUGH)


def stretch_of(flight: dict[str, Json]) -> tuple[float, float, bool]:
    """From when to when a flight goes, and whether it holds."""
    return flight["from"], flight["to"], flight["holds"]


def test_a_bounce_is_found_though_the_pictures_are_out_of_step(sightings: list[Json]) -> None:
    """Every instant is measured near the true place, and the only touch is the bounce."""
    answer = track(sightings=sightings, instants=INSTANTS)
    assert [point["t"] for point in answer["ball"]] == INSTANTS
    assert {point["kind"] for point in answer["ball"]} == {"measured"}
    assert max(distance_from_truth(point) for point in answer["ball"]) < NEAR_ENOUGH
    assert [(touch["t"], touch["kind"]) for touch in answer["touches"]] == [(BOUNCE_TIME, "bounce")]


def test_two_instants_missing_are_fitted_and_three_are_not(sightings: list[Json]) -> None:
    """A flight fills a hole of at most two instants; a longer one stays empty, and is reported."""
    two, three = (0.2, 0.22), (0.7, 0.72, 0.74)
    missing = two + three
    blind = [dict(row, finds=[]) if is_near_one_of(row["t"], missing) else row for row in sightings]
    answer = track(sightings=blind, instants=INSTANTS)
    fitted = [point for point in answer["ball"] if point["kind"] == "fitted"]
    assert [point["t"] for point in fitted] == list(two)
    assert all(distance_from_truth(point) < NEAR_ENOUGH_FITTED for point in fitted)
    assert all(point["views"] == [] for point in fitted)
    assert not {point["t"] for point in answer["ball"]} & set(three)
    reported = [(row["t"], row["fitted"]) for row in answer["quality"]["not_measured"]]
    assert reported == [(time, time in two) for time in missing]


def is_near_one_of(time: float, others: tuple[float, ...]) -> bool:
    """Whether a picture was taken at one of these instants, a little early or late."""
    return any(abs(time - other) < SAME_TIME for other in others)


def test_a_wrong_sighting_is_left_out(sightings: list[Json]) -> None:
    """One camera takes something 2 m above the ball for it: the other two give the place."""
    instant = 0.3
    fooled = [sighting("c", row["t"], np.add(ball_at(row["t"]), [0, 0, 2]))
              if row["shot"] == "c" and abs(row["t"] - instant - SECONDS_LATE["c"]) < 1e-6 else row
              for row in sightings]
    assert fooled != sightings
    points = track(sightings=fooled, instants=INSTANTS)["ball"]
    point = next(point for point in points if point["t"] == instant)
    assert point["views"] == ["a", "b"]
    assert distance_from_truth(point) < NEAR_ENOUGH


def test_one_camera_place_measures_nothing(sightings: list[Json]) -> None:
    """Two views are needed, and the same recording given twice is still one."""
    one_camera = [row for row in sightings if row["shot"] == "a"]
    answer = track(sightings=one_camera + one_camera)
    assert answer["ball"] == answer["touches"] == answer["flights"] == []
    assert answer["quality"]["measured"] == 0
    assert answer["quality"]["instants"] == len(INSTANTS)


def test_no_sightings_give_an_empty_answer() -> None:
    """Nothing in, nothing out, and no error."""
    answer = track(sightings=[])
    assert answer["ball"] == answer["touches"] == answer["testable"] == []
    assert answer["quality"]["instants"] == 0
