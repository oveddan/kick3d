"""Everybody near the play besides the men already in the scene, step 1: who is there. EVERYONE.md.

    step.py everyone_who

Every STEP seconds, in every view that has a camera then, everybody in the whole picture is found as for the
goalkeeper (goalkeeper_ask.py's `everybody`: RF-DETR's stock pose model, paid, and our own ViTPose service). The
sightings of the views are matched by where the feet and hips are (pipeline/passer/others_who.py's `match_people`), and
the places of one man are linked over time (everyone_link.py). The men already in the scene are linked too, with
their own bodies as places, so that a man is still known as the passer after the passer's body ends.

Reads base_scene.json, writes everyone_who.json.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import clip
from shared import OUT, cv2, np, video
from clip import CLIP
from everyone_keeper import KEEPER, leave_out_likeliest, name_keeper
from everyone_link import link
from everyone_teams import NEITHER, sides_of
from file_io import read_json, write_json
from goalkeeper import NEAR_AREA, distance_outside_area
import goalkeeper_ask
from goalkeeper_ask import everybody, note_paid
from joints import PoseError
from others_who import (
    KNOWN_HIPS_LIMIT, LOWEST_SCORE, ground_distance, hips_of_players, match_people)
from people_finder import PeopleFinder
from views import SHOTS, distance_to_line, load_cameras, nearest_frame

STEP = 0.2  # seconds: that of others_linking.py, whose limits are used
FEWEST_VIEWS = 2
AT_ONCE = 12  # pictures looked at side by side
MOST_CALLS = 200  # to the people finder, for one picture

# That code looks in two large tiles where the goal is near. A camera behind the goal has the goal near and the
# players of the pass small: they are looked for in the six small tiles in every view.
goalkeeper_ask.NEAR_TILES = [*goalkeeper_ask.FAR_TILES, *goalkeeper_ask.NEAR_TILES]

# ---- Who counts. The same for every clip.
NEAR_BALL = 10.0  # metres on the ground at his nearest: NEAR_PLAY of yesterday's hand-made scenes
FEWEST_PLACES = 4  # met in 3D this often: the shortest motion that can be judged is 0.4 s round an instant
BALL_NEAR_INSTANT = 0.12  # seconds
OFF_PITCH_LINE, HALF_PITCH = -1.0, 34.0  # metres: further out he is staff, a photographer or an assistant referee


def lab(colour: Any) -> list[float]:
    """A colour in blue, green and red as one in CIELAB, where distances are as people see them."""
    return cv2.cvtColor(np.float32([[colour]]) / 255, cv2.COLOR_BGR2LAB)[0, 0].round(1).tolist()


def instants(scene: dict, cameras: dict) -> list[float]:
    """The times to look at: while the ball is known and two views have a camera."""
    ball = [point["t"] for point in scene["ball"]["points"]]
    first, last = np.ceil(min(ball) / STEP), np.floor(max(ball) / STEP)
    times = [round(float(number * STEP), 3) for number in np.arange(first, last + 1)]
    return [seconds for seconds in times
            if sum(nearest_frame(shot, seconds) in cameras[shot] for shot in SHOTS) >= FEWEST_VIEWS]


def ball_at(scene: dict, seconds: float) -> Any:
    """The ball at an instant, or None."""
    nearest = min(scene["ball"]["points"], key=lambda point: abs(point["t"] - seconds))
    return np.array(nearest["xyz"]) if abs(nearest["t"] - seconds) <= BALL_NEAR_INSTANT else None


def look_everywhere(times: list[float], cameras: dict) -> tuple[dict, int]:
    """{instant: {shot: people}}, and the paid calls."""
    finders = []

    def look(job: tuple[float, int]) -> list:
        seconds, shot = job
        frame = nearest_frame(shot, seconds)
        finder = PeopleFinder(OUT / "people", MOST_CALLS)
        finders.append(finder)
        picture = video().grab([frame])[frame]
        crowd = everybody(picture, cameras[shot][frame], finder, frame)
        return [person for person in crowd.people if person.score > LOWEST_SCORE]

    jobs = [(seconds, shot) for seconds in times for shot in SHOTS
            if nearest_frame(shot, seconds) in cameras[shot]]
    (OUT / "people").mkdir(exist_ok=True)
    seen: dict = {seconds: {} for seconds in times}
    try:
        with ThreadPoolExecutor(AT_ONCE) as pool:
            for (seconds, shot), people in zip(jobs, pool.map(look, jobs)):
                seen[seconds][shot] = people
    except PoseError as error:
        raise SystemExit("refused: " + str(error)) from error
    finally:
        for finder in finders:
            note_paid(finder)
    return seen, sum(finder.paid_calls for finder in finders)


def places_at(seconds: float, people: dict, known: dict) -> tuple[list[dict], int]:
    """Everybody met in 3D at one instant, the known men first; and how many one view alone has."""
    places = []
    left = {shot: list(range(len(found))) for shot, found in people.items()}
    for role, hips in known.items():
        views = {}
        for shot, found in people.items():
            misses = [distance_to_line(hips, found[index].hips_line) for index in left[shot]]
            if misses and min(misses) < KNOWN_HIPS_LIMIT:
                index = left[shot].pop(int(np.argmin(misses)))
                views[shot] = found[index]
        places.append(dict(t=seconds, hips=hips, role=role, views=views, apart=0.0, miss=0.0))
    rest = {shot: [people[shot][index] for index in indexes] for shot, indexes in left.items() if indexes}
    matches = match_people(rest)
    for match in matches:
        places.append(dict(
            t=seconds, hips=match.hips, role=None, apart=match.feet_apart, miss=match.hips_miss,
            views={shot: rest[shot][place] for shot, place in match.group.items()}))
    alone = sum(map(len, rest.values())) - sum(len(match.group) for match in matches)
    for place in places:
        place["views"] = {shot: dict(box=person.box, lab=lab(person.colour), score=round(person.score, 2))
                          for shot, person in place["views"].items()}
    return places, alone


def describe(track: list[dict], scene: dict) -> dict:
    """What decides whether a man counts."""
    from_ball = [ground_distance(place["hips"], ball) for place in track
                 if (ball := ball_at(scene, place["t"])) is not None]
    at_shot = min(track, key=lambda place: abs(place["t"]))
    middle = np.median([place["hips"] for place in track], axis=0)
    return dict(
        first=track[0]["t"], last=track[-1]["t"], places=len(track),
        near_ball_m=round(min(from_ball), 1) if from_ball else None,
        in_area_at_shot=bool(abs(at_shot["t"]) <= 2 * STEP
                             and distance_outside_area(at_shot["hips"]) <= NEAR_AREA),
        off_pitch=bool(middle[0] < OFF_PITCH_LINE or abs(middle[1]) > HALF_PITCH))


def why_left_out(facts: dict) -> str | None:
    """Why a man does not count, or None if he does."""
    if facts["off_pitch"]:
        return "off the pitch"
    if facts["places"] < FEWEST_PLACES:
        return "met too seldom"
    if not facts["in_area_at_shot"] and not (facts["near_ball_m"] or np.inf) <= NEAR_BALL:
        return "far from the play"
    return None


def main() -> None:
    """Finds, matches, links, and says who counts."""
    scene, cameras = read_json(CLIP.base_scene), load_cameras()
    times = instants(scene, cameras)
    seen, paid = look_everywhere(times, cameras)
    places, alone, counts = [], 0, []
    for seconds in times:
        here, single = places_at(seconds, seen[seconds], hips_of_players(scene, seconds))
        places += here
        alone += single
        counts.append(len(here))
    tracks = []
    for track in link(places):
        facts = describe(track, scene)
        role = next((place["role"] for place in track if place["role"]), None)
        tracks.append(dict(facts, known=role, left_out="already in the scene" if role else why_left_out(facts),
                           track=track))
    keeper = name_keeper(tracks, cameras, scene)
    for each, side in zip(tracks, sides_of(tracks)):
        each["side"] = side
        if side == NEITHER and each["left_out"] is None:
            each["left_out"] = "in neither team's shirt: an official, a goalkeeper or unsure"
    if not any(each["known"] == KEEPER for each in tracks):
        leave_out_likeliest(tracks)
    tracks.sort(key=lambda each: (each["left_out"] is not None, each["near_ball_m"] or np.inf))
    write_json(clip.FOLDER / "everyone_who.json", dict(
        instants=times, paid=paid, goalkeeper=keeper, people_at_an_instant=counts, sightings_in_one_view_only=alone,
        tracks=[dict(each, track=[dict(place, hips=np.round(place["hips"], 3).tolist())
                                  for place in each["track"]]) for each in tracks]))
    print("goalkeeper:", keeper)
    print("instants", len(times), "paid", paid, "met", counts, "alone", alone)
    for number, each in enumerate(tracks):
        print(number, {key: value for key, value in each.items() if key != "track"},
              np.round(each["track"][0]["hips"], 1).tolist(), np.round(each["track"][-1]["hips"], 1).tolist())


if __name__ == "__main__":
    main()
