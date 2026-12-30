"""Step 5a: the views' clocks once more, from the ball, just before ball_track.py makes its path.

A ball that was hit goes half a metre from one picture to the next, a man a few centimetres: at a wrong
clock the lines of sight to the ball miss each other first. Every sighting keeps the number of its
picture, so it only gets another time: nothing is asked again.

The fit starts from two sets of clocks, both from the scorer's joints: those of clocks_agree.py, from
close to the shot, and those from a longer time round it. Either can be wrong by two pictures. The
clocks at which the lines to the ball meet best are kept. With too little of the ball in two views the
clocks stay as they are.
"""
from typing import Any

import clip  # noqa: F401
import window_clocks
from scipy.optimize import least_squares
from shared import OUT, np
from clip import CLIP
from clocks_agree import fit as fit_joints
from file_io import read_json, write_json
from views import SHOTS, SightLine, distance_to_line, seconds_from_shot, speed_of

FAR_FROM_SHOT = 1.2  # seconds each way: the longer time for the joints
NEAR_PATH = 1.0  # metres from the rough path to the line of a sighting that is the ball
KNOWN_NEAR = 0.1  # seconds from a sighting to the nearest place of the rough path
INSTANT = 0.04  # seconds between the moments at which the lines are compared
LONGEST_BETWEEN = 0.1  # seconds between two sightings, for a line between them
FEWEST_MOMENTS = 20  # with the ball in two views
MOST_CHANGE = 6.0  # frames
SHIFTS = (0.0, -1.5, 1.5)  # frames: the fit is started from there too, as it can stop too early
TRIED_STEP, OFFSET = 0.3, 10.0  # as in pipeline/passer/window_clocks.py

Late = dict[int, float]  # frames, by shot
Track = dict[int, SightLine]  # the lines to the ball in one view, by frame


def tracks_near_path(rows: list[dict]) -> dict[int, Track]:
    """In each view and picture the sighting nearest the rough path, if it is near."""
    path = {float(seconds): place for seconds, place in read_json(OUT / "ball_rough.json").items()}
    times = np.array(sorted(path))
    places = np.array([path[seconds] for seconds in times])
    tracks: dict[int, Track] = {shot: {} for shot in SHOTS}
    for row in rows:
        if not row["finds"] or np.abs(times - row["t"]).min() > KNOWN_NEAR:
            continue
        place = np.array([np.interp(row["t"], times, column) for column in places.T])
        lines = [SightLine(np.array(row["pos"]), np.array(find["ray"])) for find in row["finds"]]
        nearest = min(lines, key=lambda line: distance_to_line(place, line))
        if distance_to_line(place, nearest) < NEAR_PATH:
            tracks[row["shot"]][row["frame"]] = nearest
    return tracks


def line_at(track: Track, frames: Any, moment: float, longest: float) -> SightLine | None:
    """The line in between those of the two pictures round a moment."""
    after = int(np.searchsorted(frames, moment))
    if after in (0, len(frames)) or frames[after] - frames[after - 1] > longest:
        return None
    first, second = frames[after - 1], frames[after]
    share = (moment - first) / (second - first)
    direction = (1 - share) * track[first].direction + share * track[second].direction
    return SightLine(track[first].start, direction / np.linalg.norm(direction))


def misses_of_ball(tracks: dict[int, Track], late: Late) -> Any:
    """How far each view's line passes from where all meet, metres; shape (moments, views)."""
    order = {shot: np.array(sorted(track)) for shot, track in tracks.items()}
    rows = []
    for seconds in np.arange(CLIP.earliest, CLIP.latest, INSTANT):
        row, seen = np.full(len(SHOTS), np.nan), {}
        for place, shot in enumerate(SHOTS):
            a_second = CLIP.frames_per_second / speed_of(shot)
            moment = CLIP.kick_frame[shot] + seconds * a_second - late[shot] / speed_of(shot)
            line = line_at(tracks[shot], order[shot], moment, LONGEST_BETWEEN * a_second)
            if line is not None:
                seen[place] = line
        if len(seen) >= 2:
            row[list(seen)] = window_clocks.misses_at(
                [line.start for line in seen.values()], [line.direction for line in seen.values()])
        rows.append(row)
    return np.array(rows)


def fit_ball(tracks: dict[int, Track], late: Late) -> tuple[Late, float]:
    """The clocks near these at which the lines to the ball meet best, and what they cost."""
    def with_first(numbers: Any) -> Late:
        return dict(zip(SHOTS, [late[SHOTS[0]], *map(float, numbers - OFFSET)]))

    def cost(numbers: Any) -> Any:
        return window_clocks.shares_of_cost(misses_of_ball(tracks, with_first(numbers)))

    start = np.array([late[shot] for shot in SHOTS[1:]]) + OFFSET
    fitted = min((least_squares(cost, start + shift, diff_step=TRIED_STEP / OFFSET,
                                bounds=(start - MOST_CHANGE, start + MOST_CHANGE))
                  for shift in SHIFTS), key=lambda each: each.cost)
    return with_first(fitted.x), float(fitted.cost)


def moments_in_two_views(tracks: dict[int, Track], late: Late) -> int:
    """How many moments the fit has to go by."""
    return int((~np.isnan(misses_of_ball(tracks, late))).any(axis=1).sum())


def settle_clocks() -> None:
    """Changes clocks.json, and the times in sightings.json with it."""
    rows, kept = read_json(OUT / "sightings.json"), read_json(OUT / "clocks.json")
    near = {int(shot): frames for shot, frames in kept["late"].items()}
    tracks = tracks_near_path(rows)
    moments = moments_in_two_views(tracks, near)
    if moments < FEWEST_MOMENTS:
        print("the ball is in two views at only", moments, "moments: the clocks stay")
        return
    far, _ = fit_joints(window_clocks.Views(), tuple(SHOTS), FAR_FROM_SHOT)
    late, cost = min((fit_ball(tracks, start) for start in (near, far)), key=lambda each: each[1])
    miss = 100 * np.nanmedian(misses_of_ball(tracks, late), axis=0)
    print("clocks from the joints", near, "from the ball", late, "cost %.3f" % cost,
          "miss, cm", np.round(miss, 1))
    write_json(OUT / "clocks.json", {
        **kept, "late": late, "how": "the ball", "late_by_joints": near,
        "ball_miss_cm": dict(zip(SHOTS, np.round(miss, 1).tolist()))}, indent=1)
    for row in rows:
        row["t"] = round(seconds_from_shot(row["shot"], row["frame"]), 5)
    write_json(OUT / "sightings.json", sorted(rows, key=lambda row: row["t"]))
