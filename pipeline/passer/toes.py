"""The big toes in 3D for every player of a finished scene, as the live chain makes them.

Run it through app/scene_format/add_toes.py, which sets the clip and its cameras from the table of
scenes, and then puts the toes into the scene file:

    pipeline/workflow/.venv/bin/python -B app/scene_format/add_toes.py k3d-seriea-pass-all

1. The motion step is run again on the stored poses (show_support.py does the same): it gives each
   player's stretches, the poses they were made from and how far each view is trusted.
2. The toes are looked for in the pictures of those poses (toes_seen.py).
3. The chain's own step (pipeline/live/sequence.py, `toes`) places them on the finished ankles, from two or
   more views that agree, and smooths them as the body was. It drops a toe that is not
   body3d.ANKLE_TO_TOE metres from its ankle, or lower than body3d.LOWEST_TOE.
4. An instant at which no toe was placed stays empty: the smoothing may not fill it in.

Writes to out_toes/CLIP/: toes.json for app/scene_format/, toes_seen.json for toes_check.py, and
answers.jsonl, what the pose service said. Nothing else is changed.
"""
import contextlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterator
from types import SimpleNamespace
from typing import NamedTuple

from shared import HERE, OUT, np
import body3d
import ptz_track as track
import sequence
from clip import CLIP
from file_io import read_json, write_json
from long import CAMERA_MARGIN, shot_class_with
from long_scene import player_from_stretches
from scene_types import (
    ANKLES, FrameIndex, JsonDict, PixelPoints, Point3D, PosesByShot, Shot, Times, joints_as_array)
from show_support import MadeAgain, all_again
from toes_seen import ToesByShot, find_toes
from views import (
    FRAMES_PER_SECOND, PASS_TIME, CamerasByShot, frames_from_pass, load_cameras,
    seconds_from_shot)

SIDES = ("left", "right")
FOLDER = HERE / "out_toes" / os.environ.get("KICK3D_CLIP", "seriea")
# (speed, shift in pictures) of a view, as the chain has it: ours all run on the shared clock.
SAME_CLOCK = (1.0, 0.0)
FULL_TRUST = 1.0
PIXEL_PLACES = 1
# {name in the report: percent of the values that are under it}
PERCENTS = {"least": 0, "low": 5, "middle": 50, "high": 95, "most": 100}

ToesInTime = np.ndarray  # shape (instants, 2, 3), left then right, metres; NaN where not known
Sighting = tuple  # (view with its camera, pixel, line of sight, weight): pipeline/live/body3d.py


class Placed(NamedTuple):
    """What the chain's rule said of one toe at one instant."""

    agreeing: list[Sighting]  # the views that count for it
    why_not: str | None


class ToesOfStretch(NamedTuple):
    """The toes of one stretch of a player's motion."""

    points: ToesInTime
    placed: list[list[Placed]]  # an entry an instant: left, right


def main() -> None:
    """Makes the toes of all players and writes them; prints what came out."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    cameras = load_cameras()
    with contextlib.redirect_stdout(sys.stderr):
        stretches = all_again(cameras)
        parts = [(role, stretch) for role, his in stretches.items() for stretch in his]
        needed = [poses_needed(stored, poses) for _, (stored, _, poses) in parts]
        seen = find_toes(needed, FOLDER / "answers.jsonl")
    made: dict[str, list] = {role: [] for role in stretches}
    for (role, stretch), poses, toes in zip(parts, needed, seen):
        made[role].append((stretch[0], toes_of_stretch(stretch, poses, toes, cameras)))
    players = {
        player["role"]: describe_player(player, made[player["role"]])
        for player in read_json(CLIP.all_scene)["players"]}
    write_json(FOLDER / "toes_seen.json", seen_for_file(parts, needed, seen))
    write_json(FOLDER / "toes.json", dict(cameras=OUT.name, players=players))
    print(json.dumps({role: summarize(made[role], players[role]) for role in players}))


def poses_needed(stored: JsonDict, poses: PosesByShot) -> PosesByShot:
    """Only the poses in the time of a stretch: elsewhere there is no ankle to hang a toe on."""
    earliest = stored["times"][0] - CAMERA_MARGIN
    latest = stored["times"][-1] + CAMERA_MARGIN
    return {
        shot: {
            frame: record for frame, record in in_shot.items()
            if earliest <= seconds_from_shot(shot, frame) <= latest}
        for shot, in_shot in poses.items()
    }


# ---- The chain's step for the toes, with our cameras, clocks and joints

def toes_of_stretch(
        stretch: MadeAgain, poses: PosesByShot, toes: ToesByShot,
        cameras: CamerasByShot) -> ToesOfStretch:
    """Both toes at every instant of a stretch, smoothed as the body was, holes left open."""
    stored, again, _ = stretch
    tracks, trust = tracks_with_toes(poses, toes, cameras, again)
    bodies = np.array([joints_as_array(body) for body in stored["joints"]])
    points, placed = place_toes(tracks, trust, np.array(stored["times"]), bodies)
    smoothed, kept, _ = sequence.smooth(points)
    smoothed[np.isnan(kept)] = np.nan
    return ToesOfStretch(sequence.toes_that_fit(smoothed, bodies), placed)


def tracks_with_toes(
        poses: PosesByShot, toes: ToesByShot, cameras: CamerasByShot,
        again: JsonDict) -> tuple[list[sequence.Track], list[float]]:
    """The chain's record of each view the motion step used, and how far it trusted that view."""
    trust = {
        view["shot"]: view.get("trust", FULL_TRUST) for view in again["views"] if view["used"]}
    ready_shot = shot_class_with(poses, cameras)
    shots = []
    for shot in trust:
        first_frame = min(cameras[shot])
        # The score is the same for all views: only the trust tells them apart.
        view = dict(shot=shot, frame=first_frame, score=1.0)
        ready = ready_shot(None, view, None, None, None)
        ready.toes = {frame - first_frame: found for frame, found in toes[shot].items()}
        shots.append(ready)
    asked = SimpleNamespace(true=cameras_on_clock(cameras), dropped={})
    tracks = sequence.tracks_of(asked, shots)
    return tracks, [trust[one.shot] for one in tracks]


def cameras_on_clock(cameras: CamerasByShot) -> dict[Shot, dict[int, tuple[JsonDict, float]]]:
    """{shot: {frames from its first: (camera, its time on the shared clock, in frames)}}."""
    return {
        shot: {
            frame - min(in_shot): (track.to_json(camera), frames_from_pass(shot, frame))
            for frame, camera in in_shot.items()}
        for shot, in_shot in cameras.items()
    }


def place_toes(
        tracks: list[sequence.Track], trust: list[float], times: Times,
        bodies: np.ndarray) -> tuple[ToesInTime, list[list[Placed]]]:
    """The chain's `toes`, one instant at a time, so that distances are judged where he is then."""
    points = np.full((len(times), len(SIDES), 3), np.nan)
    placed = []
    for instant, time in enumerate(times):
        now = slice(instant, instant + 1)
        middle_of_body = np.nanmean(bodies[instant], axis=0)
        with noted_toes() as notes:
            points[now], _ = sequence.toes(
                tracks, [SAME_CLOCK] * len(tracks), np.array([time - PASS_TIME]),
                FRAMES_PER_SECOND, middle_of_body, bodies[now], trust)
        placed.append(notes)
    return points, placed


@contextlib.contextmanager
def noted_toes() -> Iterator[list[Placed]]:
    """Notes what body3d.toe answers while `sequence.toes` runs, left then right.

    `sequence.toes` keeps neither the reasons nor the views; the rule itself is not touched.
    """
    notes: list[Placed] = []
    original = body3d.toe

    def toe_with_note(sightings: list[Sighting], ankle: Point3D | None) -> tuple:
        """body3d.toe, with a note of its answer."""
        point, agreeing, why_not = original(sightings, ankle)
        notes.append(Placed(agreeing, why_not))
        return point, agreeing, why_not

    body3d.toe = toe_with_note
    try:
        yield notes
    finally:
        body3d.toe = original


# ---- For the files

def describe_player(player: JsonDict, made: list[tuple[JsonDict, ToesOfStretch]]) -> JsonDict:
    """The toes at the instants the scene has of a player, and the ankles they hang on.

    app/scene_format/ compares the times and ankles with the scene's, and so sees when a scene was
    built again after its toes.
    """
    noted = [with_toes(stored, toes) for stored, toes in made]
    # The function that chose the scene's instants also returns the row of each.
    chosen = player_from_stretches(player["role"], noted)
    if chosen.player["times"] != player["times"] or chosen.player["joints"] != player["joints"]:
        raise SystemExit("%s: the scene is not made from the files in %s" % (player["role"], OUT))
    return dict(
        times=player["times"],
        ankles=[[body[ankle] for ankle in ANKLES] for body in player["joints"]],
        toes={side: [row["toes"][number] for row in chosen.rows]
              for number, side in enumerate(SIDES)},
        support={side: [row["toe_support"][number] for row in chosen.rows]
                 for number, side in enumerate(SIDES)},
    )


def with_toes(stored: JsonDict, toes: ToesOfStretch) -> JsonDict:
    """A stored stretch with both toes, and how many views measured each, in its rows."""
    rows = []
    for row, points, placed in zip(stored["rows"], toes.points, toes.placed, strict=True):
        known = sequence.plain_points(points)
        support = [
            0 if point is None else len(toe.agreeing) for point, toe in zip(known, placed)]
        rows.append(dict(row, toes=known, toe_support=support))
    return dict(stored, rows=rows)


def seen_for_file(
        parts: list[tuple[str, MadeAgain]], needed: list[PosesByShot],
        seen: list[ToesByShot]) -> JsonDict:
    """{role: {shot: {frame: {"ankles", "toes"}}}}: left and right as that picture names them."""
    by_role: JsonDict = {}
    for (role, _), poses, toes in zip(parts, needed, seen):
        for shot, in_shot in toes.items():
            frames = by_role.setdefault(role, {}).setdefault(shot, {})
            for frame, (tips, _) in in_shot.items():
                frames[frame] = seen_in_picture(poses, shot, frame, tips)
    return by_role


def seen_in_picture(
        poses: PosesByShot, shot: Shot, frame: FrameIndex, tips: PixelPoints) -> JsonDict:
    """His ankles and toes in one picture, in pixels; None for a toe that was not found."""
    ankles = np.round(poses[shot][frame][0][ANKLES], PIXEL_PLACES).tolist()
    toes = [
        None if np.isnan(tip[0]) else np.round(tip, PIXEL_PLACES).tolist() for tip in tips]
    return dict(ankles=ankles, toes=toes)


# ---- What came out

def summarize(made: list[tuple[JsonDict, ToesOfStretch]], player: JsonDict) -> JsonDict:
    """The numbers of one player for the report, both feet together where not said otherwise."""
    reasons = Counter(
        without_distance(toe.why_not)
        for _, toes in made for both in toes.placed for toe in both if toe.why_not)
    return dict(
        instants=len(player["times"]),
        left=count_known(player["toes"]["left"]),
        right=count_known(player["toes"]["right"]),
        views_miss_cm=spread([miss for _, toes in made for miss in misses_cm(toes)]),
        ankle_to_toe_cm=spread(foot_lengths_cm(player)),
        not_placed=dict(reasons),
        dropped_after_smoothing=sum(count_dropped(toes) for _, toes in made),
    )


def without_distance(why_not: str) -> str:
    """A reason of body3d.fits without its metres, so that equal reasons are counted together."""
    _, is_a_distance, what = why_not.partition(" m ")
    return "metres " + what if is_a_distance else why_not


def count_known(points: list) -> int:
    """How many entries are there."""
    return sum(point is not None for point in points)


def count_dropped(toes: ToesOfStretch) -> int:
    """How many toes were placed but then thrown out: off their path in time, or no foot away."""
    was_placed = np.array([[toe.why_not is None for toe in both] for both in toes.placed])
    return int((was_placed & np.isnan(toes.points[:, :, 0])).sum())


def misses_cm(toes: ToesOfStretch) -> list[float]:
    """How far each view that counts for a toe is from where the toe ended up."""
    return [
        100 * float(body3d.miss_of_point(sighting, point))
        for points, both in zip(toes.points, toes.placed)
        for point, toe in zip(points, both) if not np.isnan(point[0])
        for sighting in toe.agreeing
    ]


def foot_lengths_cm(player: JsonDict) -> list[float]:
    """The distance from ankle to toe wherever there is a toe."""
    return [
        100 * float(np.linalg.norm(np.subtract(toe, ankles[number])))
        for number, side in enumerate(SIDES)
        for toe, ankles in zip(player["toes"][side], player["ankles"]) if toe is not None
    ]


def spread(values: list[float]) -> dict[str, float] | None:
    """The values at PERCENTS, or None if there are none."""
    if not values:
        return None
    return {
        name: round(float(np.percentile(values, percent)), 1)
        for name, percent in PERCENTS.items()}


if __name__ == "__main__":
    main()
