"""A clip's scene with everybody, made again with cameras that agree with each other.

    KICK3D_CORRECTED=out_seriea_shot6 pipeline/workflow/.venv/bin/python -B pipeline/passer/refit_scene.py

Everything is read from out/ and written to the folder named, so out/ and the scene files stay as
they are. The folders a clip may have are in clip.py (`corrected_folders`). For Serie A:
1. The files the steps below need are copied from out/, and ball_sightings.py gathers every
   sighting of the ball from the kept answers there.
2. fit_views.py fits the cameras of all views together and sets their clocks.
3. The players' bodies are made again from the same stored poses (long.py, keeper.py, others.py).
4. The ball is placed again from the same stored sightings (`move_ball`).
5. all_scene.py puts it together: all_scene.json.

For a clip without a long pass, whose ball has its own steps, all files are copied and the clip's
own scripts run again on them: FITTING_STEPS, then SCENE_STEPS.

No model is asked. app/scene_format/sources.py names the folder, so that convert.py uses it.
"""
import os
import shutil
import subprocess
import sys
from typing import NamedTuple

from shared import OUT, np
import all_scene
import fit_views
import keeper
import long
import others
from clip import CLIP, CORRECTED, ROOT, STORED_CLIP
from file_io import read_json, read_pickle, rounded, write_json, write_pickle
from long_scene import describe_whole, player_from_motion
from ptz_track import Camera
from scene_types import (
    BallPoint, ExactFrame, JsonDict, PixelPoint, Point3D, PosesByShot, Seconds, Shot)
from views import (
    SHOTS, CamerasByShot, SightLine, distance_to_line, exact_frame, load_cameras,
    nearest_point_to_lines, seconds_from_shot)

SOURCE = STORED_CLIP.out
COPIED = (
    "back_touch.json", "ball_goal.json", "body.json", "extra.json", "keeper.json",
    "keeper_joints.pkl", "keeper_joints_upright.pkl", "long_joints2.pkl", "long_motion.json",
    "others.json", "others_joints.pkl", "others_joints2.pkl", "others_who.json", "resync.json")
# Copied for a clip without a long pass: everything in its folder but the long lists of answers.
COPIED_KINDS = ("*.json", "*.pkl")
# For such a clip: the scripts of pipeline/passer/ that make the scene again. The ball gives the clocks, on
# which the fit rests, so both are done twice.
FITTING_STEPS = (
    "fit_views.py", "window_ball.py again", "fit_views.py", "window_ball.py again",
    "window_net.py again")
SCENE_STEPS = ("long.py", "keeper.py", "window_scene.py", "others.py", "all_scene.py")
# The poses those read: {file: whether it has them by man, or for one man}.
FILES_WITH_POSES = {
    "long_joints2.pkl": True, "others_joints.pkl": True, "keeper_joints.pkl": False,
    "keeper_joints_upright.pkl": False}
STORED_SCENE = STORED_CLIP.all_scene
STORED_BASE = STORED_CLIP.base_scene
FOLLOWED = ("passer", "scorer", "keeper")

# ---- The ball. Both chosen by hand.
SAME_BALL = 15.0  # pixels: a sighting this near the ball's old place in the picture is the ball
NEAR_IN_TIME = 2.0  # frames: a sighting counts for an instant up to this far from it
PLACES = 3  # decimals of a metre


class Sighting(NamedTuple):
    """The ball as found in one picture, held against where the old scene puts it."""

    frame: int
    off: np.ndarray  # pixels: the find less the old place


class OldView(NamedTuple):
    """What the old scene says of the ball in one view."""

    late: float
    sightings: list[Sighting]


def main() -> None:
    """Makes the corrected scene."""
    # clip.py has already stopped if the clip is not one that can have a corrected folder.
    if not CORRECTED:
        raise SystemExit("set KICK3D_CORRECTED to the name of a folder under passer/")
    if (SOURCE / "window_ball_looks.pkl").exists():
        remake_window_clip()
        return
    copy_files()
    gather_sightings()
    # Read before there is a clocks.json: the clocks the old scene was made with.
    old_late = {shot: fit_views.frames_late_before(shot) for shot in SHOTS}
    fit_views.main()
    long.main()
    keeper.main()
    write_json(CLIP.base_scene, make_base_scene(old_late))
    others.main()
    all_scene.main()


def remake_window_clip() -> None:
    """The scene of a clip without a long pass, by its own scripts, each in a process of its own.

    So each reads the cameras and clocks that the one before it wrote.
    """
    for kind in COPIED_KINDS:
        for file in SOURCE.glob(kind):
            shutil.copyfile(file, OUT / file.name)
    shutil.copyfile(SOURCE / "long_cams.pkl", OUT / "long_cams_before.pkl")
    # fit_views.py and show_views.py read from it which man of others.json has which role.
    shutil.copyfile(STORED_SCENE, CLIP.all_scene)
    run_steps(FITTING_STEPS)
    leave_out_unclear_cameras()
    leave_out_poses_without_camera()
    run_steps(SCENE_STEPS)


def run_steps(steps: tuple[str, ...]) -> None:
    """Runs scripts of pipeline/passer/ one after the other, each given with its arguments."""
    for step in steps:
        script, *arguments = step.split()
        print("==", step, flush=True)
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "passer" / script), *arguments], check=True)


def leave_out_unclear_cameras() -> None:
    """Keeps only the cameras in CLIP.clear_range, for the views named there."""
    if not CLIP.clear_range:
        return
    stored = read_pickle(OUT / "long_cams.pkl")
    for shot, (first, last) in CLIP.clear_range.items():
        stored[shot]["cams"] = {
            frame: camera for frame, camera in stored[shot]["cams"].items()
            if first <= frame <= last}
    write_pickle(OUT / "long_cams.pkl", stored)


def leave_out_poses_without_camera() -> None:
    """Takes the poses out of the pictures whose cameras fit_views.py left out."""
    cameras = load_cameras()

    def with_camera(poses: PosesByShot) -> PosesByShot:
        return {
            shot: {frame: pose for frame, pose in in_shot.items() if frame in cameras[shot]}
            for shot, in_shot in poses.items()}

    for name, is_by_man in FILES_WITH_POSES.items():
        poses = read_pickle(OUT / name)
        write_pickle(OUT / name, {
            man: with_camera(his) for man, his in poses.items()
        } if is_by_man else with_camera(poses))


def copy_files() -> None:
    """The stored poses, sightings, cameras and the scene, as they were."""
    (OUT / "clocks.json").unlink(missing_ok=True)
    for name in COPIED:
        shutil.copyfile(SOURCE / name, OUT / name)
    shutil.copyfile(SOURCE / "long_cams.pkl", OUT / "long_cams_before.pkl")
    # show_views.py reads from it which man of others.json has which role.
    shutil.copyfile(STORED_SCENE, CLIP.all_scene)


def gather_sightings() -> None:
    """Runs ball_sightings.py on out/, which this script cannot read once it has another folder."""
    without_folder = {
        name: value for name, value in os.environ.items() if name != "KICK3D_CORRECTED"}
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "passer/ball_sightings.py"),
         str(OUT / "resync_seen.pkl")],
        env=without_folder, check=True)


def make_base_scene(old_late: dict[Shot, float]) -> JsonDict:
    """The scene without the other men: the stored one with new players and a new ball."""
    scene = read_json(STORED_BASE)
    motion = read_json(OUT / "long_motion.json")
    motion["keeper"] = read_json(OUT / "keeper.json")["keeper_joints_upright"]
    scene["players"] = [player_from_motion(role, motion).player for role in FOLLOWED]
    scene["ball"], ball_facts = move_ball(scene["ball"], old_late)
    quality = scene["quality"]
    for role in FOLLOWED:
        name = "passer_joints" if role == "passer" else role
        # What is said about the touch and the parts was worked out with the old cameras.
        quality[name] = {**quality[name], **describe_whole(
            "the chain's motion step with the cameras of fit_views.py", motion[role]["whole"])}
    quality["refitted"] = dict(
        what="fit_views.py and refit_scene.py: the cameras of all views were fitted together, on "
             "the painted lines and the players, and the players and the ball placed again. "
             "Other numbers about the ball, the touches and the parts are from before that.",
        ball=ball_facts,
        views=read_json(OUT / "fit_views.json"))
    return scene


# ---- The ball

def move_ball(
        ball: list[BallPoint], old_late: dict[Shot, float]) -> tuple[list[BallPoint], JsonDict]:
    """Every measured point placed again, from the sightings near it in the pictures.

    A point that fewer than two views have a sighting for moves as its neighbours do. Returns also
    how far the views are from the points, in centimetres, before and after.
    """
    old_cameras, cameras = load_cameras("long_cams_before.pkl"), load_cameras()
    old_views = find_sightings(ball, old_late, old_cameras)
    new_late = read_json(OUT / "clocks.json")["late"]
    times = np.array([point["t"] for point in ball])
    old_places = np.array([point["xyz"] for point in ball])
    moves = np.full(old_places.shape, np.nan)
    before, after = [], []
    for index, time in enumerate(times):
        old_lines = lines_to_ball(time, ball, old_views, old_late, old_cameras, old_cameras)
        lines = lines_to_ball(time, ball, old_views, new_late, old_cameras, cameras)
        if len(lines) < 2:
            continue
        place = nearest_point_to_lines(lines)
        moves[index] = place - old_places[index]
        after += [distance_to_line(place, line) for line in lines]
        if len(old_lines) >= 2:
            old_place = nearest_point_to_lines(old_lines)
            before += [distance_to_line(old_place, line) for line in old_lines]
    placed = np.isfinite(moves[:, 0])
    moves = np.column_stack([
        np.interp(times, times[placed], moves[placed, axis]) for axis in range(3)])
    facts = dict(
        points=len(ball), placed_from_sightings=int(placed.sum()),
        miss_cm_before=middle_and_ninetieth(before), miss_cm_after=middle_and_ninetieth(after),
        moved_cm=middle_and_ninetieth(np.linalg.norm(moves, axis=1)))
    print("ball", facts)
    moved = [
        dict(point, xyz=rounded(place + move, PLACES))
        for point, place, move in zip(ball, old_places, moves)]
    return moved, facts


def middle_and_ninetieth(metres: list[float]) -> list[float]:
    """The middle and the 90th percentile of some distances, in centimetres."""
    return rounded(np.percentile(metres, [50, 90]) * 100, 1)


def place_at(ball: list[BallPoint], time: Seconds) -> Point3D:
    """Where the ball is between two points of its path."""
    times = [point["t"] for point in ball]
    places = np.array([point["xyz"] for point in ball])
    return np.array([np.interp(time, times, places[:, axis]) for axis in range(3)])


def old_pixel(
        ball: list[BallPoint], shot: Shot, moment: ExactFrame, late: float,
        camera: Camera) -> PixelPoint:
    """Where the old scene has the ball in a view's picture at a moment."""
    return camera.project(place_at(ball, seconds_from_shot(shot, moment, late))[None])[0]


def find_sightings(
        ball: list[BallPoint], late: dict[Shot, float],
        cameras: CamerasByShot) -> dict[Shot, OldView]:
    """{shot: its sightings of the ball}: in each picture the find nearest the old place."""
    views = {}
    for shot, by_frame in read_pickle(OUT / "resync_seen.pkl")["seen"].items():
        kept = []
        for frame, finds in sorted(by_frame.items()):
            if frame not in cameras[shot] or not finds:
                continue
            expected = old_pixel(ball, shot, frame, late[shot], cameras[shot][frame])
            offs = [np.array(find["xy"]) - expected for find in finds]
            nearest = min(offs, key=np.linalg.norm)
            if np.linalg.norm(nearest) < SAME_BALL:
                kept.append(Sighting(frame, nearest))
        views[shot] = OldView(late[shot], kept)
    return views


def lines_to_ball(
        time: Seconds, ball: list[BallPoint], old_views: dict[Shot, OldView],
        late: dict[Shot, float] | dict[str, float], old_cameras: CamerasByShot,
        cameras: CamerasByShot) -> list[SightLine]:
    """The lines of sight to the ball at a time, by the given clocks and cameras.

    Between two pictures the ball does not move evenly, so its old path is followed in the picture
    and the finds only say how far beside it the ball is.
    """
    lines = []
    for shot, view in old_views.items():
        moment = exact_frame(shot, time, late.get(shot, late.get(str(shot))))
        frame = int(round(moment))
        near = [seen for seen in view.sightings if abs(seen.frame - moment) <= NEAR_IN_TIME]
        if not near or frame not in cameras[shot]:
            continue
        frames = [seen.frame for seen in near]
        off = [np.interp(moment, frames, [seen.off[axis] for seen in near]) for axis in (0, 1)]
        pixel = old_pixel(ball, shot, moment, view.late, old_cameras[shot][frame]) + off
        camera = cameras[shot][frame]
        lines.append(SightLine(camera.position, camera.rays(pixel[None])[0]))
    return lines


if __name__ == "__main__":
    main()
