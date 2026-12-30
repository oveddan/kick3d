"""A work folder made from what is stored: which views, their clocks, a camera for every picture.

For an experiment that adds to a finished whole move (goalkeeper.py). Nothing here looks for the ball
and nothing is paid for. Two ways:

- The clip has a stored whole-move scene: everything is read from that file, so whatever is made in the
  folder is on the scene's own clock and seen by the scene's own cameras.
- It has none: the first steps of run.py are run on the stored live run, up to the clocks.

The folder has the files the steps of pipeline/whole_move/ read: state.json, clocks.json, long_cams.pkl,
live_events.jsonl, pts.json. This file must not import `clip`, which reads that folder.
"""
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

import quick
from run import POSE_SERVICE, WholeMove
from setup_views import packet_times
from tell import STARTED

HERE = Path(__file__).resolve().parent
SCENES = HERE.parent / "live/out/scenes"
FREE_CUTS = "looks,short,cameras"  # not "tiles", which asks for the ball in every view at once
FEWEST_VIEWS = 2


def stored_scene(name: str) -> tuple[dict | None, Path | None]:
    """The clip's whole-move scene, and its file: the one shown, else one a refusal kept in its folder."""
    for file in (SCENES / ("auto-%s.json" % name), HERE / "out" / name / "scene.json",
                 HERE / "out" / ("fixes_" + name) / "scene.json"):
        if file.exists():
            return json.loads(file.read_text()), file
    return None, None


def is_shown(file: Path) -> bool:
    """Whether a scene is one the page may show: no part of it was refused."""
    return file.parent == SCENES


def camera_record(packed: list[float]) -> dict[str, Any]:
    """A camera of a scene file (app/scene_format/fields.py) as pipeline/live/cam/ptz_track.py stores it."""
    return dict(position=packed[:3], rotation=np.reshape(packed[3:12], (3, 3)).tolist(),
                focal=packed[12], k1=packed[13], size=[1920, 1080])


def from_scene(scene: dict, move: WholeMove) -> None:
    """Writes the folder's files from a scene."""
    views = [view for view in scene["views"] if view["used"]]
    rate = scene["video"]["fps"]
    late, cameras = {}, {}
    for view in views:
        # The scene's times have the view's lateness in them: views.py's frames_from_pass, solved for it.
        lateness = [seconds * rate - (frame - view["contact_frame"]) * view["speed"]
                    for seconds, frame in zip(view["times"], view["frames"])]
        late[str(view["shot"])] = float(np.median(lateness))
        cameras[view["shot"]] = dict(cams={
            frame: camera_record(camera) for frame, camera in zip(view["frames"], view["cameras"])
            if frame is not None and camera is not None})
    state = dict(
        video=str(move.video), run=str(move.folder / "live_events.jsonl"), frames_per_second=rate,
        shots=sorted(cameras), left_out={},
        window=[min(view["times"][0] for view in views), max(view["times"][-1] for view in views)],
        kick_frame={view["shot"]: view["contact_frame"] for view in views},
        shot_range={view["shot"]: [view["first_frame"], view["last_frame"]] for view in views},
        shot_speed={view["shot"]: view["speed"] for view in views if view["speed"] != 1.0},
        cuts=[], frames_read=scene["video"]["frames"], launch_place=[0.0, 0.0, 0.0],
        launch_velocity=[0.0, 0.0, 0.0], kicking_ankle=None, followed=[], scorer_wears_white=False)
    (move.folder / "state.json").write_text(json.dumps(state, indent=1))
    (move.folder / "clocks.json").write_text(json.dumps(dict(late=late, how="from the scene")))
    (move.folder / "long_cams.pkl").write_bytes(pickle.dumps(cameras))
    (move.folder / "pts.json").write_text(json.dumps(packet_times(move.video)))


def from_live_run(move: WholeMove) -> None:
    """Runs run.py's own steps up to the clocks: cameras, the scorer in each view, how late each view is."""
    (move.folder / "pts.json").write_text(json.dumps(packet_times(move.video)))
    move.watch_cameras()
    state = move.choose_views()
    if len(state["shots"]) < FEWEST_VIEWS:
        raise SystemExit("only %d view shows enough before the shot: %s" % (
            len(state["shots"]), state["left_out"]))
    shirt = move.pool.submit(move.step, "shirt")
    move.gather_cameras(state["shots"])
    shirt.result()
    move.gather_scorer(state["shots"])
    move.step("clocks_agree")


def prepare(events: Path, video: Path, name: str,
            folder_name: str) -> tuple[WholeMove, dict | None, Path | None]:
    """The folder pipeline/whole_move/out/FOLDER_NAME, with our own pose service going: `end_all` stops it."""
    scene, scene_file = stored_scene(name)
    if events.is_dir():
        events = events / "events.jsonl"
    os.environ[quick.VARIABLE] = FREE_CUTS
    move = WholeMove(events.resolve(), video.resolve(), folder_name)
    try:
        move.live.look()
        move.live.keep(move.folder / "live_events.jsonl")
        if scene is not None:
            from_scene(scene, move)
        else:
            from_live_run(move)
        move.poses.result()
        if POSE_SERVICE not in os.environ:  # run.py would go on with the one of the live page
            raise SystemExit("our own pose service did not start")
    except BaseException:
        move.end_all()
        raise
    os.environ.pop(STARTED, None)  # the steps called from here on have nobody to tell
    return move, scene, scene_file
