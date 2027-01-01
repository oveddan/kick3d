"""One block of the pipeline at a time. Each calls the code the chain calls, and returns plain JSON values.

Places in a picture are pixels of 1920 x 1080, as everywhere in the pipeline; places on the pitch are meters
from the middle of the goal line. The imports are in the functions: each block needs other packages.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from chain_steps import PIPELINE, PROJECT, load_chain

Answer = dict[str, Any]
WHOLE_PICTURE = [0, 0, 1000, 1000]  # as a kicker's box: top, left, bottom, right in thousandths
PICTURE_FILE = "picture_file"  # {"picture_file": PATH} in the inputs of a Workflow stands for that picture


class BlockFailed(Exception):
    """Why a block gave no answer."""


def with_pictures(value: Any, as_picture: Any) -> Any:
    """The inputs of a Workflow with every {"picture_file": PATH} turned into the picture."""
    if isinstance(value, dict):
        if set(value) == {PICTURE_FILE}:
            return as_picture(value[PICTURE_FILE])
        return {key: with_pictures(part, as_picture) for key, part in value.items()}
    return [with_pictures(part, as_picture) for part in value] if isinstance(value, list) else value


def is_hosted(name: str) -> bool:
    """Whether a Workflow runs at Roboflow, where each request is paid."""
    chain = load_chain()
    return name in chain.STEPS and chain.STEPS[name][0] == chain.HOSTED


def ask_workflow(name: str, inputs: Answer) -> list[Answer]:
    """The answer of one Workflow definition of the chain, a row for each picture given: at Roboflow, which
    is a paid request, or by the engine on this machine, whichever `steps` says."""
    chain = load_chain()
    if name not in chain.STEPS:
        raise BlockFailed("no Workflow called %s; `steps` lists them" % name)
    where, file = chain.STEPS[name]
    sys.path[:0] = [str(PIPELINE / "workflows_hosted")]
    import hosted
    inputs = with_pictures(inputs, hosted.image)
    if where == chain.HOSTED:
        return hosted.run("../" + file.removesuffix(".json"), inputs)[0]
    with tempfile.NamedTemporaryFile(prefix="kick3d-poses-", suffix=".txt") as log_of_poses:
        modules = chain.start_everything(Path(log_of_poses.name))
        try:
            definition = json.loads((PIPELINE / file).read_text())
            return modules.engine.plain(modules.engine.run(definition, inputs)[0])
        finally:
            modules.kit.stop()


def find_cuts(video: Path) -> Answer:
    """{shots: [[first frame, last frame, how it begins], ...], fps, frames}. On this machine, free."""
    return ask_workflow("video-to-shots", {"path": str(video)})[0]


def solve_camera(video: Path, frame: int, shot: list[int] | None, drawing: Path | None) -> Answer:
    """The camera of one frame: {accepted, camera, score, method, why, ...}. On this machine, free.

    shot: its first and last frame, in which the solver may look for help; found by the cuts if not given.
    drawing: folder for the picture with the lines drawn on it, if the camera is accepted.
    """
    if shot is None:
        shots = find_cuts(video)["shots"]
        shot = next((found for found in shots if found[0] <= frame <= found[1]), None)
        if shot is None:
            raise BlockFailed("frame %d is not in the video" % frame)
    with tempfile.TemporaryDirectory() as nowhere:
        name = "camera_0_%d_%%s.jpg" % frame  # %s: the solver puts the name of its method there
        return ask_workflow("contact-to-camera", {
            "path": str(video), "n": 0, "shot": [*shot[:2], "start"], "frame": frame,
            "kicker_box": WHOLE_PICTURE, "drawing": str((drawing or Path(nowhere)) / name)})[0]["found"]


def find_joints(picture_file: Path, box: list[float]) -> Answer:
    """The 17 joints of the person in the box: {people: [{xy, conf, score, turn}, ...], ...}, the surer first.
    From the ViTPose service on this machine, free."""
    sys.path[:0] = [str(PIPELINE / "live"), str(PIPELINE / "workflows_run")]
    import cv2
    import joints
    import kit
    picture = cv2.imread(str(picture_file))
    if picture is None:
        raise BlockFailed("not a picture: %s" % picture_file)
    try:
        found = joints.look_vitpose(kit.full(picture), box)
    except joints.PoseError as error:
        raise BlockFailed(str(error)) from error
    people = [dict(person, xy=person["xy"].tolist(), conf=person["conf"].tolist()) for person in found["people"]]
    return dict(found, people=people, names=joints.NAMES)


def solve_body(views: list[Answer]) -> Answer:
    """One 3D body from joints in several views with known cameras, as the `body3d` event has it.

    views: [{"shot", "camera": {position, rotation, focal, k1}, "score", "people": [{xy, conf, score}]}, ...],
    `camera` and `score` as `camera` gives them, `people` as `joints` does. On this machine, free.
    """
    sys.path[:0] = [str(PIPELINE / "live")]
    import body3d
    return body3d.solve(views)


def rerun_from_cameras(run_folder: Path, out: Path, video: Path | None, more: list[str]) -> int:
    """Joints and 3D again from the contact frames and cameras of a stored run, by the older chain. Returns
    its exit status. Free without the ball and with ViTPose."""
    command = [sys.executable, "-B", "-u", str(PIPELINE / "live/run.py"), *([str(video)] if video else []),
               "--from-run", str(run_folder), "--out", str(out), "--pose", "vitpose", *more]
    return subprocess.run(command, cwd=PROJECT, check=False).returncode
