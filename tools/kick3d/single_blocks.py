"""One block of the pipeline at a time. Each calls the code the chain calls, and returns plain JSON values.

Places in a picture are pixels of 1920 x 1080, as everywhere in the pipeline; places on the pitch are meters
from the middle of the goal line. The imports are in the functions: each block needs other packages.
"""
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import services
from chain_steps import LOCAL_PROGRAMS, PIPELINE, load_chain, programs_needed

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


def read_definition(name: str) -> Answer:
    """The Workflow definition of a step."""
    return json.loads((PIPELINE / load_chain().STEPS[name][1]).read_text())


def needs_kit(definition: Answer) -> bool:
    """Whether a definition uses the camera workers and the networks (pipeline/workflows_run/kit.py)."""
    return "kit." in json.dumps(definition)


def starts_poses(definition: Answer) -> bool:
    """Whether a definition asks the ViTPose that `start_poses` starts."""
    return LOCAL_PROGRAMS["kit.look_at_person"] in programs_needed(definition)


def weights_needed(name: str) -> tuple[str, ...]:
    """The weights that must be on this machine for a Workflow that runs here."""
    if name not in load_chain().STEPS or is_hosted(name):
        return ()
    definition = read_definition(name)
    return (services.CAMERA_WEIGHTS if needs_kit(definition) else ()) + (
        services.POSE_WEIGHTS if starts_poses(definition) else ())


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
    definition = read_definition(name)
    if not needs_kit(definition):  # then the engine is enough
        sys.path[:0] = [str(PIPELINE / "workflows_run"), str(PIPELINE / "workflows_local")]
        import engine
        import kit
        kit.paths()
        return engine.plain(engine.run(definition, inputs)[0])
    with tempfile.NamedTemporaryFile(prefix="kick3d-poses-", suffix=".txt") as log_of_poses:
        modules = chain.load_modules()
        try:
            if starts_poses(definition):
                modules.kit.start_poses(Path(log_of_poses.name))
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
