"""Builds the comparison of single pictures: a model that sees one picture, and several cameras together.

    pipeline/workflow/.venv/bin/python -B experiments/body/baseline/one_picture_scene/build_scene.py

Reads stored answers and hand marks only, asks no model anything, and writes nothing but
pipeline/live/out/scenes/SCENE_NAME.json. Prints how often each side is right over all the marks.

"Several cameras" is one body for every example: the stored run BODY_RUN, made automatically from ViTPose
in three replays (shots 7, 8 and 9). The live shot was no part of it. It is put into the live pictures
through the live camera that LIVE_CAMERA_RUN solved; the two runs share shot 7, whose frames tell which
instant of the body goes with which live picture.
"""
import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SAM_FOLDER = Path(__file__).resolve().parents[1] / "sam3d"
PROJECT = SAM_FOLDER.parents[3]
sys.path[:0] = [str(SAM_FOLDER), str(PROJECT / "app/scene_format")]
import common  # noqa: E402
import compare  # noqa: E402
from convert import write_scene  # noqa: E402
from drawn import project  # noqa: E402
from fields import (  # noqa: E402
    AXES, FORMAT_NAME, FORMAT_VERSION, JOINT_NAMES, TIME_ZERO, UNITS, Example, PictureJoints, Player,
    Scene, View)
from sources import SCENES, Source  # noqa: E402

SCENE_NAME = "compare-pulisic-one-picture"
TITLE = "Pulisic, one picture or several cameras"
BODY_RUN = PROJECT / "pipeline/live/out/cam-diagnosis/body-after/pulisic/events.jsonl"
LIVE_CAMERA_RUN = PROJECT / "pipeline/workflows_run/out/run4/pulisic/events.jsonl"
KICK_SCENE = SCENES / "k3d-pulisic.json"  # for the video and the shots' first and last frames
HAND = PROJECT / "handmarks"
RF_DETR_ANSWERS = HAND / "score/rfdetr.json"
VITPOSE_ANSWERS = PROJECT / "pipeline/vitpose/predictions.json"
SAM_ANSWERS = SAM_FOLDER / "out_kick"

SHOT_BY_VIEW = {"live": 0, "front": 7, "side": 8}  # the views that were marked by hand
SHARED_SHOT = 7  # in both runs
PICTURE_SIZE = np.array([1920, 1080])
ANKLES = ["left_ankle", "right_ankle"]
BODY_JOINTS = JOINT_NAMES[5:]  # without the face
BADLY_OFF = 0.10  # of his height in the picture; the limit of handmarks/score
ABOUT_THE_SAME = 0.05  # of his height: a smaller difference between the two is not counted

Place = NDArray[np.float64]
Joints = dict[str, Place]  # in pixels of the video
Reader = Callable[[str], Joints]


def main() -> None:
    """Writes the scene and prints the counts."""
    pictures = {frame["id"]: frame for frame in load(HAND / "frames.json")["frames"]}
    heights = {name: known["H_px"] for name, known in
               load(HAND / "score/predictions.json")["pictures"].items()}
    body, views = body_and_views()
    by_views = {name: body_in_picture(body, views, picture) for name, picture in pictures.items()}
    readers: dict[str, Reader] = {"rf-detr": rf_detr(), "vitpose": vitpose(), "sam": sam_3d_body()}
    counts = {}
    for model, read in readers.items():
        counts[model] = count({
            name: (read(name), joints, hand_marks(name), heights[name])
            for name, joints in by_views.items() if joints})
        print(model, json.dumps(counts[model]))
    examples = [
        example_of(chosen, pictures[chosen["picture"]], readers[chosen["model"]](chosen["picture"]),
                   by_views[chosen["picture"]], counts[chosen["model"]], heights[chosen["picture"]])
        for chosen in EXAMPLES]
    for example in examples:
        print(example["title"], example["frame"], [figure["value"] for figure in example["figures"]])
    source = Source(SCENE_NAME, TITLE, "built offline", "experiments/body/baseline/one_picture_scene")
    write_scene(source, scene_of(source, examples, body, views, counts))
    print("written", source.file)


def load(file: Path) -> Any:
    """A decoded file."""
    return json.loads(file.read_text())


# ---- the single models, each on one picture, and the marks

def rf_detr() -> Reader:
    """Stock RF-DETR Pose on the upright cut-out (handmarks/score/rf_run.py)."""
    answers = load(RF_DETR_ANSWERS)
    return lambda name: dict(zip(JOINT_NAMES, np.array(answers[name]["upright"]["pick"]["kp"])))


def vitpose() -> Reader:
    """ViTPose+ huge on the upright cut-out (pipeline/vitpose/run.py)."""
    answers = load(VITPOSE_ANSWERS)["models"]["huge"]["pictures"]
    return lambda name: dict(zip(JOINT_NAMES, np.array(answers[name]["upright"]["xy"])))


def sam_3d_body() -> Reader:
    """SAM 3D Body on the cut-out with his outline; its own joints in the picture."""
    entries = {entry["id"]: entry for entry in load(SAM_ANSWERS / "index.json")["entries"]}

    def read(name: str) -> Joints:
        entry = entries[name]
        middle = np.array(entry["sent"], float) / 2
        answer, problem = compare.read_person(
            load(SAM_ANSWERS / f"raw/{name}.json"), middle, entry["offset"])
        if answer is None:
            raise SystemExit(f"{name}: {problem}")
        (sent,), _ = common.map_model(answer["names"], [answer["kp2"]])
        return dict(zip(common.OURS, compare.to_frame(sent, entry)))

    return read


def hand_marks(name: str) -> Joints:
    """The ankles a person placed before any proposal was shown."""
    marks = load(HAND / f"marks/{name}.json")["blind"]["marks"]
    return {
        joint: np.array([marks[joint]["x"], marks[joint]["y"]]) for joint in ANKLES
        if marks[joint]["status"] == "placed"}


# ---- several cameras

def motion_of(run: Path) -> dict[str, Any]:
    """The body over time that a stored run ended with."""
    events = [json.loads(line) for line in run.read_text().splitlines()]
    return [event for event in events if event["step"] == "body3d_seq"][-1]


def body_and_views() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """The body, and {shot: its frames and cameras, one an instant of the body}."""
    body, other = motion_of(BODY_RUN), motion_of(LIVE_CAMERA_RUN)
    views = {view["shot"]: view for view in body["views"] if view["used"]}
    others = {view["shot"]: view for view in other["views"] if view["used"]}
    live, shared = others[SHOT_BY_VIEW["live"]], others[SHARED_SHOT]
    place_in_other = {frame: place for place, frame in enumerate(shared["frames"])}
    places = [place_in_other.get(frame) for frame in views[SHARED_SHOT]["frames"]]
    views[SHOT_BY_VIEW["live"]] = {
        "contact": live["contact"],
        **{key: [None if place is None else live[key][place] for place in places]
           for key in ("frames", "cameras")}}
    return body, views


def body_in_picture(
        body: dict[str, Any], views: dict[int, dict[str, Any]], picture: dict[str, Any]) -> Joints:
    """The body through the camera of one marked picture; empty if the 3D does not reach it."""
    view = views[SHOT_BY_VIEW[picture["view"]]]
    if picture["frame"] not in view["frames"]:
        return {}
    instant = view["frames"].index(picture["frame"])
    if view["cameras"][instant] is None:
        return {}
    known = [(name, joint) for name, joint in zip(body["names"], body["joints"][instant]) if joint]
    pixels = project(view["cameras"][instant], np.array([joint for _, joint in known]), PICTURE_SIZE)
    return {name: pixel for (name, _), pixel in zip(known, pixels)}


# ---- the numbers

def count(rows: dict[str, tuple[Joints, Joints, Joints, float]]) -> dict[str, Any]:
    """Both sides against every ankle marked by hand in the pictures the 3D reaches."""
    shares = [
        (name, *(float(np.linalg.norm(side[ankle] - mark)) / height for side in (alone, together)))
        for name, (alone, together, marks, height) in rows.items()
        for ankle, mark in marks.items() if ankle in together]
    gains = [alone - together for _, alone, together in shares]
    return dict(
        ankles=len(shares), pictures=len({name for name, _, _ in shares}),
        nearer=sum(gain > ABOUT_THE_SAME for gain in gains),
        same=sum(abs(gain) <= ABOUT_THE_SAME for gain in gains),
        further=sum(gain < -ABOUT_THE_SAME for gain in gains),
        badly_off_alone=sum(alone > BADLY_OFF for _, alone, _ in shares),
        badly_off_together=sum(together > BADLY_OFF for _, _, together in shares),
        pictures_badly_off_together=sorted({
            name for name, _, together in shares if together > BADLY_OFF}))


def counts_in_words(counts: dict[str, Any]) -> list[str]:
    """How often each side is right, for the screen."""
    return [
        f"The {counts['ankles']} hand-marked ankles that the 3D reaches, in {counts['pictures']} "
        f"pictures: several cameras nearer {counts['nearer']}, about the same {counts['same']}, "
        f"further off {counts['further']}.",
        f"Off by more than a tenth of his height: {counts['badly_off_alone']} for this model alone, "
        f"{counts['badly_off_together']} for several cameras."]


# ---- the scene

EXAMPLES = [
    dict(
        picture="live_+000", model="rf-detr", name="Stock RF-DETR Pose, this picture alone",
        title="Contact: his kicking leg is put on the defender",
        lines=["The live picture was not used for the blue body: it comes from three replays."]),
    dict(
        picture="side_+010", model="vitpose", name="ViTPose, this picture alone",
        title="In the air: left and right are swapped", lines=[]),
    dict(
        picture="side_+002", model="sam", name="SAM 3D Body, this picture alone",
        title="Just after contact: both legs in the wrong place", lines=[]),
]


def example_of(
        chosen: dict[str, Any], picture: dict[str, Any], alone: Joints, together: Joints,
        counts: dict[str, Any], height: float) -> Example:
    """One example: the joints, the marks, and the misses of the two ankles in numbers."""
    marks = hand_marks(chosen["picture"])
    alone_off, together_off = (
        {joint: float(np.linalg.norm(side[joint] - mark)) for joint, mark in marks.items()}
        for side in (alone, together))
    return Example(
        title=chosen["title"], shot=SHOT_BY_VIEW[picture["view"]], frame=picture["frame"],
        one_picture=on_picture(chosen["name"], alone),
        several_views=on_picture("Several cameras combined", together),
        hand_marks={joint: rounded(mark) for joint, mark in marks.items()},
        wrong_joints=[joint for joint, off in alone_off.items() if off > BADLY_OFF * height],
        figures=[
            dict(value=pixels(alone_off), label=share_of_height(alone_off, height)),
            dict(value=pixels(together_off), label=share_of_height(together_off, height))],
        lines=[*chosen["lines"], *counts_in_words(counts)])


def on_picture(name: str, joints: Joints) -> PictureJoints:
    """The joints that are drawn, rounded."""
    return PictureJoints(
        name=name, joints={joint: rounded(joints[joint]) for joint in BODY_JOINTS if joint in joints})


def pixels(off: dict[str, float]) -> str:
    """The misses of the left and the right ankle."""
    return " and ".join(f"{off[ankle]:.0f}" for ankle in ANKLES) + " px"


def share_of_height(off: dict[str, float], height: float) -> str:
    """The same misses as shares of his height in this picture."""
    shares = " and ".join(f"{100 * off[ankle] / height:.0f}%" for ankle in ANKLES)
    return f"left and right ankle from the hand mark: {shares} of his height"


def rounded(numbers: Any, decimals: int = 2) -> list[float]:
    """Plain rounded numbers."""
    return [round(float(number), decimals) for number in numbers]


def scene_of(
        source: Source, examples: list[Example], body: dict[str, Any], views: dict[int, dict[str, Any]],
        counts: dict[str, Any]) -> Scene:
    """The whole file. It carries the 3D body too, though the page shows only the pictures."""
    kick = load(KICK_SCENE)
    changed = max(file.stat().st_mtime for file in (BODY_RUN, RF_DETR_ANSWERS, VITPOSE_ANSWERS))
    instants = len(body["times"])
    player = Player(
        id="kicker", role="kicker", name="Several cameras combined", team=None, shirt_number=None,
        kicking_foot=None, times=body["times"],
        joints=[[joint and rounded(joint, 3) for joint in joints] for joints in body["joints"]],
        toes=None, support=None, score=None, miss_cm=None, verdict=body["verdict"], why=body["why"],
        doubtful=[])
    return Scene(
        format=FORMAT_NAME, version=FORMAT_VERSION, name=source.name, title=source.title,
        kind="comparison",
        captions=dict(figures=[], lines=[
            "White crosses: ankles marked by hand before any model’s answer was shown. One kick, stored "
            "answers.",
            "Several cameras: one automatic 3D body from ViTPose in three replays, drawn through this "
            "picture’s camera."]),
        examples=examples,
        made=dict(
            how=source.kind, date=date.fromtimestamp(changed).isoformat(), source=source.source,
            by_hand=[
                "The single models were given him cut out of the picture; the cut came from the "
                "hand-marking tool, and SAM 3D Body’s from our hand-assisted body."]),
        units=UNITS, axes=AXES, time_zero=TIME_ZERO, video=kick["video"], joint_names=JOINT_NAMES,
        players=[player],
        ball=dict(points=[], speed_off_foot=dict(
            metres_per_second=None, verdict=None, show=False, why=["left out on purpose"])),
        events=[dict(name="contact", t=0.0, player=None)],
        views=[
            view_of(shot, views[shot], shown, body["times"], instants)
            for shown in kick["views"] if (shot := shown["shot"]) in views],
        sound_shot=SHOT_BY_VIEW["live"], quality=dict(comparison=counts))


def view_of(
        shot: int, view: dict[str, Any], shown: View, times: list[float], instants: int) -> View:
    """One shot with the cameras that the body is drawn through."""
    is_live = shot == SHOT_BY_VIEW["live"]
    return View(
        shot=shot, title=shown["title"], first_frame=shown["first_frame"],
        last_frame=shown["last_frame"], contact_frame=view["contact"], speed=1.0, used=not is_live,
        why=["the body was made without this shot"] if is_live else [],
        times=times, frames=view["frames"], cameras=view["cameras"],
        fit_px=dict(kicker=[None] * instants))


if __name__ == "__main__":
    main()
