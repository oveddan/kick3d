"""Write the Workflow definitions of this folder.   python3 -B pipeline/workflows_hosted/motion/build.py

kick3d-motion-joints   pictures -> everybody our RF-DETR Pose sees in each. Any number of pictures a
                       request.
kick3d-motion          numbers only -> the 3D motion of the whole window, and where to look for the
                       ball. One request.
kick3d-ball-pictures   pictures -> what the ball detector (and SAM 3) sees in each.
kick3d-ball-streaks    pictures and a rough flight -> blurred balls along it (pipeline/live/ball.py
                       `streaks`, no model).
kick3d-ball            numbers only -> the ball at contact, its flight and launch speed. One
                       request.

The maths is the live chain's own text; only what reads pictures, asks models or imports is left
out.
"""
import ast
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "live"

# ../build.py is the general one, with the parts every definition is made of
sys.path.insert(0, str(HERE.parent))
import build as base  # noqa: E402

# Parts of a definition, as the JSON the Workflow engine reads: nested, of mixed values.
Definition = dict[str, Any]
Block = dict[str, Any]
Step = dict[str, Any]
Input = dict[str, Any]

# "training c", as the reference runs of the laptop
POSE_MODEL = "3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1"

# ---- what is taken from the live chain
# Of these files everything is taken but the imports and the names listed: what reads pictures, asks
# models or runs the laptop's chain.
NAMES_LEFT_OUT = {
    "body3d": set(),
    "sides": set(),
    "sequence": {
        "Hosted", "Shot", "ask_toes", "build", "make", "timed", "HOSTED_MODELS", "HOSTED_WAIT",
        "HOSTED_AT_ONCE", "clock", "offsets"
    },
    "ball": {
        "HERE", "sys", "Sam", "Detector", "FINDERS", "find", "back_up", "feet_at", "recentre",
        "place", "work", "video_of", "stored", "main"
    },
}
# Of these files only the names listed are taken.
NAMES_TAKEN = {
    "joints": ["NAMES", "SCORE_OURS", "UPRIGHT_BONUS", "KEEP", "TOE_NAMES"],
    "finish": ["beside_foot"],
}
# The order in which the files stand in a definition.
LIVE_FILES = ("joints", "body3d", "sides", "sequence", "ball", "finish")

# ---- the Workflow blocks and models used
WHOLE_LIST = "list_of_values"
# one value a crop, where there is one crop a picture
ONE_VALUE_A_CROP = {"dimensionality_offset": 1}
ONE_VALUE_A_PICTURE = {"is_dimensionality_reference": True}
TURNS_IN_DEGREES = (90, 180, 270)  # degrees: the pose model also sees the crop turned
DETECTOR_CONFIDENCE, DETECTOR_OVERLAP = 0.3, 0.5  # as pipeline/live/ball.py asks the ball detector
SAM3_CONFIDENCE = 0.1  # as pipeline/live/ball.py asks SAM 3


# ---- the text of the live files
def names_defined_by(statement: ast.stmt) -> set[str]:
    """The names a statement at the top of a file defines; none for an import or a docstring."""
    if isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
        return {statement.name}
    targets = []
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, ast.AnnAssign):
        targets = [statement.target]
    parts = [part for target in targets for part in ast.walk(target)]
    return {part.id for part in parts if isinstance(part, ast.Name)}


def text_without_left_out(file: str) -> str:
    """The text of pipeline/live/{file}.py without its imports and without the names in LEFT_OUT.

    So what is left may use the names of imported types only in quotes. Stops with an AssertionError
    if a name to leave out is no longer in the file.
    """
    text = (LIVE / (file + ".py")).read_text()
    statements = ast.parse(text).body
    defined = {name for statement in statements for name in names_defined_by(statement)}
    assert NAMES_LEFT_OUT[file] <= defined, file
    kept = [statement for statement in statements if is_taken(statement, NAMES_LEFT_OUT[file])]
    taken = "\n\n\n".join(ast.get_source_segment(text, statement) for statement in kept)
    # the model `follow` asks unless told otherwise is not there; the blocks always tell it
    return taken.replace("asker=pose.look_vitpose", "asker=None") + "\n"


def is_taken(statement: ast.stmt, left_out: set[str]) -> bool:
    """Whether a statement defines something, and nothing that is to be left out."""
    names = names_defined_by(statement)
    return bool(names) and not names & left_out


def text_from_live(file: str) -> str:
    """What the blocks need of pipeline/live/{file}.py."""
    if file in NAMES_TAKEN:
        return base.source(LIVE / (file + ".py"), *NAMES_TAKEN[file]) + "\n"
    return text_without_left_out(file)


def code_of_number_blocks() -> str:
    """The code of the blocks that work on numbers: live files as FILES, then blocks/motion.py."""
    texts = {file: text_from_live(file) for file in LIVE_FILES}
    assert not any("'''" in text for text in texts.values()), "a live file would end its own quotes"
    entries = ["FILES[%r] = r'''\n%s'''" % (file, text) for file, text in texts.items()]
    blocks = (HERE / "blocks/motion.py").read_text()
    return "\n\n\n".join(["FILES = {}", *entries, blocks])


def code_of_picture_blocks() -> str:
    """The code of the blocks that work on what models saw in pictures."""
    general_blocks = (HERE.parent / "blocks/picture.py").read_text()
    return general_blocks + "\n\n" + (HERE / "blocks/pictures.py").read_text()


# ---- parts of a definition
def make_number_block(kind: str, about: str, inputs: list[str] | dict[str, Input],
                      outputs: dict[str, str], run: str, **more: Any) -> Block:
    """A Python block with the whole of `number_code`, which starts at the function `run`.

    Whole, as the live files are run from FILES: what they use cannot be seen from outside.
    more: further fields of the block's manifest.
    """
    code = code_of_number_blocks()
    block = base.ours(kind, about, inputs, outputs, code, run, **more)
    block["code"]["run_function_code"] = code
    return block


def request_inputs(*names: str) -> list[Input]:
    """Inputs of a Workflow given once a request."""
    return [{"type": "WorkflowParameter", "name": name} for name in names]


def picture_inputs(**kinds: str) -> list[Input]:
    """The input `image`, and further inputs given once a picture. kinds: {name: its kind}."""
    inputs_per_picture = [{
        "type": "WorkflowBatchInput", "name": name, "kind": [kind], "dimensionality": 1
    } for name, kind in kinds.items()]
    return [{"type": "WorkflowImage", "name": "image"}, *inputs_per_picture]


def from_inputs(*names: str) -> dict[str, str]:
    """A step's fields that take the Workflow inputs of the same names."""
    return {name: "$inputs." + name for name in names}


def outputs_of_step(step: str, names: list[str] | dict[str, str]) -> dict[str, str]:
    """The Workflow's outputs that are a step's outputs of the same names."""
    return {name: "$steps.%s.%s" % (step, name) for name in names}


# ---- the definitions
def motion_joints_definition() -> Definition:
    """kick3d-motion-joints."""
    turned = {
        "turned_%d" % degrees: "$steps.pose_%d.predictions" % degrees
        for degrees in TURNS_IN_DEGREES
    }
    inputs = {name: ONE_VALUE_A_CROP for name in ("upright", *turned)}
    inputs["kicker_box"] = {"value_types": ["list"], **ONE_VALUE_A_PICTURE}
    window_block = base.picture_blocks()[0]
    everybody_block = base.ours(
        "EverybodySeen", "The pose model's four answers put back in the full picture.", inputs,
        {"people": WHOLE_LIST}, code_of_picture_blocks(), "run_people")
    collect_step = base.step("EverybodySeen", "people", upright="$steps.pose_0.predictions",
                             kicker_box="$inputs.kicker_box", **turned)
    return base.workflow(picture_inputs(kicker_box=WHOLE_LIST), [window_block, everybody_block],
                         [*pose_steps(), collect_step], outputs_of_step("people", ["people"]))


def pose_steps() -> list[Step]:
    """The steps of kick3d-picture from the kicker's crop to the pose model, with a later model."""
    steps = []
    for step in base.picture_steps():
        name = step["name"]
        if name.startswith("pose_"):
            steps.append({**step, "model_id": POSE_MODEL})
        elif name in ("window", "kicker_crop", "enlarge") or name.startswith("turn_"):
            steps.append(step)
    return steps


def motion_definition() -> Definition:
    """kick3d-motion."""
    inputs = ["views", "fps", "sides", "body"]
    outputs = {"motion": "dictionary", "body": "dictionary", "ball_looks": WHOLE_LIST,
               "verdict": "string"}
    block = make_number_block(
        "Motion3D", "The kicker's 3D motion through the kick, from his joints in all views over "
        "the whole window (live/sequence.py, sides.py, body3d.py).", inputs, outputs, "run_motion",
        accepts_empty_values=True)
    step = base.step("Motion3D", "motion3d", **from_inputs(*inputs))
    return base.workflow(request_inputs(*inputs), [block], [step],
                         outputs_of_step("motion3d", outputs))


def ball_pictures_definition() -> Definition:
    """kick3d-ball-pictures."""
    outputs = {"detector": "$steps.by_detector.outlines", "sam3": "$steps.by_sam3.outlines"}
    return base.workflow(picture_inputs(crop=WHOLE_LIST, sam3_rule="string"),
                         ball_picture_blocks(), ball_picture_steps(), outputs)


def ball_picture_blocks() -> list[Block]:
    """The Python blocks of kick3d-ball-pictures."""
    code, area = code_of_picture_blocks(), {"area": "object_detection_prediction"}
    crop = {"value_types": ["list"]}
    sam3_rule = {"value_types": ["string"], **ONE_VALUE_A_PICTURE}
    return [
        base.ours("GivenArea", "The place to look at, for the stock crop.", {"crop": crop}, area,
                  code, "run_area"),
        base.ours("AskSam3", "Is SAM 3 to look too?",
                  {"detector": ONE_VALUE_A_CROP, "sam3_rule": sam3_rule, "crop": crop}, area, code,
                  "run_ask", accepts_empty_values=True),
        base.ours("Outlines", "What a model saw, as outlines in pixels of the whole picture.",
                  {"found": ONE_VALUE_A_CROP, "crop": ONE_VALUE_A_PICTURE},
                  {"outlines": WHOLE_LIST}, code, "run_outlines", accepts_empty_values=True),
    ]


def ball_picture_steps() -> list[Step]:
    """The steps of kick3d-ball-pictures: the ball detector, and SAM 3 where it is wanted."""
    # A crop is made only where SAM 3 is wanted. The stock condition (continue_if), true for a
    # picture, did not start SAM 3 on that picture's crop, one level deeper.
    # Outlines are two steps: finds from two different crops cannot go into one block
    # (StepInputLineageError).
    return [
        base.step("GivenArea", "area", crop="$inputs.crop"),
        base.step("rf/dynamic_crop@v1", "ball_crop",
                  images="$inputs.image", predictions="$steps.area.area"),
        base.step("rf/roboflow_object_detection_model@v3", "ball_detector",
                  images="$steps.ball_crop.crops", model_id=base.DETECTOR, confidence_mode="custom",
                  custom_confidence=DETECTOR_CONFIDENCE, iou_threshold=DETECTOR_OVERLAP),
        base.step("AskSam3", "ask", detector="$steps.ball_detector.predictions",
                  sam3_rule="$inputs.sam3_rule", crop="$inputs.crop"),
        base.step("rf/dynamic_crop@v1", "sam3_crop",
                  images="$inputs.image", predictions="$steps.ask.area"),
        base.step("rf/sam3@v3", "sam3", images="$steps.sam3_crop.crops",
                  class_names=["soccer ball"], confidence=SAM3_CONFIDENCE,
                  output_format="polygons"),
        base.step("Outlines", "by_detector",
                  found="$steps.ball_detector.predictions", crop="$inputs.crop"),
        base.step("Outlines", "by_sam3", found="$steps.sam3.predictions", crop="$inputs.crop"),
    ]


def ball_definition() -> Definition:
    """kick3d-ball."""
    inputs = ["views", "motion", "body", "finds", "fps", "streaks"]
    outputs = {"ball": "dictionary", "flight": "dictionary", "streak_looks": WHOLE_LIST}
    block = make_number_block(
        "Ball3D", "The ball at contact, its flight and launch speed, from what was seen in all "
        "views (live/ball.py).", inputs, outputs, "run_ball3d", accepts_empty_values=True)
    step = base.step("Ball3D", "ball3d", **from_inputs(*inputs))
    return base.workflow(request_inputs(*inputs), [block], [step],
                         outputs_of_step("ball3d", outputs))


def ball_streaks_definition() -> Definition:
    """kick3d-ball-streaks: one block for all pictures together."""
    outputs = {"streaks": WHOLE_LIST}
    block = make_number_block(
        "BallStreaks", "Blurred balls along a rough flight: what moved between a picture and those "
        "three before and after (live/ball.py `streaks`, no model).",
        {"image": ONE_VALUE_A_PICTURE, "look": {}, "flight": {}}, outputs, "run_streaks",
        output_dimensionality_offset=-1)
    step = base.step("BallStreaks", "streaks", **from_inputs("image", "look", "flight"))
    return base.workflow([*picture_inputs(look="dictionary"), *request_inputs("flight")], [block],
                         [step], outputs_of_step("streaks", outputs))


ALL: dict[str, Callable[[], Definition]] = {
    "kick3d-ball-streaks": ball_streaks_definition,
    "kick3d-motion-joints": motion_joints_definition,
    "kick3d-motion": motion_definition,
    "kick3d-ball-pictures": ball_pictures_definition,
    "kick3d-ball": ball_definition,
}


def main() -> None:
    """Writes every definition of this folder."""
    base.check_live()
    for name, make in ALL.items():
        text = json.dumps(make(), indent=1) + "\n"
        (HERE / (name + ".json")).write_text(text)
        print("wrote", name + ".json", len(text), "characters")


if __name__ == "__main__":
    main()
