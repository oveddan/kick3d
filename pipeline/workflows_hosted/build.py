"""Write the Workflow definitions of this folder.   python3 -B pipeline/workflows_hosted/build.py

kick3d-picture         a contact picture -> the kicker's joints and the ball, drawn on it as well.
kick3d-pick            the sheets of all shots -> which shots show the kick.
kick3d-contact         a sheet of numbered tiles -> the rough contact frame.
kick3d-contact-goal    the same, told which contact is meant; it may answer that the shot has none.
kick3d-contact-judge   the contacts of all shots on one sheet -> which are the scoring contact.
kick3d-body            people in several views with known cameras -> one 3D body.
kick3d-views-to-body   the first and the last in one.

A definition is stock blocks of Roboflow, and Python blocks from blocks/. The other build scripts
(motion/, contact_exact/, pipeline/workflows_run/) import this file for what every definition is made of.
"""
import ast
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "live"
PICK = HERE.parent / "step1/pick"
PROMPTS = HERE / "prompts"  # texts that are the default of an input

# Parts of a definition, as the JSON the Workflow engine reads: nested, of mixed values.
Definition = dict[str, Any]
Block = dict[str, Any]
Step = dict[str, Any]
Input = dict[str, Any]

# ---- the models
POSE = "3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1"
DETECTOR = "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1"
GEMINI = "gemini-4-argon"  # the live chain's chat model
# Not a key: it says that Roboflow's own is to be used, paid in the workspace's credits.
GEMINI_KEY = "rf_key:account"

TURNS = (90, 180, 270)  # degrees: the pose model also sees the kicker's crop turned
CROP_SIDE = 780  # pixels: the crop is made this large for the pose model, SIZE in blocks/picture.py
POSE_CONFIDENCE = 0.05  # of a person, as pipeline/live/joints.py asks
DETECTOR_CONFIDENCE, DETECTOR_OVERLAP = 0.3, 0.5  # as pipeline/live/ball.py asks the ball detector
SAM3_CONFIDENCE = 0.1  # as pipeline/live/ball.py asks SAM 3

# Most tokens of an answer, its thinking included.
TOKENS_FOR_ONE_SHOT = 6000
TOKENS_FOR_ALL_SHOTS = 16000

ROUGH_TILES = 36  # on the sheet the rough contact frame is picked from

# ---- how the picture is drawn
BONES = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (7, 9),
         (6, 8), (8, 10), (0, 5), (0, 6))  # pairs of joints, counted from 0
EDGES = [[first + 1, second + 1] for first, second in BONES]  # the stock block counts from 1
PINK, WHITE = "#FF00AA", "#FFFFFF"

# ---- kinds of values, by the engine's names for them
DETECTIONS = "object_detection_prediction"
WHOLE_LIST = "list_of_values"
SELECT = ["input_parameter", "step_output"]
A_LIST = {"value_types": ["list"]}
ONE_VALUE_A_PICTURE = {"is_dimensionality_reference": True}
ONE_VALUE_A_CROP = {"dimensionality_offset": 1}  # where there is one crop a picture

IMPORTS = ["import cv2", "import numpy as np", "import supervision as sv"]
BETWEEN_PARTS = "\n\n\n"


# ---- text taken out of a Python file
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


def names_used_by(statement: ast.stmt) -> set[str]:
    """Every plain name in a statement, those it defines by assignment included."""
    return {part.id for part in ast.walk(statement) if isinstance(part, ast.Name)}


def only(code: str, run: str) -> str:
    """The part of the code that the function `run` uses, in its own order, and all imports.

    Every block carries its own copy of what it needs.
    """
    statements = ast.parse(code).body
    wanted, known = {run}, set()
    while wanted != known:
        known = wanted
        used = [names_used_by(statement) for statement in statements
                if names_defined_by(statement) & known]
        wanted = known.union(*used)
    kept = [statement for statement in statements if names_defined_by(statement) & wanted
            or isinstance(statement, (ast.Import, ast.ImportFrom))]
    return BETWEEN_PARTS.join(ast.get_source_segment(code, statement) for statement in kept) + "\n"


def source(path: Path, *names: str) -> str:
    """The named functions and constants of a file of the live chain, as they are written there.

    Raises KeyError if one is not there, or not a function or a plain `NAME = value`.
    """
    text = path.read_text()
    found = {}
    for statement in ast.parse(text).body:
        is_plain = isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name)
        if is_plain or isinstance(statement, ast.FunctionDef):
            name = statement.targets[0].id if is_plain else statement.name
            found[name] = ast.get_source_segment(text, statement)
    return BETWEEN_PARTS.join(found[name] for name in names)


def value(path: Path, name: str) -> Any:  # Any: whatever the constant is
    """The value of a constant of a live file. COARSE is made with SPLIT, so that is run first."""
    needed = ["SPLIT", name] if name == "COARSE" else [name]
    namespace = {}
    exec("\n".join(source(path, one) for one in needed), namespace)  # noqa: S102  (our own file)
    return namespace[name]


# ---- parts of a definition
def ours(kind: str, about: str, inputs: list[str] | dict[str, Input], outputs: dict[str, str],
         code: str, run: str, **more: Any) -> Block:
    """A Python block that starts at the function `run` of `code`.

    inputs: names, or {name: more about it}. outputs: {name: kind}. more: further fields of the
    block's manifest.
    """
    fields = inputs if isinstance(inputs, dict) else {name: {} for name in inputs}
    block_inputs = {
        name: {"type": "DynamicInputDefinition", "selector_types": SELECT, **field}
        for name, field in fields.items()}
    block_outputs = {
        name: {"type": "DynamicOutputDefinition", "kind": [kind_of_value] if kind_of_value else []}
        for name, kind_of_value in outputs.items()}
    manifest = {"type": "ManifestDescription", "block_type": kind, "description": about,
                "inputs": block_inputs, "outputs": block_outputs, **more}
    python = {"type": "PythonCode", "run_function_code": only(code, run),
              "run_function_name": run, "imports": list(IMPORTS)}
    return {"type": "DynamicBlockDefinition", "manifest": manifest, "code": python}


def step(kind: str, name: str, **fields: Any) -> Step:
    """One step. kind: a Python block's, or a stock block's with "rf/" for "roboflow_core/"."""
    return {"type": kind.replace("rf/", "roboflow_core/"), "name": name, **fields}


def json_outputs(selectors: dict[str, str]) -> list[dict[str, str]]:
    """Outputs of a Workflow. selectors: {name: the step's output it is}."""
    return [{"type": "JsonField", "name": name, "selector": selector}
            for name, selector in selectors.items()]


def workflow(inputs: list[Input], blocks: list[Block], steps: list[Step],
             outputs: dict[str, str]) -> Definition:
    """A whole definition. outputs: {name: the step's output it is}."""
    return {"version": "1.0", "inputs": inputs, "dynamic_blocks_definitions": blocks,
            "steps": steps, "outputs": json_outputs(outputs)}


def image_input(name: str) -> Input:
    """An input that takes one picture or many."""
    return {"type": "WorkflowImage", "name": name}


def request_input(name: str) -> Input:
    """An input given once a request."""
    return {"type": "WorkflowParameter", "name": name}


def prompt_input(file: str) -> Input:
    """The input `prompt`: the whole question to the model. If it is not given, this file's text."""
    return dict(request_input("prompt"), default_value=(PROMPTS / file).read_text().strip())


def input_per_picture(name: str, kind: str) -> Input:
    """An input given once a picture."""
    return {"type": "WorkflowBatchInput", "name": name, "kind": [kind], "dimensionality": 1}


def gemini(name: str, images: str, prompt: str, tokens: int) -> Step:
    """Roboflow's Gemini block with the live chain's chat model. tokens: most of an answer."""
    return step("rf/google_gemini@v8", name, images=images, task_type="unconstrained",
                prompt=prompt, model_version=GEMINI, thinking_level="low", max_tokens=tokens,
                api_key=GEMINI_KEY)


# ---- kick3d-picture: joints and ball in one picture
def picture() -> Definition:
    """kick3d-picture."""
    outputs = {
        "kicker": "$steps.pick.kicker", "people": "$steps.pick.people",
        "pixels_per_metre": "$steps.pick.pixels_per_metre", "ball": "$steps.ball.ball",
        "ball_candidates": "$steps.ball.candidates", "asked_sam3": "$steps.ball.asked_sam3",
        "picture": "$steps.draw_ball.image"}
    return workflow([image_input("image"), input_per_picture("kicker_box", WHOLE_LIST)],
                    picture_blocks(), picture_steps() + drawing_steps(), outputs)


def picture_blocks() -> list[Block]:
    """The Python blocks of kick3d-picture: first the kicker's window, then who he is, the ball."""
    code = (HERE / "blocks/picture.py").read_text()
    answers = ("upright", *("turned_%d" % degrees for degrees in TURNS))
    kicker_window = ours(
        "KickerWindow",
        "The square round the kicker's box; the whole picture if there is no box.",
        {"kicker_box": A_LIST}, {"area": DETECTIONS}, code, "run_window")
    pick_kicker = ours(
        "PickKicker", "Puts the four answers of the pose model back in the full picture and picks "
        "the kicker by the live chain's rule.",
        {**{name: ONE_VALUE_A_CROP for name in answers},
         "kicker_box": {**A_LIST, **ONE_VALUE_A_PICTURE}},
        {"people": WHOLE_LIST, "kicker": "dictionary", "skeleton": "keypoint_detection_prediction",
         "pixels_per_metre": "float", "foot_area": DETECTIONS},
        code, "run_pick")
    pick_ball = ours(
        "PickBall", "The ball: of the finds of a ball's size, the surest one near an ankle.",
        {"kicker": ONE_VALUE_A_PICTURE, "pixels_per_metre": {}, "detector": ONE_VALUE_A_CROP,
         "sam3": ONE_VALUE_A_CROP},
        {"ball": "dictionary", "candidates": WHOLE_LIST, "shown": DETECTIONS,
         "asked_sam3": "boolean"},
        code, "run_ball", accepts_empty_values=True)
    return [kicker_window, pick_kicker, pick_ball]


def picture_steps(image: str = "$inputs.image", box: str = "$inputs.kicker_box") -> list[Step]:
    """The steps from a picture and the kicker's box to his joints and the ball."""
    return [*pose_steps(image, box), *ball_steps(image)]


def pose_steps(image: str, box: str) -> list[Step]:
    """The kicker's crop, the pose model on it four ways up, and who of the people is the kicker."""
    enlarged = "$steps.enlarge.image"
    turns = [step("rf/image_preprocessing@v1", "turn_%d" % degrees, image=enlarged,
                  task_type="rotate", rotation_degrees=degrees) for degrees in TURNS]
    turned_pictures = {degrees: "$steps.turn_%d.image" % degrees for degrees in TURNS}
    poses = [step("rf/roboflow_keypoint_detection_model@v3", "pose_%d" % degrees, images=picture,
                  model_id=POSE, confidence_mode="custom", custom_confidence=POSE_CONFIDENCE,
                  keypoint_confidence=0.0)
             for degrees, picture in {0: enlarged, **turned_pictures}.items()]
    turned_answers = {"turned_%d" % degrees: "$steps.pose_%d.predictions" % degrees
                      for degrees in TURNS}
    return [
        step("KickerWindow", "window", kicker_box=box),
        step("rf/dynamic_crop@v1", "kicker_crop", images=image, predictions="$steps.window.area"),
        step("rf/image_preprocessing@v1", "enlarge", image="$steps.kicker_crop.crops",
             task_type="resize", width=CROP_SIDE, height=CROP_SIDE),
        *turns,
        *poses,
        step("PickKicker", "pick", upright="$steps.pose_0.predictions", kicker_box=box,
             **turned_answers),
    ]


def ball_steps(image: str) -> list[Step]:
    """The ball detector round the kicker's feet; SAM 3 only where that saw nothing."""
    foot_crops, detector_finds = "$steps.foot_crop.crops", "$steps.ball_detector.predictions"
    return [
        step("rf/dynamic_crop@v1", "foot_crop", images=image, predictions="$steps.pick.foot_area"),
        step("rf/roboflow_object_detection_model@v3", "ball_detector", images=foot_crops,
             model_id=DETECTOR, confidence_mode="custom", custom_confidence=DETECTOR_CONFIDENCE,
             iou_threshold=DETECTOR_OVERLAP),
        step("rf/continue_if@v1", "if_no_ball", next_steps=["$steps.sam3"],
             evaluation_parameters={"found": detector_finds},
             condition_statement=is_empty("found")),
        step("rf/sam3@v3", "sam3", images=foot_crops, class_names=["soccer ball"],
             confidence=SAM3_CONFIDENCE, output_format="polygons"),
        step("PickBall", "ball", kicker="$steps.pick.kicker",
             pixels_per_metre="$steps.pick.pixels_per_metre", detector=detector_finds,
             sam3="$steps.sam3.predictions"),
    ]


def is_empty(parameter: str) -> dict[str, Any]:
    """The condition, in the engine's own language, that a list given to `continue_if` is empty."""
    length = {"type": "DynamicOperand", "operand_name": parameter,
              "operations": [{"type": "SequenceLength"}]}
    equals_zero = {"type": "BinaryStatement", "comparator": {"type": "(Number) =="},
                   "left_operand": length, "right_operand": {"type": "StaticOperand", "value": 0}}
    return {"type": "StatementGroup", "statements": [equals_zero]}


def drawing_steps() -> list[Step]:
    """Bones, joints and ball drawn on the picture."""
    skeleton = "$steps.pick.skeleton"
    return [
        step("rf/keypoint_visualization@v1", "draw_bones", image="$inputs.image",
             predictions=skeleton, annotator_type="edge", edges=EDGES, color=PINK, thickness=3),
        step("rf/keypoint_visualization@v1", "draw_joints", image="$steps.draw_bones.image",
             predictions=skeleton, annotator_type="vertex", color=WHITE, radius=3),
        step("rf/circle_visualization@v1", "draw_ball", image="$steps.draw_joints.image",
             predictions="$steps.ball.shown", thickness=2),
    ]


# ---- kick3d-pick and kick3d-contact: Gemini on the sheets of the shots
def shots_code() -> str:
    """The code of the blocks of both: the live picker's words and rules, then blocks/shots.py."""
    labels = source(PICK / "label_shots.py", "SHOT_KINDS", "KINDS", "ENUMS", "CONSOLIDATE_PROMPT",
                    "span", "shot_lines")
    main_kinds = source(PICK / "common.py", "MAIN_KINDS")
    return BETWEEN_PARTS.join([labels, main_kinds, (HERE / "blocks/shots.py").read_text()])


def pick() -> Definition:
    """kick3d-pick: each shot is described on its own, then all are judged together."""
    shots, fps = "$inputs.shots", "$inputs.fps"
    label = "$steps.label.label"
    steps = [
        gemini("describe", "$inputs.sheets", value(PICK / "label_shots.py", "SHOT_PROMPT"),
               TOKENS_FOR_ONE_SHOT),
        step("ReadLabel", "label", answer="$steps.describe.output"),
        step("WholeVideo", "whole", sheets="$inputs.sheets", labels=label, shots=shots, fps=fps),
        gemini("judge", "$steps.whole.picture", "$steps.whole.prompt", TOKENS_FOR_ALL_SHOTS),
        step("Picks", "picks", labels=label, kick_seen="$steps.label.kick_seen",
             answer="$steps.judge.output", shots=shots),
    ]
    return workflow([image_input("sheets"), request_input("shots"), request_input("fps")],
                    pick_blocks(), steps, {"labels": label, "picks": "$steps.picks.picks"})


def pick_blocks() -> list[Block]:
    """The Python blocks of kick3d-pick. The last two take all shots at once."""
    code = shots_code()
    return [
        ours("ReadLabel", "Reads and checks the model's description of one shot.",
             ["answer"], {"label": "dictionary", "kick_seen": "boolean"}, code, "run_label"),
        ours("WholeVideo", "One picture and one question about all shots together.",
             {"sheets": ONE_VALUE_A_PICTURE, "labels": {}, "shots": {}, "fps": {}},
             {"picture": "image", "prompt": "string"},
             code, "run_whole", output_dimensionality_offset=-1),
        ours("Picks", "The live picker's rule.",
             {"labels": ONE_VALUE_A_PICTURE, "kick_seen": {}, "answer": {}, "shots": {}},
             {"picks": WHOLE_LIST}, code, "run_picks", output_dimensionality_offset=-1),
    ]


def contact() -> Definition:
    """kick3d-contact: only the rough frame.

    Roboflow's decision block (GPT-6 Luna, one yes/no question a tile) was tried beside it and was
    much worse: README.md.
    """
    live_file = LIVE / "contact.py"
    prompt = value(live_file, "COARSE") % (ROUGH_TILES, ROUGH_TILES, ROUGH_TILES)
    prompt = prompt.replace(value(live_file, "SPLIT"), "")
    read_tile = ours("CoarseContact", "The named tile as a frame number.",
                     ["tile_answer", "frames"], {"frame": "integer", "confidence": "float"},
                     shots_code(), "run_coarse")
    steps = [gemini("name_tile", "$inputs.sheet", prompt, TOKENS_FOR_ONE_SHOT),
             step("CoarseContact", "coarse", tile_answer="$steps.name_tile.output",
                  frames="$inputs.frames")]
    return workflow([image_input("sheet"), input_per_picture("frames", WHOLE_LIST)], [read_tile],
                    steps, {"frame": "$steps.coarse.frame",
                            "confidence": "$steps.coarse.confidence"})


def contact_goal() -> Definition:
    """kick3d-contact-goal: the rough frame of the scoring contact, or none. The question is an
    input. Other values of it are in prompts/: with scoring_contact_candidates.txt it names up to
    three moments."""
    names = {"frame": "integer", "seen": "string", "ball_in_net": "integer",
             "candidates": "list_of_values"}
    read_tile = ours("ScoringContact", "The named tile as a frame number, or none and what is seen.",
                     ["tile_answer", "frames"], names, shots_code(), "run_scoring_contact")
    steps = [gemini("name_tile", "$inputs.sheet", "$inputs.prompt", TOKENS_FOR_ONE_SHOT),
             step("ScoringContact", "coarse", tile_answer="$steps.name_tile.output",
                  frames="$inputs.frames")]
    return workflow([image_input("sheet"), input_per_picture("frames", WHOLE_LIST),
                     prompt_input("scoring_contact.txt")], [read_tile], steps,
                    {name: "$steps.coarse." + name for name in names})


def contact_judge() -> Definition:
    """kick3d-contact-judge: one row of the sheet a shot. The instructions are an input."""
    names = {"rows": WHOLE_LIST, "same_contact_in_all_rows": "boolean"}
    read_rows = ours("ReadJudge", "The judge's rows.", ["answer"], names,
                     (HERE / "blocks/judge.py").read_text(), "run_read_judge")
    steps = [gemini("judge", "$inputs.sheet", "$inputs.prompt", TOKENS_FOR_ALL_SHOTS),
             step("ReadJudge", "read", answer="$steps.judge.output")]
    return workflow([image_input("sheet"), prompt_input("judge.txt")], [read_rows], steps,
                    {name: "$steps.read." + name for name in names})


# ---- kick3d-body and kick3d-views-to-body: one 3D body
BODY = {"body": "dictionary", "joints": WHOLE_LIST, "verdict": "string"}  # outputs and their kinds
BODY_OUTPUTS = {name: "$steps.body3d." + name for name in BODY}


def body_code() -> str:
    """pipeline/live/body3d.py itself from its imports on, with the two lists of names it imports."""
    text = (LIVE / "body3d.py").read_text()
    names_import = "from joints import NAMES, TOE_NAMES\n"
    assert text.count(names_import) == 1
    after_imports = text.split(names_import)[1]
    names = source(LIVE / "joints.py", "NAMES", "TOE_NAMES")
    blocks = (HERE / "blocks/body.py").read_text()
    return "import itertools\n\n" + names + "\n" + after_imports + "\n\n" + blocks


def body() -> Definition:
    """kick3d-body."""
    block = ours("Body3D", "One 3D body from the kicker's joints in several views with known "
                 "cameras (live/body3d.py).", ["views"], BODY, body_code(), "run_body")
    return workflow([request_input("views")], [block],
                    [step("Body3D", "body3d", views="$inputs.views")], BODY_OUTPUTS)


def views_to_body() -> Definition:
    """kick3d-views-to-body: kick3d-picture on every picture, then the body from all of them."""
    definition = picture()
    definition["inputs"].append(input_per_picture("camera", "dictionary"))
    definition["dynamic_blocks_definitions"].append(ours(
        "Body3DOfPictures", "One 3D body from all pictures of the kick (live/body3d.py).",
        {"people": ONE_VALUE_A_PICTURE, "cameras": {}}, BODY, body_code(), "run_views",
        output_dimensionality_offset=-1))
    definition["steps"].append(step("Body3DOfPictures", "body3d", people="$steps.pick.people",
                                    cameras="$inputs.camera"))
    definition["outputs"] += json_outputs(BODY_OUTPUTS)
    return definition


# ---- the copied numbers
def number_in(text: str, name: str) -> str:
    """The value of `NAME = value` in the text of a file, as it is written, without quotes."""
    return re.search(r"(?m)^%s = \"?([^\s\"#,]+)" % name, text).group(1)


def check_live() -> None:
    """Stops with an AssertionError if a number copied from the live chain has changed there."""
    blocks = (HERE / "blocks/picture.py").read_text()
    joints, ball = (LIVE / "joints.py").read_text(), (LIVE / "ball.py").read_text()
    names = ("MARGIN", "SCORE_OURS", "UPRIGHT_BONUS", "KEEP")
    numbers = tuple(number_in(joints, name) for name in names)
    assert "MARGIN, SCORE, UPRIGHT_BONUS, KEEP = %s, %s, %s, %s\n" % numbers in blocks
    assert "SIDE = %s " % number_in(joints, "SIDE") in blocks
    assert number_in(joints, "OURS") == POSE
    assert '"%s", 0.3 ' % DETECTOR in ball
    assert "SMALL, LARGE = 0.45, 1.8" in ball


ALL: dict[str, Callable[[], Definition]] = {
    "kick3d-picture": picture,
    "kick3d-pick": pick,
    "kick3d-contact": contact,
    "kick3d-contact-goal": contact_goal,
    "kick3d-contact-judge": contact_judge,
    "kick3d-body": body,
    "kick3d-views-to-body": views_to_body,
}


def main() -> None:
    """Writes every definition of this folder."""
    check_live()
    for name, make in ALL.items():
        (HERE / (name + ".json")).write_text(json.dumps(make(), indent=1) + "\n")
        print("wrote", name + ".json")


if __name__ == "__main__":
    main()
