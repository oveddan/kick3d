"""Write the Workflow definitions (*.json) from stock blocks and the code in blocks/.   python3 -B workflows_hosted/build.py"""
import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "live"
PICK = HERE.parent / "step1/pick"
POSE, DETECTOR = "3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1", "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1"
EDGES = [[a + 1, b + 1] for a, b in ((15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (0, 5), (0, 6))]
SELECT = ["input_parameter", "step_output"]


def only(code, run):
    """The part of the code that the function `run` uses, in its own order: every block carries its own copy."""
    tree = ast.parse(code).body
    names = lambda n: {n.name} if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else {t.id for x in getattr(n, "targets", []) for t in ast.walk(x) if isinstance(t, ast.Name)}      # noqa: E731
    wanted, grew = {run}, True
    while grew:
        keep = [n for n in tree if names(n) & wanted]
        more = {x.id for n in keep for x in ast.walk(n) if isinstance(x, ast.Name)} | wanted
        grew, wanted = more != wanted, more
    keep = [n for n in tree if names(n) & wanted or isinstance(n, (ast.Import, ast.ImportFrom))]
    return "\n\n\n".join(ast.get_source_segment(code, n) for n in keep) + "\n"


def ours(kind, about, inputs, outputs, code, run, **more):
    """A custom Python block. inputs: names, or {name: definition}."""
    given = inputs if isinstance(inputs, dict) else {n: {} for n in inputs}
    return {"type": "DynamicBlockDefinition",
            "manifest": {"type": "ManifestDescription", "block_type": kind, "description": about,
                         "inputs": {n: {"type": "DynamicInputDefinition", "selector_types": SELECT, **d} for n, d in given.items()},
                         "outputs": {n: {"type": "DynamicOutputDefinition", "kind": [k] if k else []} for n, k in outputs.items()}, **more},
            "code": {"type": "PythonCode", "run_function_code": only(code, run), "run_function_name": run, "imports": ["import cv2", "import numpy as np", "import supervision as sv"]}}


def step(kind, name, **fields):
    return {"type": kind if "/" not in kind else kind.replace("rf/", "roboflow_core/"), "name": name, **fields}


def workflow(inputs, blocks, steps, outputs):
    return {"version": "1.0", "inputs": inputs, "dynamic_blocks_definitions": blocks, "steps": steps,
            "outputs": [{"type": "JsonField", "name": n, "selector": s} for n, s in outputs.items()]}


def picture_steps(image="$inputs.image", box="$inputs.kicker_box"):
    turns = [step("rf/image_preprocessing@v1", "turn_%d" % d, image="$steps.enlarge.image", task_type="rotate", rotation_degrees=d) for d in (90, 180, 270)]
    poses = [step("rf/roboflow_keypoint_detection_model@v3", "pose_%d" % d, images="$steps.enlarge.image" if not d else "$steps.turn_%d.image" % d,
                  model_id=POSE, confidence_mode="custom", custom_confidence=0.05, keypoint_confidence=0.0) for d in (0, 90, 180, 270)]
    return [
        step("KickerWindow", "window", kicker_box=box),
        step("rf/dynamic_crop@v1", "kicker_crop", images=image, predictions="$steps.window.area"),
        step("rf/image_preprocessing@v1", "enlarge", image="$steps.kicker_crop.crops", task_type="resize", width=780, height=780),
        *turns, *poses,
        step("PickKicker", "pick", upright="$steps.pose_0.predictions", kicker_box=box, **{"turned_%d" % d: "$steps.pose_%d.predictions" % d for d in (90, 180, 270)}),
        step("rf/dynamic_crop@v1", "foot_crop", images=image, predictions="$steps.pick.foot_area"),
        step("rf/roboflow_object_detection_model@v3", "ball_detector", images="$steps.foot_crop.crops", model_id=DETECTOR, confidence_mode="custom", custom_confidence=0.3, iou_threshold=0.5),
        step("rf/continue_if@v1", "if_no_ball", next_steps=["$steps.sam3"], evaluation_parameters={"found": "$steps.ball_detector.predictions"},
             condition_statement={"type": "StatementGroup", "statements": [{"type": "BinaryStatement", "comparator": {"type": "(Number) =="},
                                  "left_operand": {"type": "DynamicOperand", "operand_name": "found", "operations": [{"type": "SequenceLength"}]}, "right_operand": {"type": "StaticOperand", "value": 0}}]}),
        step("rf/sam3@v3", "sam3", images="$steps.foot_crop.crops", class_names=["soccer ball"], confidence=0.1, output_format="polygons"),
        step("PickBall", "ball", kicker="$steps.pick.kicker", pixels_per_metre="$steps.pick.pixels_per_metre", detector="$steps.ball_detector.predictions", sam3="$steps.sam3.predictions")]


def picture_blocks():
    code = (HERE / "blocks/picture.py").read_text()
    deeper, params = {"dimensionality_offset": 1}, {"kicker_box": {"value_types": ["list"], "is_dimensionality_reference": True}}
    return [
        ours("KickerWindow", "The square round the kicker's box; the whole picture if there is no box.", {"kicker_box": {"value_types": ["list"]}}, {"area": "object_detection_prediction"}, code, "run_window"),
        ours("PickKicker", "Puts the four answers of the pose model back in the full picture and picks the kicker by the live chain's rule.", {**{n: deeper for n in ("upright", "turned_90", "turned_180", "turned_270")}, **params},
             {"people": "list_of_values", "kicker": "dictionary", "skeleton": "keypoint_detection_prediction", "pixels_per_metre": "float", "foot_area": "object_detection_prediction"}, code, "run_pick"),
        ours("PickBall", "The ball: of the finds of a ball's size, the surest one near an ankle.", {"kicker": {"is_dimensionality_reference": True}, "pixels_per_metre": {}, "detector": deeper, "sam3": deeper},
             {"ball": "dictionary", "candidates": "list_of_values", "shown": "object_detection_prediction", "asked_sam3": "boolean"}, code, "run_ball", accepts_empty_values=True)]


def picture():
    draw = [step("rf/keypoint_visualization@v1", "draw_bones", image="$inputs.image", predictions="$steps.pick.skeleton", annotator_type="edge", edges=EDGES, color="#FF00AA", thickness=3),
            step("rf/keypoint_visualization@v1", "draw_joints", image="$steps.draw_bones.image", predictions="$steps.pick.skeleton", annotator_type="vertex", color="#FFFFFF", radius=3),
            step("rf/circle_visualization@v1", "draw_ball", image="$steps.draw_joints.image", predictions="$steps.ball.shown", thickness=2)]
    return workflow([{"type": "WorkflowImage", "name": "image"}, {"type": "WorkflowBatchInput", "name": "kicker_box", "kind": ["list_of_values"], "dimensionality": 1}], picture_blocks(), picture_steps() + draw,
                    {"kicker": "$steps.pick.kicker", "people": "$steps.pick.people", "pixels_per_metre": "$steps.pick.pixels_per_metre", "ball": "$steps.ball.ball", "ball_candidates": "$steps.ball.candidates",
                     "asked_sam3": "$steps.ball.asked_sam3", "picture": "$steps.draw_ball.image"})


def source(path, *names):
    """The named functions and constants of a file of the live chain, as they are written there."""
    text = path.read_text()
    found = {(n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None): ast.get_source_segment(text, n) for n in ast.parse(text).body}
    return "\n\n\n".join(found[n] for n in names)


def value(path, name):
    given = {}
    exec("\n".join(source(path, n) for n in (["SPLIT"] if name == "COARSE" else []) + [name]), given)      # noqa: S102  (our own file)
    return given[name]


def shots_code():
    return "\n\n\n".join([source(PICK / "label_shots.py", "SHOT_KINDS", "KINDS", "ENUMS", "CONSOLIDATE_PROMPT", "span", "shot_lines"), source(PICK / "common.py", "MAIN_KINDS"), (HERE / "blocks/shots.py").read_text()])


def gemini(name, images, prompt, tokens):
    """Roboflow's Gemini block with the live chain's chat model. "rf_key:account" is not a key: it says that Roboflow's own is to be used, paid in the workspace's credits."""
    return step("rf/google_gemini@v8", name, images=images, task_type="unconstrained", prompt=prompt, model_version="gemini-4-argon", thinking_level="low", max_tokens=tokens, api_key="rf_key:account")


def pick():
    one = {"is_dimensionality_reference": True}
    code = shots_code()
    blocks = [ours("ReadLabel", "Reads and checks the model's description of one shot.", ["answer"], {"label": "dictionary", "kick_seen": "boolean"}, code, "run_label"),
              ours("WholeVideo", "One picture and one question about all shots together.", {"sheets": one, "labels": {}, "shots": {}, "fps": {}}, {"picture": "image", "prompt": "string"}, code, "run_whole", output_dimensionality_offset=-1),
              ours("Picks", "The live picker's rule.", {"labels": one, "kick_seen": {}, "answer": {}, "shots": {}}, {"picks": "list_of_values"}, code, "run_picks", output_dimensionality_offset=-1)]
    return workflow([{"type": "WorkflowImage", "name": "sheets"}, {"type": "WorkflowParameter", "name": "shots"}, {"type": "WorkflowParameter", "name": "fps"}], blocks,
                    [gemini("describe", "$inputs.sheets", value(PICK / "label_shots.py", "SHOT_PROMPT"), 6000),
                     step("ReadLabel", "label", answer="$steps.describe.output"),
                     step("WholeVideo", "whole", sheets="$inputs.sheets", labels="$steps.label.label", shots="$inputs.shots", fps="$inputs.fps"),
                     gemini("judge", "$steps.whole.picture", "$steps.whole.prompt", 16000),
                     step("Picks", "picks", labels="$steps.label.label", kick_seen="$steps.label.kick_seen", answer="$steps.judge.output", shots="$inputs.shots")],
                    {"labels": "$steps.label.label", "picks": "$steps.picks.picks"})


def contact():
    """Only the coarse frame. Roboflow's decision block (GPT-6 Luna, one yes/no question a tile) was tried beside it and was much worse: README.md."""
    n, live = 36, LIVE / "contact.py"
    prompt = (value(live, "COARSE") % (n, n, n)).replace(value(live, "SPLIT"), "")
    return workflow([{"type": "WorkflowImage", "name": "sheet"}, {"type": "WorkflowBatchInput", "name": "frames", "kind": ["list_of_values"], "dimensionality": 1}],
                    [ours("CoarseContact", "The named tile as a frame number.", ["tile_answer", "frames"], {"frame": "integer", "confidence": "float"}, shots_code(), "run_coarse")],
                    [gemini("name_tile", "$inputs.sheet", prompt, 6000), step("CoarseContact", "coarse", tile_answer="$steps.name_tile.output", frames="$inputs.frames")],
                    {"frame": "$steps.coarse.frame", "confidence": "$steps.coarse.confidence"})


def body_code():
    """live/body3d.py itself, with the two lists of names it imports; only its module text and imports are cut."""
    text = (LIVE / "body3d.py").read_text()
    cut = "from joints import NAMES, TOE_NAMES\n"
    assert text.count(cut) == 1
    return "import itertools\n\n" + source(LIVE / "joints.py", "NAMES", "TOE_NAMES") + "\n" + text.split(cut)[1] + "\n\n" + (HERE / "blocks/body.py").read_text()


BODY = {"body": "dictionary", "joints": "list_of_values", "verdict": "string"}


def body():
    return workflow([{"type": "WorkflowParameter", "name": "views"}], [ours("Body3D", "One 3D body from the kicker's joints in several views with known cameras (live/body3d.py).", ["views"], BODY, body_code(), "run_body")],
                    [step("Body3D", "body3d", views="$inputs.views")], {n: "$steps.body3d." + n for n in BODY})


def views_to_body():
    w = picture()
    w["inputs"].append({"type": "WorkflowBatchInput", "name": "camera", "kind": ["dictionary"], "dimensionality": 1})
    w["dynamic_blocks_definitions"].append(ours("Body3DOfPictures", "One 3D body from all pictures of the kick (live/body3d.py).", {"people": {"is_dimensionality_reference": True}, "cameras": {}}, BODY, body_code(), "run_views", output_dimensionality_offset=-1))
    w["steps"].append(step("Body3DOfPictures", "body3d", people="$steps.pick.people", cameras="$inputs.camera"))
    w["outputs"] += [{"type": "JsonField", "name": n, "selector": "$steps.body3d." + n} for n in BODY]
    return w


def check_live():
    """The numbers copied from the live chain are still its numbers."""
    code, joints, ball = ((p.read_text()) for p in (HERE / "blocks/picture.py", LIVE / "joints.py", LIVE / "ball.py"))
    def number(text, name):
        return re.search(r"(?m)^%s = \"?([^\s\"#,]+)" % name, text).group(1)
    assert "MARGIN, SCORE, UPRIGHT_BONUS, KEEP = %s, %s, %s, %s\n" % tuple(number(joints, n) for n in ("MARGIN", "SCORE_OURS", "UPRIGHT_BONUS", "KEEP")) in code
    assert "SIDE = %s " % number(joints, "SIDE") in code
    assert number(joints, "OURS") == POSE and '"%s", 0.3 ' % DETECTOR in ball and "SMALL, LARGE = 0.45, 1.8" in ball


ALL = {"kick3d-picture": picture, "kick3d-pick": pick, "kick3d-contact": contact, "kick3d-body": body, "kick3d-views-to-body": views_to_body}

if __name__ == "__main__":
    check_live()
    for name, make in ALL.items():
        (HERE / (name + ".json")).write_text(json.dumps(make(), indent=1) + "\n")
        print("wrote", name + ".json")
