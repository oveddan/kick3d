"""Write the Workflow definitions of this folder.   python3 -B workflows_hosted/motion/build.py
kick3d-motion-joints   pictures -> everybody our RF-DETR Pose sees in each. Any number of pictures a request.
kick3d-motion          numbers only -> the 3D motion of the whole window, and where to look for the ball. One request.
kick3d-ball-pictures   pictures -> what the ball detector (and SAM 3) sees in each.
kick3d-ball-streaks    pictures and a rough flight -> blurred balls along it (live/ball.py `streaks`, no model).
kick3d-ball            numbers only -> the ball at contact, its flight and launch speed. One request.
The maths is the live chain's own text: only what reads pictures, asks models or imports is left out."""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "live"
sys.path.insert(0, str(HERE.parent))
import build as base  # noqa: E402

POSE = "3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1"        # training c, as the reference runs of the laptop
OUT_OF = {"sequence": {"Hosted", "Shot", "ask_toes", "build", "make", "timed", "HOSTED_MODELS", "HOSTED_WAIT", "HOSTED_AT_ONCE", "clock", "offsets"},
          "ball": {"HERE", "sys", "Sam", "Detector", "FINDERS", "find", "back_up", "feet_at", "recentre", "place", "work", "video_of", "stored", "main"}, "body3d": set(), "sides": set()}
FROM_JOINTS = ["NAMES", "SCORE_OURS", "UPRIGHT_BONUS", "KEEP", "TOE_NAMES"]


def names(n):
    return {n.name} if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else {t.id for x in getattr(n, "targets", []) for t in ast.walk(x) if isinstance(t, ast.Name)}


def maths(file):
    """The live file without imports and without what is named in OUT_OF."""
    text = (LIVE / (file + ".py")).read_text()
    keep = [n for n in ast.parse(text).body if names(n) and not names(n) & OUT_OF[file]]
    assert OUT_OF[file] <= {x for n in ast.parse(text).body for x in names(n)}, file
    out = "\n\n\n".join(ast.get_source_segment(text, n) for n in keep)
    return out.replace("asker=pose.look_vitpose", "asker=None") + "\n"


def files():
    f = {"joints": base.source(LIVE / "joints.py", *FROM_JOINTS) + "\n", **{n: maths(n) for n in ("body3d", "sides", "sequence", "ball")}, "finish": base.source(LIVE / "finish.py", "beside_foot") + "\n"}
    assert not any("'''" in x for x in f.values())
    return "import itertools\nimport time\n\nFILES = {}\n\n\n" + "\n\n\n".join("FILES[%r] = r'''\n%s'''" % x for x in f.items()) + "\n\n\n" + (HERE / "blocks/motion.py").read_text()


def ours(kind, about, inputs, outputs, code, run, whole=False, **more):
    b = base.ours(kind, about, inputs, outputs, code, run, **more)
    if whole:
        b["code"]["run_function_code"] = code
    return b


def number_inputs(*n):
    return [{"type": "WorkflowParameter", "name": x} for x in n]


def batch(*n):
    return [{"type": "WorkflowImage", "name": "image"}] + [{"type": "WorkflowBatchInput", "name": x, "kind": [k], "dimensionality": 1} for x, k in n]


def picture_code():
    return (HERE.parent / "blocks/picture.py").read_text() + "\n\n" + (HERE / "blocks/pictures.py").read_text()


def motion_joints():
    steps = [s for s in base.picture_steps() if s["name"] in ("window", "kicker_crop", "enlarge") or s["name"].startswith(("turn_", "pose_"))]
    for s in steps:
        if s["name"].startswith("pose_"):
            s["model_id"] = POSE
    deeper = {"dimensionality_offset": 1}
    blocks = [base.picture_blocks()[0], ours("EverybodySeen", "The pose model's four answers put back in the full picture.", {**{n: deeper for n in ("upright", "turned_90", "turned_180", "turned_270")},
              "kicker_box": {"value_types": ["list"], "is_dimensionality_reference": True}}, {"people": "list_of_values"}, picture_code(), "run_people")]
    steps.append(base.step("EverybodySeen", "people", upright="$steps.pose_0.predictions", kicker_box="$inputs.kicker_box", **{"turned_%d" % d: "$steps.pose_%d.predictions" % d for d in (90, 180, 270)}))
    return base.workflow(batch(("kicker_box", "list_of_values")), blocks, steps, {"people": "$steps.people.people"})


def motion():
    out = {"motion": "dictionary", "body": "dictionary", "ball_looks": "list_of_values", "verdict": "string"}
    return base.workflow(number_inputs("views", "fps", "sides", "body"), [ours("Motion3D", "The kicker's 3D motion through the kick, from his joints in all views over the whole window (live/sequence.py, sides.py, body3d.py).",
                         ["views", "fps", "sides", "body"], out, files(), "run_motion", True, accepts_empty_values=True)],
                         [base.step("Motion3D", "motion3d", **{n: "$inputs." + n for n in ("views", "fps", "sides", "body")})], {n: "$steps.motion3d." + n for n in out})


def ball_pictures():
    code, deeper = picture_code(), {"dimensionality_offset": 1}
    one = {"is_dimensionality_reference": True}
    blocks = [ours("GivenArea", "The place to look at, for the stock crop.", {"crop": {"value_types": ["list"]}}, {"area": "object_detection_prediction"}, code, "run_area"),
              ours("AskSam3", "Is SAM 3 to look too?", {"detector": deeper, "sam3_rule": {"value_types": ["string"], **one}, "crop": {"value_types": ["list"]}}, {"area": "object_detection_prediction"}, code, "run_ask", accepts_empty_values=True),
              ours("Outlines", "What a model saw, as outlines in pixels of the whole picture.", {"found": deeper, "crop": one}, {"outlines": "list_of_values"}, code, "run_outlines", accepts_empty_values=True)]
    steps = [base.step("GivenArea", "area", crop="$inputs.crop"),
             base.step("rf/dynamic_crop@v1", "ball_crop", images="$inputs.image", predictions="$steps.area.area"),
             base.step("rf/roboflow_object_detection_model@v3", "ball_detector", images="$steps.ball_crop.crops", model_id=base.DETECTOR, confidence_mode="custom", custom_confidence=0.3, iou_threshold=0.5),
             base.step("AskSam3", "ask", detector="$steps.ball_detector.predictions", sam3_rule="$inputs.sam3_rule", crop="$inputs.crop"),
             # a crop only where SAM 3 is wanted. The stock condition (continue_if), true for a picture, did not start SAM 3 on that picture's crop, one level deeper
             base.step("rf/dynamic_crop@v1", "sam3_crop", images="$inputs.image", predictions="$steps.ask.area"),
             base.step("rf/sam3@v3", "sam3", images="$steps.sam3_crop.crops", class_names=["soccer ball"], confidence=0.1, output_format="polygons"),
             # two steps: finds from two different crops cannot go into one block (StepInputLineageError)
             base.step("Outlines", "by_detector", found="$steps.ball_detector.predictions", crop="$inputs.crop"),
             base.step("Outlines", "by_sam3", found="$steps.sam3.predictions", crop="$inputs.crop")]
    return base.workflow(batch(("crop", "list_of_values"), ("sam3_rule", "string")), blocks, steps, {"detector": "$steps.by_detector.outlines", "sam3": "$steps.by_sam3.outlines"})


def ball():
    given = ("views", "motion", "body", "finds", "fps", "streaks")
    return base.workflow(number_inputs(*given), [ours("Ball3D", "The ball at contact, its flight and launch speed, from what was seen in all views (live/ball.py).", list(given), {"ball": "dictionary", "flight": "dictionary", "streak_looks": "list_of_values"}, files(), "run_ball3d", True, accepts_empty_values=True)],
                         [base.step("Ball3D", "ball3d", **{n: "$inputs." + n for n in given})], {"ball": "$steps.ball3d.ball", "flight": "$steps.ball3d.flight", "streak_looks": "$steps.ball3d.streak_looks"})


def ball_streaks():
    one = {"is_dimensionality_reference": True}
    return base.workflow(batch(("look", "dictionary")) + number_inputs("flight"), [ours("BallStreaks", "Blurred balls along a rough flight: what moved between a picture and those three before and after (live/ball.py `streaks`, no model).",
                         {"image": one, "look": {}, "flight": {}}, {"streaks": "list_of_values"}, files(), "run_streaks", True, output_dimensionality_offset=-1)],
                         [base.step("BallStreaks", "streaks", image="$inputs.image", look="$inputs.look", flight="$inputs.flight")], {"streaks": "$steps.streaks.streaks"})


ALL = {"kick3d-ball-streaks": ball_streaks, "kick3d-motion-joints": motion_joints, "kick3d-motion": motion, "kick3d-ball-pictures": ball_pictures, "kick3d-ball": ball}

if __name__ == "__main__":
    base.check_live()
    for name, make in ALL.items():
        text = json.dumps(make(), indent=1) + "\n"
        (HERE / (name + ".json")).write_text(text)
        print("wrote", name + ".json", len(text), "characters")
