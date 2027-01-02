"""Write the new Workflow definitions.   python3 -B pipeline/workflows_run/build.py

local/*.json    run by the engine on this laptop, from the code in blocks_local.py
hosted/*.json   run by Roboflow, from the code in blocks_hosted.py
Both folders have the body solver, the same definition twice, from the files of body_solver/ and
the code in blocks_body_solver.py.

The other definitions of the chain are used as they are, from pipeline/workflows_hosted/ and
pipeline/workflows_local/. Run pipeline/workflows_hosted/motion/build.py first: two definitions here are one of its
own and a block more.
"""
import ast
import importlib.util
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True

# pipeline/workflows_hosted/build.py has the parts every definition is made of
sys.path.insert(0, str(ROOT / "workflows_hosted"))
import build as base  # noqa: E402

# Parts of a definition, as the JSON the Workflow engine reads: nested, of mixed values.
Definition = dict[str, Any]
Block = dict[str, Any]
Field = dict[str, Any]

# Kinds of values, by the engine's names for them.
IMAGE, NUMBERS, TEXT, WHOLE = "image", "dictionary", "string", "list_of_values"
YES_NO, FLOAT, INTEGER = "boolean", "float", "integer"

IMPORTS = [
    "import cv2",
    "import numpy as np",
    "from roboflow_workflows.execution_engine.entities.base import "
    "WorkflowImageData, ImageParentMetadata",
]
PICTURE_FROM_STEP = {"selector_types": ["step_output_image", "input_image"]}
BLANK_LINES_BETWEEN_FILES = "\n\n\n"


# The body solver's files, and the names of each that only a program of its own needs.
SOLVER_FILES = {"body": set(), "evidence": set(), "ball_touch": set(), "solver": set(),
                "own_checks": set(), "fit": {"file_of", "main"}}
# The live files whose checks it uses, and what each needs: their own imports are left out, since
# some lead to files that read pictures or ask models.
IMPORTS_OF_LIVE_FILES = {
    "joints": [],
    "body3d": ["import itertools", "import numpy as np", "from joints import NAMES, TOE_NAMES"],
    "sides": ["import itertools", "import numpy as np", "import body3d"],
    "sequence": ["import itertools", "import cv2", "import numpy as np", "import body3d",
                 "import joints as pose", "import sides as window", "from joints import NAMES"],
}


# ---- parts of a definition
def block(kind: str, about: str, inputs: list[str] | dict[str, Field | str],
          outputs: dict[str, str], code: str, run: str) -> Block:
    """A Python block that starts at the function `run` of `code`.

    inputs: names, or {name: more about it}; a picture made by an earlier step is {name: IMAGE}.
    outputs: {name: kind}.
    """
    fields = inputs if isinstance(inputs, dict) else {name: {} for name in inputs}
    fields = {name: PICTURE_FROM_STEP if field == IMAGE else field
              for name, field in fields.items()}
    python_block = base.ours(kind, about, fields, outputs, code, run, accepts_empty_values=True)
    python_block["code"]["imports"] = IMPORTS
    return python_block


def from_inputs(*names: str) -> dict[str, str]:
    """A step's fields that take the Workflow inputs of the same names."""
    return {name: "$inputs." + name for name in names}


def json_output(name: str, selector: str) -> Field:
    """One output of a Workflow. selector: the step's output it is."""
    return {"type": "JsonField", "name": name, "selector": selector}


def numbers_workflow(inputs: list[str], blocks: list[Block], steps: list[Field],
                     outputs: dict[str, str]) -> Definition:
    """A Workflow with numbers in. outputs: {name: the step's output it is}."""
    parameters = [{"type": "WorkflowParameter", "name": name} for name in inputs]
    return base.workflow(parameters, blocks, steps, outputs)


def single_block_workflow(kind: str, about: str, inputs: list[str], outputs: dict[str, str],
                          code: str, run: str) -> Definition:
    """A Workflow of a single block with numbers in; its outputs are the block's."""
    step = base.step(kind, "step", **from_inputs(*inputs))
    selectors = {name: "$steps.step." + name for name in outputs}
    return numbers_workflow(inputs, [block(kind, about, inputs, outputs, code, run)], [step],
                            selectors)


# ---- the definitions run on this laptop
def local() -> Iterable[tuple[str, Definition]]:
    """The name and the definition of everything in local/."""
    code = (HERE / "blocks_local.py").read_text()
    definitions = {
        "sheet-frames": single_block_workflow(
            "SheetFrames", "Of one shot: the pictures its two sheets are made of, from the video "
            "file.", ["path", "n", "shot"], {"pictures": WHOLE, "row": NUMBERS}, code,
            "run_sheet_frames"),
        "contact-frames": single_block_workflow(
            "ContactFrames", "Every picture round the rough contact frame, from the video file.",
            ["path", "shot", "coarse"], {"pictures": WHOLE, "numbers": WHOLE}, code,
            "run_contact_frames"),
        "judge-sheet": single_block_workflow(
            "JudgeSheet", "One row a shot: its contact frame and a few either side, cropped on the "
            "kicker.", ["path", "rows"], {"sheet": WHOLE}, code, "run_judge_sheet"),
        "contact-to-camera": contact_to_camera_definition(code),
        "follow-camera": single_block_workflow(
            "FollowCamera", "The camera of every picture round contact, and which pictures to ask "
            "the pose model about.", ["path", "view", "reach", "asked"],
            {"rings": WHOLE, "failed": TEXT}, code, "run_follow"),
        "kicker-crops": single_block_workflow(
            "KickerCrops", "Pictures cut round where the kicker should be.",
            ["path", "view", "ring", "seen"], {"rows": WHOLE}, code, "run_kicker_crops"),
        "view-to-numbers": view_to_numbers_definition(code),
        "contact-toes": single_block_workflow(
            "ContactToes", "Toes in the contact picture, from ViTPose on this machine.",
            ["path", "view", "people"], {"people": WHOLE, "note": TEXT}, code, "run_contact_toes"),
        "contact-joints": single_block_workflow(
            "ContactJoints", "The kicker's joints and toes in the contact picture, in one look by "
            "ViTPose on this machine.", ["path", "view"], {"people": WHOLE}, code,
            "run_contact_joints"),
        "kicker-joints": single_block_workflow(
            "KickerJoints", "The kicker followed from picture to picture, joints and toes in one "
            "look each, by ViTPose on this machine.", ["path", "view", "offsets", "seen"],
            {"looks": WHOLE}, code, "run_kicker_joints"),
        "ball-crops": single_block_workflow(
            "BallCrops", "Pictures cut where the ball is looked for.", ["path", "looks"],
            {"rows": WHOLE}, code, "run_ball_crops"),
        "video-to-pieces": single_block_workflow(
            "VideoPieces", "A video file cut at key frames into pieces a hosted request can take. "
            "Nothing is decoded.", ["path", "most"],
            {"pieces": WHOLE, "fps": FLOAT, "frames": INTEGER}, code, "run_pieces"),
        "body-solver": body_solver_definition(),
    }
    return definitions.items()


def contact_to_camera_definition(code: str) -> Definition:
    """contact-to-camera: one picture, its pitch markings, the solver, two ways out, the view."""
    blocks = [
        block("OneFrame", "One picture of a video file, by number.",
              ["path", "frame"], {"picture": IMAGE, "jpeg": NUMBERS}, code, "run_one_frame"),
        block("PitchMarkings", "PnLCalib's two networks, on this machine.",
              {"picture": IMAGE}, {"markings": NUMBERS}, code, "run_markings"),
        block("SolveCamera", "Our camera solver, its tries on many cores.",
              {"picture": IMAGE, "markings": {}, "drawing": {}}, {"answer": NUMBERS},
              code, "run_solve"),
        block("CameraFallbacks", "If refused: the classical search, and the search in other "
              "pictures of the shot.",
              {"path": {}, "shot": {}, "frame": {}, "picture": IMAGE, "first": {}, "drawing": {},
               "markings": {}},
              {"found": NUMBERS}, code, "run_fallbacks"),
        block("View", "The view for the later steps.",
              ["n", "shot", "found", "kicker_box"], {"view": NUMBERS}, code, "run_view"),
    ]
    picture, found = "$steps.grab.picture", "$steps.fallbacks.found"
    steps = [
        base.step("OneFrame", "grab", **from_inputs("path", "frame")),
        base.step("PitchMarkings", "networks", picture=picture),
        base.step("SolveCamera", "solver", picture=picture, markings="$steps.networks.markings",
                  **from_inputs("drawing")),
        base.step("CameraFallbacks", "fallbacks", **from_inputs("path", "shot", "frame"),
                  picture=picture, first="$steps.solver.answer", **from_inputs("drawing"),
                  markings="$steps.networks.markings"),
        base.step("View", "view", **from_inputs("n", "shot"), found=found,
                  **from_inputs("kicker_box")),
    ]
    return numbers_workflow(
        ["path", "n", "shot", "frame", "kicker_box", "drawing"], blocks, steps,
        {"found": found, "view": "$steps.view.view", "jpeg": "$steps.grab.jpeg"})


def view_to_numbers_definition(code: str) -> Definition:
    """view-to-numbers: a view without its pictures, then his toes."""
    inputs = ["path", "view", "seen", "failed"]
    blocks = [
        block("ViewNumbers", "One view in numbers: cameras, clock, people.",
              inputs, {"numbers": NUMBERS, "him": NUMBERS}, code, "run_view_numbers"),
        block("ViewToes", "The tips of his boots, from ViTPose on this machine.",
              ["path", "view", "numbers", "him"], {"numbers": NUMBERS, "note": TEXT},
              code, "run_view_toes"),
    ]
    steps = [
        base.step("ViewNumbers", "numbers", **from_inputs(*inputs)),
        base.step("ViewToes", "toes", **from_inputs("path", "view"),
                  numbers="$steps.numbers.numbers", him="$steps.numbers.him"),
    ]
    return numbers_workflow(inputs, blocks, steps,
                            {"numbers": "$steps.toes.numbers", "toe_note": "$steps.toes.note"})


# ---- the definitions run by Roboflow
def hosted() -> Iterable[tuple[str, Definition]]:
    """The name and the definition of everything in hosted/."""
    code = (HERE / "blocks_hosted.py").read_text()
    definitions = {
        "kick3d-sheets": sheets_definition(code),
        "kick3d-ball-looks": ball_looks_definition(code),
        "kick3d-motion-further": motion_further_definition(code),
        "kick3d-combine": single_block_workflow(
            "CombineKick", "One kick, the ball and the cameras on one clock: the scene for the "
            "page.", ["motion", "body", "ball", "views", "fps"], {"scene": NUMBERS}, code,
            "run_combine"),
        "kick3d-piece-cuts": piece_cuts_definition(code),
        "kick3d-join-cuts": single_block_workflow(
            "JoinCuts", "The cuts of all pieces put together into shots.",
            ["candidates", "fps", "frames"], {"shots": WHOLE}, code, "run_join_cuts"),
        "kick3d-body-solver": body_solver_definition(),
    }
    return definitions.items()


def sheets_definition(code: str) -> Definition:
    """kick3d-sheets, drawn by the functions of the laptop's picker."""
    drawing = base.source(ROOT / "step1/pick/contact_sheets.py",
                          "green_mask", "pitch_lines", "tile", "grid")
    return single_block_workflow(
        "Sheets", "The two sheets of a shot, and how much grass and paint is in it.",
        ["pictures", "row"], {"sheet": TEXT, "coarse": TEXT, "shot": NUMBERS},
        drawing + BLANK_LINES_BETWEEN_FILES + code, "run_sheets")


def read_motion_definition(name: str) -> Definition:
    """A definition that pipeline/workflows_hosted/motion/build.py has written."""
    return json.loads((ROOT / "workflows_hosted/motion" / (name + ".json")).read_text())


def ball_looks_definition(code: str) -> Definition:
    """kick3d-ball-pictures with one block more: the finds moved to pixels of the whole picture.

    So nothing has to be added up between two requests.
    """
    definition = read_motion_definition("kick3d-ball-pictures")
    definition["inputs"] += [
        {"type": "WorkflowBatchInput", "name": name, "kind": [kind], "dimensionality": 1}
        for name, kind in (("corner", WHOLE), ("place", NUMBERS))]
    definition["dynamic_blocks_definitions"].append(block(
        "Find", "What both models saw, in pixels of the whole picture.",
        {"by_detector": {}, "by_sam3": {}, "corner": {"value_types": ["list"]},
         "place": {"is_dimensionality_reference": True}},
        {"found": NUMBERS, "asked_sam3": YES_NO}, code, "run_find"))
    definition["steps"].append(base.step(
        "Find", "find", by_detector="$steps.by_detector.outlines",
        by_sam3="$steps.by_sam3.outlines", **from_inputs("corner", "place")))
    definition["outputs"] = [json_output(name, "$steps.find." + name)
                             for name in ("found", "asked_sam3")]
    return definition


def motion_further_definition(code: str) -> Definition:
    """kick3d-motion with one block more: which views play slower and want pictures further out."""
    definition = read_motion_definition("kick3d-motion")
    definition["dynamic_blocks_definitions"].append(block(
        "Further", "Views that play slower are to be looked at further out.",
        ["motion", "fps"], {"further": NUMBERS}, code, "run_further"))
    definition["steps"].append(base.step(
        "Further", "further", motion="$steps.motion3d.motion", **from_inputs("fps")))
    definition["outputs"].append(json_output("further", "$steps.further.further"))
    return definition


def piece_cuts_definition(code: str) -> Definition:
    """kick3d-piece-cuts, with the cut finder's two files in it whole.

    Their text goes in as it is, not cut down to what the block uses.
    """
    files = (ROOT / "workflow/cuts/cut_common.py", ROOT / "cuts_cloud/cut_chunk.py")
    cut_finder_code = "".join(file.read_text() + BLANK_LINES_BETWEEN_FILES for file in files)
    definition = single_block_workflow(
        "PieceCuts", "Decodes a piece of a video and finds the cuts in its core.", ["piece"],
        {"candidates": WHOLE, "decoded": INTEGER, "seconds": FLOAT}, cut_finder_code + code,
        "run_piece_cuts")
    run_function = base.source(HERE / "blocks_hosted.py", "READING_WIDTH", "CUT_FINDER_SIZE",
                               "_read_pictures", "_shrink_for_cut_finder", "run_piece_cuts") + "\n"
    block_code = definition["dynamic_blocks_definitions"][0]["code"]
    block_code["run_function_code"] = cut_finder_code + run_function
    return definition


# ---- the body solver, the same on this laptop and at Roboflow
def body_solver_definition() -> Definition:
    """body-solver and kick3d-body-solver: numbers in, the motion with the fitted body out."""
    motion_build = load_motion_build()
    texts = {name: "\n".join([*imports, "\n", motion_build.text_from_live(name)])
             for name, imports in IMPORTS_OF_LIVE_FILES.items()}
    texts.update({name: text_of_solver_file(ROOT / "body_solver" / (name + ".py"), left_out)
                  for name, left_out in SOLVER_FILES.items()})
    assert not any("'''" in text for text in texts.values()), "a file would end its own quotes"
    entries = ["FILES[%r] = r'''%s'''" % (name, text) for name, text in texts.items()]
    block_code = (HERE / "blocks_body_solver.py").read_text()
    code = BLANK_LINES_BETWEEN_FILES.join(["FILES = {}", *entries, block_code])
    return single_block_workflow(
        "BodySolver", "One body with limbs of fixed length, fitted to the joints seen in all views "
        "over the whole clip (body_solver/).", ["motion", "views", "at_contact"],
        {"event": NUMBERS}, code, "run_body_solver")


def load_motion_build() -> ModuleType:
    """pipeline/workflows_hosted/motion/build.py, which is called `build` as well."""
    found = importlib.util.spec_from_file_location("build_motion",
                                                   ROOT / "workflows_hosted/motion/build.py")
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def text_of_solver_file(path: Path, left_out: set[str]) -> str:
    """The imports of a file and all it defines, but for the names to leave out."""
    text = path.read_text()
    lines, kept = text.splitlines(), []
    for statement in ast.parse(text).body:
        names = base.names_defined_by(statement)
        is_import = isinstance(statement, (ast.Import, ast.ImportFrom))
        if is_import or names and not names & left_out:
            decorators = getattr(statement, "decorator_list", [])
            first = min(part.lineno for part in [statement, *decorators])
            kept.append("\n".join(lines[first - 1:statement.end_lineno]))
    return BLANK_LINES_BETWEEN_FILES.join(kept) + "\n"


FOLDERS: dict[str, Callable[[], Iterable[tuple[str, Definition]]]] = {
    "local": local,
    "hosted": hosted,
}


def main() -> None:
    """Writes every definition of both folders."""
    for folder, make_all in FOLDERS.items():
        for name, definition in make_all():
            text = json.dumps(definition, indent=1) + "\n"
            (HERE / folder / (name + ".json")).write_text(text)
            print("wrote", folder + "/" + name + ".json", len(text), "characters")


if __name__ == "__main__":
    main()
