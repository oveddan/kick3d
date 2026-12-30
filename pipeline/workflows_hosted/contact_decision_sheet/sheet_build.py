"""What the decision models are asked, and the Workflow definitions that ask it."""
import json
from pathlib import Path
from types import ModuleType

from definition_builder import JsonObject, load_hosted_build
from sheet_layout import TILES_PER_SHEET

HERE = Path(__file__).resolve().parent
EXACT_DEFINITION = HERE.parent / "contact_exact/kick3d-contact-exact.json"

MODELS = ("gemini-decision-2", "gpt-6-luna")
# {way of asking: its definition file, for a model}
DEFINITION_FILES = {
    "whole": "kick3d-contact-sheet-%s.json",       # the full chain
    "same": "same-pictures-%s.json",               # only reads the two stored sheets
}
NO_TILE = "none of these"
OPTIONS = [str(tile_number) for tile_number in range(1, TILES_PER_SHEET + 1)] + [NO_TILE]
# The last line of the Gemini block's question, and the line that takes its place for a choice.
JSON_LINE = (
    'Reply with strict JSON only: {"contact_tile": 1..%(k)d, or null if the boot never meets the '
    'ball in these tiles, "confidence": number 0..1}'
)
CHOICE_LINE = (
    'Answer with the number of that tile, or "none of these" if the boot never meets the ball in '
    'these tiles.'
)
# Code of a small block that runs inside the hosted Workflow. It is copied into the definition as
# it stands, so any change here changes the definition.
AS_TEXT = '''
import json


def run_text(self, choice, probability):
    """The chosen option in the form the sheet blocks read from the Gemini block."""
    tile = int(choice) if str(choice).isdigit() else None
    return {"answer": json.dumps({"contact_tile": tile, "confidence": probability or 0})}
'''
# The two steps of the chain that look at a sheet: the first sheet, then the last one.
SHEET_STEPS = ("search", "last_look")
SHEET_PICTURES = ("search_sheet", "last_sheet")          # outputs that hold a picture
# Where later steps read the Gemini block's text, they must now read the text block's answer.
NEW_SELECTORS = {
    "$steps.search.output": "$steps.search_text.answer",
    "$steps.last_look.output": "$steps.last_look_text.answer",
}


def decision_step(
        hosted_build: ModuleType, name: str, picture: str, question: str, model: str) -> JsonObject:
    """A step that asks the decision model which tile shows the contact.

    picture and question are selectors, such as "$inputs.last_sheet".
    """
    return hosted_build.step(
        "rf/decision_model@v1", name, media=picture, model_version=model, question_type="choice",
        question=question, options=OPTIONS, api_key="rf_key:account")


def answer_outputs() -> dict[str, str]:
    """{output name: selector} for everything the two decision steps answer."""
    outputs = {}
    for step_name in SHEET_STEPS:
        for field in ("choice", "probability", "probabilities", "error_status"):
            outputs["%s_%s" % (step_name, field)] = "$steps.%s.%s" % (step_name, field)
    return outputs


def ask_for_a_choice(blocks: list[JsonObject]) -> None:
    """Change the last line of the question in the two blocks that draw a sheet and write one."""
    for block in blocks:
        if block["manifest"]["block_type"] in ("SearchSheet", "LastSheet"):
            code = block["code"]["run_function_code"]
            assert code.count(JSON_LINE) == 1
            block["code"]["run_function_code"] = code.replace(JSON_LINE, CHOICE_LINE)


def choice_steps(hosted_build: ModuleType, gemini_step: JsonObject, model: str) -> list[JsonObject]:
    """The two steps in place of a Gemini step that reads a sheet.

    The decision block, then a block that writes its choice as the text the chain reads.
    """
    name = gemini_step["name"]
    decide = decision_step(
        hosted_build, name, gemini_step["images"], gemini_step["prompt"], model)
    write_as_text = hosted_build.step(
        "ChoiceAsText", name + "_text", choice="$steps.%s.choice" % name,
        probability="$steps.%s.probability" % name)
    return [decide, write_as_text]


def read_from_text_steps(step: JsonObject) -> JsonObject:
    """A copy of a step that reads the answers from the ChoiceAsText blocks."""
    new_step = {}
    for field, value in step.items():
        new_step[field] = NEW_SELECTORS.get(value, value) if isinstance(value, str) else value
    return new_step


def with_decision_steps(
        hosted_build: ModuleType, old_steps: list[JsonObject], model: str) -> list[JsonObject]:
    """The chain's steps with the decision block in place of the Gemini block on both sheets."""
    steps = []
    for old_step in old_steps:
        if old_step["name"] in SHEET_STEPS:
            steps += choice_steps(hosted_build, old_step, model)
        else:
            steps.append(read_from_text_steps(old_step))
    return steps


def whole_chain_definition(hosted_build: ModuleType, model: str) -> JsonObject:
    """kick3d-contact-exact with `model` reading the two sheets, and its answers as outputs."""
    definition = json.loads(EXACT_DEFINITION.read_text())
    ask_for_a_choice(definition["dynamic_blocks_definitions"])
    definition["dynamic_blocks_definitions"].append(hosted_build.ours(
        "ChoiceAsText", "The chosen option in the form the sheet blocks read.",
        ["choice", "probability"], {"answer": "string"}, AS_TEXT, "run_text",
        accepts_empty_values=True))
    definition["steps"] = with_decision_steps(hosted_build, definition["steps"], model)
    new_outputs = {
        **answer_outputs(),
        "boxes_answer": "$steps.find_kicker.output",
        "last_question": "$steps.last_sheet.prompt",
    }
    for name, selector in new_outputs.items():
        definition["outputs"].append({"type": "JsonField", "name": name, "selector": selector})
    return definition


def same_pictures_definition(hosted_build: ModuleType, model: str) -> JsonObject:
    """Only the two decision steps; both sheets and both questions are inputs."""
    pictures_in = [{"type": "WorkflowImage", "name": name} for name in SHEET_PICTURES]
    questions_in = [{"type": "WorkflowParameter", "name": name}
                    for name in ("search_question", "last_question")]
    steps = [
        decision_step(hosted_build, "search", "$inputs.search_sheet", "$inputs.search_question",
                      model),
        decision_step(hosted_build, "last_look", "$inputs.last_sheet", "$inputs.last_question",
                      model),
    ]
    return hosted_build.workflow(pictures_in + questions_in, [], steps, answer_outputs())


def build() -> None:
    """Write both definitions for each model."""
    hosted_build = load_hosted_build()
    for model in MODELS:
        definitions = {"whole": whole_chain_definition(hosted_build, model),
                       "same": same_pictures_definition(hosted_build, model)}
        for way, definition in definitions.items():
            path = HERE / (DEFINITION_FILES[way] % model)
            path.write_text(json.dumps(definition, indent=1))
