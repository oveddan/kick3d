"""Write kick3d-who-goalkeeper.json.   python3 -B pipeline/workflows_hosted/who_goalkeeper/build.py

A picture of a football shot with numbered people -> which number is the goalkeeper of the defending
side, or none. Roboflow's Gemini block with the live chain's model, then a Python block that reads its
answer. One question a picture; pipeline/whole_move/goalkeeper_ask.py draws the pictures and calls it.
"""
import importlib.util
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
NAME = "kick3d-who-goalkeeper"

QUESTION = """This is one picture from a football (soccer) broadcast, at about the moment a player shoots at a goal. Everybody found near the goal that is being shot at is boxed, each with a number above his head. Players further away have no box. Below the picture is a strip with an enlarged crop of each numbered person, under the same number.

Which number is the GOALKEEPER OF THE DEFENDING SIDE: the one who guards the goal that is being shot at?

What to look at:
- his shirt, shorts and socks differ in colour from BOTH teams of outfield players, those without a box included;
- he stands in or near the goal, facing the play, or he has come out towards the shooter, or he is diving or lying after a dive;
- his gloves, only if he is large enough: at this size they often cannot be seen.

Do not take: the referee or an assistant, an outfield player who stands on the goal line or near the goal, or a photographer, ball boy or steward behind it.

The goalkeeper is often not in the picture, or is there without a box. Then answer null: do not name the next best person.

Reply with strict JSON only: {"goalkeeper": the number, or null if he is not one of the numbered people, "reason": "one short sentence: what shows it", "confidence": number 0..1}"""


def hosted_build() -> Any:
    """pipeline/workflows_hosted/build.py, which has the parts of every definition. By its path: same name as this."""
    found = importlib.util.spec_from_file_location("hosted_build", HERE.parent / "build.py")
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def definition() -> dict[str, Any]:
    """kick3d-who-goalkeeper."""
    build = hosted_build()
    read_answer = build.ours(
        "ReadGoalkeeper", "The number the model names, if a person in the picture has it.",
        ["answer", "people"],
        {"number": "integer", "understood": "boolean", "reason": "string", "confidence": "float"},
        (HERE / "blocks/goalkeeper.py").read_text(), "run_goalkeeper")
    steps = [
        build.gemini("name_him", "$inputs.picture", QUESTION, build.TOKENS_FOR_ONE_SHOT),
        build.step("ReadGoalkeeper", "read", answer="$steps.name_him.output",
                   people="$inputs.people"),
    ]
    outputs = {name: "$steps.read." + name for name in ("number", "understood", "reason", "confidence")}
    return build.workflow(
        [build.image_input("picture"), build.input_per_picture("people", "integer")], [read_answer],
        steps, outputs)


if __name__ == "__main__":
    (HERE / (NAME + ".json")).write_text(json.dumps(definition(), indent=1) + "\n")
    print("wrote", NAME + ".json")
