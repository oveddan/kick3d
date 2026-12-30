"""Writes kick3d-ball-xyz-one-view.json, the Workflow of method C; with `save`, also creates it in the private 3d-sports workspace.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/build_workflow.py
    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/build_workflow.py save

A sheet of frames of one view in, x, y, z of the ball in each frame out: a Python block writes the question, Roboflow's
Gemini block with the live chain's model answers it, a Python block reads the answer. The parts are those of
pipeline/workflows_hosted/build.py, which is not changed.
"""
import importlib.util
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOSTED = HERE.parents[1] / "pipeline/workflows_hosted"
NAME = "kick3d-ball-xyz-one-view"
MOST_TOKENS = 16000


def definition() -> dict:
    found = importlib.util.spec_from_file_location("hosted_build", HOSTED / "build.py")
    build = importlib.util.module_from_spec(found)
    found.loader.exec_module(build)
    ask = build.ours("WriteQuestion", "The question for one sheet, plain or with what is known already.", ["frames", "help_given"],
                     {"question": "string"}, (HERE / "blocks/question.py").read_text(), "run_question")
    read = build.ours("ReadPlaces", "x, y, z of each frame from the model's answer.", ["answer", "count"],
                      {"places": "list_of_values", "understood": "boolean"}, (HERE / "blocks/answer.py").read_text(), "run_answer")
    steps = [build.step("WriteQuestion", "write", frames="$inputs.frames", help_given="$inputs.help_given"),
             build.gemini("place_it", "$inputs.sheet", "$steps.write.question", MOST_TOKENS),
             build.step("ReadPlaces", "read", answer="$steps.place_it.output", count="$inputs.count")]
    return build.workflow([build.image_input("sheet"), *[build.request_input(name) for name in ("frames", "help_given", "count")]],
                          [ask, read], steps,
                          {"places": "$steps.read.places", "understood": "$steps.read.understood", "said": "$steps.place_it.output",
                           "question": "$steps.write.question"})


if __name__ == "__main__":
    (HERE / (NAME + ".json")).write_text(json.dumps(definition(), indent=1) + "\n")
    print("wrote", NAME + ".json")
    if "save" in sys.argv:
        sys.path.insert(0, str(HOSTED))
        import hosted
        hosted.HERE = HERE                      # save.py reads the definition from there
        sys.argv = ["save.py", NAME]
        runpy.run_path(str(HOSTED / "save.py"))
