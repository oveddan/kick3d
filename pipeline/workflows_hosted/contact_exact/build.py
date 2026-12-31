"""Write kick3d-contact-exact.json.   python3 -B pipeline/workflows_hosted/contact_exact/build.py"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
found = importlib.util.spec_from_file_location("hosted_build", HERE.parent / "build.py")
b = importlib.util.module_from_spec(found)
found.loader.exec_module(b)


def code():
    text = (HERE / "pictures.py").read_text()
    return text[text.index("BOXES = "):] + "\n\n" + (HERE / "blocks/exact.py").read_text()


def exact():
    one, both, c = {"is_dimensionality_reference": True}, {"picture": "image", "prompt": "string"}, code()
    make = lambda kind, says, more, run: b.ours(kind, says, {"frames": one, **more, "words": {}}, both, c, run, output_dimensionality_offset=-1)      # noqa: E731
    blocks = [make("KickerFrames", "Six frames on one picture, and the question where the kicker is.", {}, "run_boxes"),
              make("SearchSheet", "24 frames spread over the stretch, cropped on the kicker, on one numbered sheet.", {"boxes_answer": {}}, "run_search"),
              make("LastSheet", "The 24 consecutive frames round the tile named on the first sheet.", {"boxes_answer": {}, "search_answer": {}}, "run_last"),
              b.ours("KickerPicture", "The contact frame round the kick, and the question where the kicker and the ball are in it.",
                     {"frames": one, **{n: {} for n in ("boxes_answer", "search_answer", "last_answer", "words")}}, {**both, "window": "list_of_values"}, c, "run_kicker", output_dimensionality_offset=-1),
              b.ours("ExactContact", "The contact frame's number and the kicker's box there.", {n: {} for n in ("numbers", "boxes_answer", "search_answer", "last_answer", "kicker_answer", "window")},
                     {"frame": "integer", "confidence": "float", "kicker_box": "list_of_values", "why": "string", "ball": "string", "boxes_seen": "dictionary"}, c, "run_contact", accepts_empty_values=True)]
    answers = {"boxes_answer": "$steps.find_kicker.output"}
    named = {**answers, "search_answer": "$steps.search.output", "last_answer": "$steps.last_look.output"}
    given = {"frames": "$inputs.frames", "words": "$inputs.words"}
    return b.workflow([{"type": "WorkflowImage", "name": "frames"}, {"type": "WorkflowParameter", "name": "numbers"}, {"type": "WorkflowParameter", "name": "words", "default_value": ""}], blocks,
                      [b.step("KickerFrames", "kicker_frames", **given), b.gemini("find_kicker", "$steps.kicker_frames.picture", "$steps.kicker_frames.prompt", 6000),
                       b.step("SearchSheet", "search_sheet", **given, **answers), b.gemini("search", "$steps.search_sheet.picture", "$steps.search_sheet.prompt", 6000),
                       b.step("LastSheet", "last_sheet", **given, **answers, search_answer="$steps.search.output"), b.gemini("last_look", "$steps.last_sheet.picture", "$steps.last_sheet.prompt", 6000),
                       b.step("KickerPicture", "kicker_picture", **given, **named), b.gemini("find_kicker_at_contact", "$steps.kicker_picture.picture", "$steps.kicker_picture.prompt", 6000),
                       b.step("ExactContact", "contact", numbers="$inputs.numbers", **named, kicker_answer="$steps.find_kicker_at_contact.output", window="$steps.kicker_picture.window")],
                      {**{n: "$steps.contact." + n for n in ("frame", "confidence", "kicker_box", "why", "ball", "boxes_seen")}, "search_sheet": "$steps.search_sheet.picture", "last_sheet": "$steps.last_sheet.picture", "kicker_picture": "$steps.kicker_picture.picture"})


if __name__ == "__main__":
    (HERE / "kick3d-contact-exact.json").write_text(json.dumps(exact(), indent=1))
