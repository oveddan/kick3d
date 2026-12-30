"""Writes the variants of the three Gemini Workflows into definitions/. The originals are only read.

    python3 -B experiments/local_vs_hosted/faster_questions/build_variants.py
"""
import copy
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEMINI = "roboflow_core/google_gemini@v8"
Definition = dict[str, Any]
ROUGH = json.loads((ROOT / "pipeline/workflows_hosted/kick3d-contact.json").read_text())
EXACT = json.loads((ROOT / "pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json").read_text())
PICK = json.loads((ROOT / "pipeline/workflows_hosted/kick3d-pick.json").read_text())
MODELS = {"neon": ("gemini-4-neon", "low"), "carbon": ("gemini-4-carbon", "low"),
          "hydrogen": ("gemini-4-hydrogen", "low"), "flash38": ("gemini-3.8-flash", "low"),
          "flash37": ("gemini-3.7-flash", "low"), "flash36": ("gemini-3.6-flash", "minimal"),
          "flash35": ("gemini-3.5-flash", "minimal"),
          "lite35": ("gemini-3.5-flash-lite", "minimal"),
          "lite31": ("gemini-3.1-flash-lite", "minimal"), "flash25": ("gemini-2.5-flash", None)}


def with_models(definition: Definition, models: dict[str, str]) -> Definition:
    """A copy in which the Gemini steps named ask another model. models: {step or "*": model}."""
    changed = copy.deepcopy(definition)
    for step in changed["steps"]:
        name = models.get(step["name"], models.get("*"))
        if step["type"] == GEMINI and name:
            step["model_version"], step["thinking_level"] = MODELS[name]
            if step["thinking_level"] is None:
                del step["thinking_level"]
    return changed


# ---- contact-exact with the search and the last look asked at the same time
MOST_WINDOWS = 11  # 2.8 seconds at 60 pictures a second are 169 frames
STARTS_CODE = """
STRIDE = 16


def window_starts(length):
    \"\"\"Where each stretch of TILES consecutive frames starts; the last one ends at the end.\"\"\"
    end = max(length - TILES, 0)
    return sorted({*range(0, end, STRIDE), end})
"""
WINDOWS_CODE = """
def run_windows(self, frames, boxes_answer, words):
    outputs = {"picture_%d" % place: None for place in range(MOST_WINDOWS)}
    for place, first in enumerate(window_starts(len(frames))):
        outputs["picture_%d" % place], outputs["prompt"] = _sheet(frames, list(range(first, min(first + TILES, len(frames)))), boxes_answer, "consecutive frames", words)
    return outputs
""".replace("MOST_WINDOWS", str(MOST_WINDOWS))
CHOOSE_CODE = """
def run_contact_of_windows(self, numbers, boxes_answer, search_answer, %s):
    answers = [%s]
    length = len(numbers)
    found, sure = _asked(search_answer, _spread(length, TILES))
    starts = window_starts(length)
    wanted = _last(length, length // 2 if found is None else found)[0]
    chosen = min(range(len(starts)), key=lambda place: abs(starts[place] - wanted))
    places = list(range(starts[chosen], min(starts[chosen] + TILES, length)))
    at = _spread(length, 6)
    seen = [(p, b) for p, b in zip(at, to_tiles(_json(boxes_answer).get("boxes"), len(at))) if b]
    if not seen or found is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "the kicker was not found" if not seen else "no contact seen in the stretch"}
    exact, sure = _asked(answers[chosen], places)
    if exact is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "no contact seen in the consecutive frames"}
    box = [round(float(np.interp(exact, [p for p, _ in seen], [b[i] for _, b in seen]))) for i in range(4)]
    return {"frame": int(numbers[exact]), "confidence": sure, "kicker_box": box, "why": None}
""" % (", ".join("answer_%d=None" % place for place in range(MOST_WINDOWS)),
       ", ".join("answer_%d" % place for place in range(MOST_WINDOWS)))


def block_of(definition: Definition, name: str) -> Definition:
    """The definition of one of our own blocks."""
    return next(block for block in definition["dynamic_blocks_definitions"]
                if block["manifest"]["block_type"] == name)


def step_of(definition: Definition, name: str) -> Definition:
    """One step, by name."""
    return next(step for step in definition["steps"] if step["name"] == name)


def with_windows() -> Definition:
    """Every stretch of 24 consecutive frames is asked about at the same time as the search. The
    search then says which of those answers counts. The questions are the same, word for word."""
    changed = copy.deepcopy(EXACT)
    last, contact = block_of(changed, "LastSheet"), block_of(changed, "ExactContact")
    last["code"]["run_function_code"] += STARTS_CODE + WINDOWS_CODE
    last["code"]["run_function_name"] = "run_windows"
    last["manifest"].update(block_type="WindowSheets",
                            description="A sheet for every stretch of 24 consecutive frames.")
    del last["manifest"]["inputs"]["search_answer"]
    picture = last["manifest"]["outputs"].pop("picture")
    contact["code"]["run_function_code"] += STARTS_CODE + CHOOSE_CODE
    contact["code"]["run_function_name"] = "run_contact_of_windows"
    contact["manifest"].update(block_type="ContactOfWindows", accepts_empty_values=True)
    answer = contact["manifest"]["inputs"].pop("last_answer")
    sheets, look, step = (step_of(changed, name) for name in ("last_sheet", "last_look", "contact"))
    sheets["type"], step["type"] = "WindowSheets", "ContactOfWindows"
    del sheets["search_answer"], step["last_answer"]
    changed["steps"].remove(look)
    for place in range(MOST_WINDOWS):
        last["manifest"]["outputs"]["picture_%d" % place] = copy.deepcopy(picture)
        contact["manifest"]["inputs"]["answer_%d" % place] = copy.deepcopy(answer)
        changed["steps"].insert(-1, dict(look, name="look_%d" % place,
                                         images="$steps.last_sheet.picture_%d" % place))
        step["answer_%d" % place] = "$steps.look_%d.output" % place
    changed["outputs"] = [output for output in changed["outputs"] if "sheet" not in output["name"]]
    return changed


# ---- contact-exact in two questions: the kicker and the rough tile in one
FOLDED_CODE = """
FOLDED = \"\"\"This picture shows %(k)d evenly spaced frames of one shot of a football (soccer) video, in time order, tiles numbered 1..%(k)d, left to right then top to bottom. In this shot one player makes the main kick, usually a shot at goal.%(about)s
Which tile is the moment that player's boot strikes the ball for that kick? Look at where the ball is relative to the boot, and at where the ball's direction of travel changes: once the ball is moving away from the boot, contact was earlier. Touches while dribbling or controlling the ball are not the kick.
Also give a box around the whole body of that player (the one who strikes the ball, not a defender or the goalkeeper) in that tile, and in the tiles before and after it.
Reply with strict JSON only: {"contact_tile": 1..%(k)d, or null if the boot never meets the ball in these tiles, "confidence": number 0..1, "boxes": {"tile number": [ymin, xmin, ymax, xmax] in 0..1000 of that ONE TILE, not of the whole picture}}\"\"\"


def run_folded(self, frames, words):
    places = _spread(len(frames), TILES)
    return {"picture": WorkflowImageData.copy_and_replace(origin_image_data=frames[0], numpy_image=grid([frames[p].numpy_image for p in places], (640, 360), 4)),
            "prompt": FOLDED % dict(k=len(places), about=about(words))}
"""
FOLDED_LAST_CODE = """
def folded_boxes(answer, length):
    \"\"\"[(place among the frames, box in 0..1000 of the picture)] of the tiles that got one.\"\"\"
    places, found = _spread(length, TILES), _json(answer).get("boxes") or {}
    return [(places[int(tile) - 1], box) for tile, box in sorted(found.items(), key=lambda each: int(each[0]))
            if tile.isdigit() and 1 <= int(tile) <= len(places) and good(box)]
"""
FOLDED_SHEET_CODE = """
def run_folded_last(self, frames, search_answer, words):
    length = len(frames)
    found, _ = _asked(search_answer, _spread(length, TILES))
    places, seen = _last(length, length // 2 if found is None else found), folded_boxes(search_answer, length)
    h, w = frames[0].numpy_image.shape[:2]
    crops = [cut(frames[p].numpy_image, x) for p, x in zip(places, windows([b for _, b in seen], [p for p, _ in seen], places, w, h, least=400 * w / 1920))]
    return {"picture": WorkflowImageData.copy_and_replace(origin_image_data=frames[0], numpy_image=grid(crops, (480, 270), 4)), "prompt": FINE % dict(k=len(places), kind="consecutive frames", about=about(words))}
"""
FOLDED_CONTACT_CODE = """
def run_folded_contact(self, numbers, search_answer, last_answer):
    length = len(numbers)
    seen = folded_boxes(search_answer, length)
    found, sure = _asked(search_answer, _spread(length, TILES))
    if not seen or found is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "the kicker was not found" if not seen else "no contact seen in the stretch"}
    exact, sure = _asked(last_answer, _last(length, found))
    if exact is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "no contact seen in the consecutive frames"}
    box = [round(float(np.interp(exact, [p for p, _ in seen], [b[i] for _, b in seen]))) for i in range(4)]
    return {"frame": int(numbers[exact]), "confidence": sure, "kicker_box": box, "why": None}
"""


def folded() -> Definition:
    """Two questions in a row: where the kick is and who makes it, on 24 whole frames; then the last
    look, cropped on him."""
    changed = copy.deepcopy(EXACT)
    search, last = block_of(changed, "SearchSheet"), block_of(changed, "LastSheet")
    contact = block_of(changed, "ExactContact")
    search["code"]["run_function_code"] += FOLDED_CODE
    search["code"]["run_function_name"] = "run_folded"
    last["code"]["run_function_code"] += FOLDED_LAST_CODE + FOLDED_SHEET_CODE
    last["code"]["run_function_name"] = "run_folded_last"
    contact["code"]["run_function_code"] += FOLDED_LAST_CODE + FOLDED_CONTACT_CODE
    contact["code"]["run_function_name"] = "run_folded_contact"
    for block, name in ((search, "FoldedSheet"), (last, "FoldedLastSheet"),
                        (contact, "FoldedContact")):
        del block["manifest"]["inputs"]["boxes_answer"]
        block["manifest"]["block_type"] = name
    changed["steps"] = [step for step in changed["steps"]
                        if step["name"] not in ("kicker_frames", "find_kicker")]
    for name, block in (("search_sheet", "FoldedSheet"), ("last_sheet", "FoldedLastSheet"),
                        ("contact", "FoldedContact")):
        step_of(changed, name)["type"] = block
        del step_of(changed, name)["boxes_answer"]
    changed["dynamic_blocks_definitions"] = [
        block for block in changed["dynamic_blocks_definitions"]
        if block["manifest"]["block_type"] != "KickerFrames"]
    changed["outputs"] = [output for output in changed["outputs"] if "sheet" not in output["name"]]
    return changed


def with_smaller_tiles(definition: Definition) -> Definition:
    """The question pictures at two thirds (24 tiles) and half (the kicker's 6) of their size."""
    changed = copy.deepcopy(definition)
    for block in changed["dynamic_blocks_definitions"]:
        code = block["code"]["run_function_code"]
        block["code"]["run_function_code"] = (code.replace("(480, 270)", "(320, 180)")
                                              .replace("(960, 540)", "(480, 270)"))
    return changed


def pick_all_at_once() -> Definition:
    """The pick with every shot described at the same time: the block sends 8 at a time if not told."""
    changed = copy.deepcopy(PICK)
    step_of(changed, "describe")["max_concurrent_requests"] = 32
    return changed


def pick_without_judge() -> Definition:
    """Only the question about each shot; a shot is picked if a kick is seen in it. No question about
    the whole video, so it can be asked per shot as soon as its sheet is there."""
    changed = pick_all_at_once()
    changed["steps"] = [step for step in changed["steps"] if step["name"] in ("describe", "label")]
    changed["dynamic_blocks_definitions"] = [block_of(changed, "ReadLabel")]
    changed["inputs"] = changed["inputs"][:1]
    changed["outputs"] = [dict(type="JsonField", name=name, selector="$steps.label." + name)
                          for name in ("label", "kick_seen")]
    return changed


def only_sending() -> Definition:
    """No question at all: what sending the pictures and drawing the first sheet takes."""
    changed = copy.deepcopy(EXACT)
    changed["steps"] = changed["steps"][:1]
    changed["dynamic_blocks_definitions"] = [block_of(changed, "KickerFrames")]
    changed["outputs"] = [dict(type="JsonField", name="prompt",
                               selector="$steps.kicker_frames.prompt")]
    return changed


def write(name: str, definition: Definition) -> None:
    """definitions/NAME.json"""
    (HERE / "definitions").mkdir(exist_ok=True)
    (HERE / "definitions" / (name + ".json")).write_text(json.dumps(definition, indent=1) + "\n")


def main() -> None:
    """All variants."""
    for model in MODELS:
        write("rough-" + model, with_models(ROUGH, {"*": model}))
        if model != "flash25":  # HTTP 400 at the rough contact
            write("exact-" + model, with_models(EXACT, {"*": model}))
    for model in ("carbon", "hydrogen", "flash36", "flash35", "lite35"):
        write("pick-wide-judge-" + model, with_models(pick_all_at_once(), {"judge": model}))
    write("pick-wide", pick_all_at_once())
    write("pick-no-judge", pick_without_judge())
    write("exact-sending", only_sending())
    write("exact-windows", with_windows())
    write("exact-folded", folded())
    write("exact-small-tiles", with_smaller_tiles(EXACT))
    write("exact-box-flash36", with_models(EXACT, {"find_kicker": "flash36"}))
    write("exact-box-lite35", with_models(EXACT, {"find_kicker": "lite35"}))
    write("exact-windows-box-lite35", with_models(with_windows(), {"find_kicker": "lite35"}))


if __name__ == "__main__":
    main()
