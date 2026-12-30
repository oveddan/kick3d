"""Write the Workflow definitions the evals run, from those the chain and the comparison use.

    pipeline/workflow/.venv/bin/python -B experiments/contact/evals/contact/build.py

A Case of a Workflow Eval takes one uploaded picture an input, not a batch, so the frames of a shot
travel as tiles of a few large pictures: a "film" in 4 pieces, strips in 2 (one picture may have 40
million pixels). Three blocks from film_blocks.py are added; the questions, the model steps and the
blocks in between are untouched.

In front:
    TakeFilm        An eval gives a picture as a batch of one. This takes it out, so that everything
                    after it lies at the level it has in the chain.
    CutFilm         Cuts the film back to its frames.
Behind:
    ContactNumber   Gives `contact_frame`: the frame, or -1 when none is given, so that "no answer"
                    fails the check instead of being left out.

Pictures among the outputs are dropped: an eval keeps every output.

The decision variants (DECISIONS) differ only in the model: same strips, same yes/no question, same
reduction to a frame. These two are all the models `decision_model@v1` offers (read from the hosted
service 2026-12-28); `open_ai_decisions@v1` offers only GPT-6 Luna, which is already here.
"""
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
from definition_builder import JsonObject, load_hosted_build  # noqa: E402


class Source(NamedTuple):
    """A definition to start from."""

    path: str                  # from the project's root
    pictures_input: str        # its input that takes the batch of pictures
    piece_count: int           # how many large pictures build_cases.py spreads those over


EXACT = Source("pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json", "frames", 4)
STRIPS = Source("pipeline/workflows_hosted/contact_decision/kick3d-contact-strips.json", "pictures", 2)
# Definition to write: the decision model in it.
DECISIONS = {
    "kick3d-contact-gemini-decision-2-film": "gemini-decision-2",
    "kick3d-contact-gpt-6-luna-film": "gpt-6-luna",
}
FILM_INPUTS = ("film", "film_2", "film_3", "film_4")      # inputs for the large pictures

# The source of the three added blocks. `ours` copies each run function, with what it uses, into the
# definitions.
BLOCKS_SOURCE = (HERE / "film_blocks.py").read_text()


def take_film_block(hosted_build: ModuleType, film_names: tuple[str, ...]) -> JsonObject:
    """The block that takes the large pictures out of their batches of one.

    film_names: the inputs that hold them. The offset of -1 takes one level of batches away.
    """
    inputs = {name: {} for name in film_names}
    inputs["film"] = {"is_dimensionality_reference": True}
    about = ("The pictures of the one Case that is running, "
             "as single pictures instead of batches of one.")
    return hosted_build.ours(
        "TakeFilm", about, inputs, {name: "image" for name in film_names}, BLOCKS_SOURCE,
        "run_take", output_dimensionality_offset=-1)


def cut_film_block(hosted_build: ModuleType, film_names: tuple[str, ...]) -> JsonObject:
    """The block that cuts the large pictures into frames. The offset of 1 makes a batch of them."""
    return hosted_build.ours(
        "CutFilm", "One large picture back to the frames it is made of.",
        [*film_names, "numbers", "tile_width", "tile_height"], {"frames": "image"},
        BLOCKS_SOURCE, "run_cut", output_dimensionality_offset=1)


def contact_number_block(hosted_build: ModuleType) -> JsonObject:
    """The block that gives the contact frame as a number, also when there is none."""
    return hosted_build.ours(
        "ContactNumber", "The contact frame's number, or -1 when none was given.",
        ["frame"], {"contact_frame": "integer"}, BLOCKS_SOURCE, "run_number",
        accepts_empty_values=True)


def film_inputs(
    old_inputs: list[JsonObject],
    pictures_input: str,
    film_names: tuple[str, ...],
) -> list[JsonObject]:
    """The definition's inputs with the large pictures and a tile's size in place of the batch."""
    films = [{"type": "WorkflowImage", "name": name} for name in film_names]
    others = [old_input for old_input in old_inputs if old_input["name"] != pictures_input]
    tile_size = [{"type": "WorkflowParameter", "name": name}
                 for name in ("tile_width", "tile_height")]
    return films + others + tile_size


def take_film_step(hosted_build: ModuleType, film_names: tuple[str, ...]) -> JsonObject:
    """The step that runs TakeFilm on the inputs."""
    pictures = {name: "$inputs." + name for name in film_names}
    return hosted_build.step("TakeFilm", "take_film", **pictures)


def cut_film_step(hosted_build: ModuleType, film_names: tuple[str, ...]) -> JsonObject:
    """The step that runs CutFilm on what TakeFilm gives."""
    pictures = {name: "$steps.take_film." + name for name in film_names}
    return hosted_build.step(
        "CutFilm", "cut_film", **pictures, numbers="$inputs.numbers",
        tile_width="$inputs.tile_width", tile_height="$inputs.tile_height")


def read_cut_frames(steps: list[JsonObject], pictures_input: str) -> list[JsonObject]:
    """The steps, with the frames cut from the film wherever they read the batch of pictures."""
    text = json.dumps(steps)
    text = text.replace('"$inputs.%s"' % pictures_input, '"$steps.cut_film.frames"')
    return json.loads(text)


def frame_selector(outputs: list[JsonObject]) -> str:
    """Where a definition reads its output `frame`."""
    return next(output["selector"] for output in outputs if output["name"] == "frame")


def film_outputs(old_outputs: list[JsonObject]) -> list[JsonObject]:
    """The contact frame as a number, then the old outputs without the pictures."""
    contact_frame = {"type": "JsonField", "name": "contact_frame",
                     "selector": "$steps.number.contact_frame"}
    kept = [output for output in old_outputs if not output["selector"].endswith(".picture")]
    return [contact_frame, *kept]


def film_definition(source: Source) -> JsonObject:
    """The definition `source`, changed to take films instead of a batch of pictures."""
    hosted_build = load_hosted_build()
    old = json.loads((ROOT / source.path).read_text())
    film_names = FILM_INPUTS[:source.piece_count]
    blocks = [
        take_film_block(hosted_build, film_names), cut_film_block(hosted_build, film_names),
        *old["dynamic_blocks_definitions"], contact_number_block(hosted_build)]
    steps = [
        take_film_step(hosted_build, film_names), cut_film_step(hosted_build, film_names),
        *read_cut_frames(old["steps"], source.pictures_input),
        hosted_build.step("ContactNumber", "number", frame=frame_selector(old["outputs"]))]
    return dict(
        old, inputs=film_inputs(old["inputs"], source.pictures_input, film_names),
        dynamic_blocks_definitions=blocks, steps=steps, outputs=film_outputs(old["outputs"]))


def decision_definition(model: str) -> JsonObject:
    """The strips definition with `model` in its decision step."""
    definition = film_definition(STRIPS)
    ask_step = next(step for step in definition["steps"] if step["name"] == "ask")
    ask_step["model_version"] = model
    return definition


def main() -> None:
    """Write one JSON file a definition, beside this file."""
    definitions = {"kick3d-contact-exact-film": film_definition(EXACT)}
    for name, model in DECISIONS.items():
        definitions[name] = decision_definition(model)
    for name, definition in definitions.items():
        (HERE / (name + ".json")).write_text(json.dumps(definition, indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
