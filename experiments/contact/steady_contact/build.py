"""Variants of the chain's exact-contact Workflow that may give a steadier answer.

    pipeline/workflow/.venv/bin/python -B experiments/contact/steady_contact/build.py

Writes one definition a variant to definitions/. The chain's own definition is only read.

chain           as it is: three questions (box the kicker, first sheet, last look), 3 model calls
temperature_0   the same, with the model's temperature at 0
vote            every question asked on three looks at its picture, one voted answer goes on; 9 calls
three_chains    the kicker asked on three looks, each answer followed to a frame, the middle frame
                taken; 9 calls

Not here: the model's thinking at "high". It stopped at the chain's 6000 tokens, and with 32000 no
answer came within the 100 s after which the service cuts a request off (HTTP 524, 4 kicks).
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
from definition_builder import JsonObject, load_hosted_build  # noqa: E402

CHAIN = ROOT / "pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json"
DEFINITIONS = HERE / "definitions"
BLOCKS_SOURCE = (HERE / "steady_blocks.py").read_text()
LOOKS = (1, 2, 3)

# The chain's three questions: {step that asks: (step that draws its picture, block that votes)}
QUESTIONS = {
    "find_kicker": ("kicker_frames", "VoteOnBoxes"),
    "search": ("search_sheet", "VoteOnTile"),
    "last_look": ("last_sheet", "VoteOnTile"),
}
# Output of ours: the question whose answer it shows
ANSWER_OUTPUTS = {"boxes": "find_kicker", "first_sheet": "search", "last_look": "last_look"}
hosted_build = load_hosted_build()


def read_chain() -> JsonObject:
    """The chain's definition, without pictures among its outputs and with its three answers."""
    definition = json.loads(CHAIN.read_text())
    kept = [output for output in definition["outputs"]
            if not output["selector"].endswith(".picture")]
    answers = {name: "$steps.%s.output" % question for name, question in ANSWER_OUTPUTS.items()}
    definition["outputs"] = kept + hosted_build.json_outputs(answers)
    return definition


def with_temperature(temperature: float) -> JsonObject:
    """The chain with the model's temperature set in all three questions."""
    definition = read_chain()
    for step in definition["steps"]:
        if step["name"] in QUESTIONS:
            step["temperature"] = temperature
    return definition


def three_looks_block() -> JsonObject:
    """The block that gives a picture in three slightly different forms."""
    return hosted_build.ours(
        "ThreeLooks", "One picture as it is, compressed more, and a little smaller.",
        ["picture"], {"look_%d" % look: "image" for look in LOOKS}, BLOCKS_SOURCE,
        "run_three_looks")


def vote_block(kind: str, about: str, run: str) -> JsonObject:
    """A block that makes one answer out of three."""
    answers = ["answer_%d" % look for look in LOOKS]
    return hosted_build.ours(kind, about, answers, {"answer": "string"}, BLOCKS_SOURCE, run)


def ask_three_times(question: JsonObject) -> list[JsonObject]:
    """The steps that ask one of the chain's questions on three looks. question: its step."""
    name = question["name"]
    drawn_by = QUESTIONS[name][0]
    looks_step = "%s_looks" % name
    looks = hosted_build.step("ThreeLooks", looks_step, picture="$steps.%s.picture" % drawn_by)
    asks = [dict(question, name="%s_%d" % (name, look),
                 images="$steps.%s.look_%d" % (looks_step, look)) for look in LOOKS]
    return [looks, *asks]


def vote_step(name: str) -> JsonObject:
    """The step that votes on the three answers to a question."""
    answers = {"answer_%d" % look: "$steps.%s_%d.output" % (name, look) for look in LOOKS}
    return hosted_build.step(QUESTIONS[name][1], "%s_vote" % name, **answers)


def replace_in(value: JsonObject | list, replacements: dict[str, str]) -> JsonObject | list:
    """A part of a definition with some whole strings replaced by others."""
    text = json.dumps(value)
    for old, new in replacements.items():
        text = text.replace(json.dumps(old), json.dumps(new))
    return json.loads(text)


def with_votes() -> JsonObject:
    """The chain with each question asked three times and a vote behind it."""
    definition = read_chain()
    steps = []
    for step in definition["steps"]:
        if step["name"] in QUESTIONS:
            steps += [*ask_three_times(step), vote_step(step["name"])]
        else:
            steps.append(step)
    voted = {"$steps.%s.output" % name: "$steps.%s_vote.answer" % name for name in QUESTIONS}
    definition["steps"] = replace_in(steps, voted)
    definition["outputs"] = replace_in(definition["outputs"], voted)
    definition["dynamic_blocks_definitions"] += [
        three_looks_block(),
        vote_block("VoteOnBoxes", "The answer the other two agree with most.", "run_vote_on_boxes"),
        vote_block("VoteOnTile", "The middle one of the tiles named.", "run_vote_on_tile")]
    return definition


def follow_one_answer(steps: list[JsonObject], look: int) -> list[JsonObject]:
    """Everything the chain does after the first question, for one of its three answers."""
    followed = [step for step in steps if step["name"] not in ("kicker_frames", "find_kicker")]
    renamed = {"$steps.find_kicker.output": "$steps.find_kicker_%d.output" % look}
    for step in followed:
        old, new = step["name"], "%s_%d" % (step["name"], look)
        renamed[old] = new
        for output in ("output", "picture", "prompt"):
            renamed["$steps.%s.%s" % (old, output)] = "$steps.%s.%s" % (new, output)
    return replace_in(copy.deepcopy(followed), renamed)


def middle_contact_block() -> JsonObject:
    """The block that takes the middle one of three contact frames. A frame may be missing."""
    inputs = ["%s_%d" % (kind, look) for kind in ("frame", "box") for look in LOOKS]
    return hosted_build.ours(
        "MiddleContact", "The middle one of three contact frames.", inputs,
        {"frame": "integer", "kicker_box": "list_of_values"}, BLOCKS_SOURCE, "run_middle_contact",
        accepts_empty_values=True)


def with_three_chains() -> JsonObject:
    """The kicker asked three times, each answer followed to a frame, the middle frame taken."""
    definition = read_chain()
    old_steps = {step["name"]: step for step in definition["steps"]}
    steps = [old_steps["kicker_frames"], *ask_three_times(old_steps["find_kicker"])]
    for look in LOOKS:
        steps += follow_one_answer(definition["steps"], look)
    given = {"frame_%d" % look: "$steps.contact_%d.frame" % look for look in LOOKS}
    given.update({"box_%d" % look: "$steps.contact_%d.kicker_box" % look for look in LOOKS})
    steps.append(hosted_build.step("MiddleContact", "middle", **given))
    outputs = {"frame": "$steps.middle.frame", "kicker_box": "$steps.middle.kicker_box", **given}
    definition["dynamic_blocks_definitions"] += [three_looks_block(), middle_contact_block()]
    return dict(definition, steps=steps, outputs=hosted_build.json_outputs(outputs))


def main() -> None:
    """Write every variant."""
    variants = {
        "chain": read_chain(),
        "temperature_0": with_temperature(0.0),
        "vote": with_votes(),
        "three_chains": with_three_chains(),
    }
    DEFINITIONS.mkdir(exist_ok=True)
    for name, definition in variants.items():
        (DEFINITIONS / (name + ".json")).write_text(json.dumps(definition, indent=1))
        print("wrote", name, len(definition["steps"]), "steps")


if __name__ == "__main__":
    main()
