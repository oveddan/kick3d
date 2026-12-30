"""Run variants of the contact Workflow on the 35 kicks with a strong hand label.

    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B \\
        experiments/contact/steady_contact/run.py chain,vote [--turns 3] [--kicks yamal_1,...]
        [--pictures lower_quality]

Every request carries its definition; nothing is saved on Roboflow. The frames, their numbers and
the words are those of the chain's stored run. An answer that is already in out/ is not asked again.

--pictures: what is sent. A steady Workflow gives the same contact frame for all three.
    chain           the chain's own pictures (this is what is sent without the option)
    lower_quality   the same frames, saved at a JPEG quality 10 lower
    trimmed         the chain's pictures without the first and last 4 frames, as if the rough
                    contact before it had come out a little different
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# `sheet_shots` has to be imported before `ask` and `shots`: it adds their folders.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "experiments/contact/evals/contact"), str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
import sheet_shots  # noqa: E402, F401
import ask  # noqa: E402
import shots  # noqa: E402
from definition_builder import JsonObject  # noqa: E402
from eval_cases import CASES_FILE, Case  # noqa: E402
from sheet_ask import shrink_to_width  # noqa: E402

OUT = HERE / "out"
DEFINITIONS = HERE / "definitions"
REQUESTS_AT_ONCE = 5
REQUEST_TIMEOUT = 600        # seconds
QUALITY_STEP = 10            # how much lower the JPEG quality is in "lower_quality"
FRAMES_TRIMMED = 4           # left out at each end in "trimmed"
PICTURE_SETS = ("chain", "lower_quality", "trimmed")
WIDEST_FRAME = 1280          # pixels; the chain never sends wider ones
film_lock = threading.Lock()             # a video is read by one thread at a time


def strong_kicks(only: list[str]) -> list[Case]:
    """The kicks with a strong hand label. only: their names; empty for all."""
    cases = json.loads(CASES_FILE.read_text())
    return [case for case in cases
            if case["label"] == "strong" and (not only or case["name"] in only)]


def workflow_inputs(kick: Case, picture_set: str) -> JsonObject:
    """What the chain sends for a kick, or a variation of it (one of PICTURE_SETS)."""
    numbers = kick["inputs"]["numbers"]
    width, quality = kick["film"]["size"]
    if picture_set == "trimmed":
        numbers = numbers[FRAMES_TRIMMED:-FRAMES_TRIMMED]
    if picture_set == "lower_quality":
        quality -= QUALITY_STEP
    with film_lock:
        frames = shots.film(kick["clip"]).grab(numbers, WIDEST_FRAME)
    jpegs = [ask.jpg(shrink_to_width(frames[number], width), quality)
             for number in numbers]
    return {"frames": [ask.b64(jpeg) for jpeg in jpegs], "numbers": numbers,
            "words": kick["inputs"]["words"]}


def ask_variant(folder: Path, variant: str, kick: Case, turn: int, inputs: JsonObject) -> None:
    """One run of a variant on a kick; the answer goes to out/<pictures>/<variant>/."""
    path = folder / variant / ("%s_%d.json" % (kick["name"], turn))
    if path.is_file():
        return
    definition = json.loads((DEFINITIONS / (variant + ".json")).read_text())
    try:
        rows, seconds = ask.post(definition, inputs, REQUEST_TIMEOUT)
    except RuntimeError as error:
        print("FAILED", variant, kick["name"], turn, str(error)[:300], flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(rows[0], seconds=round(seconds, 1)), indent=1))
    truth = kick["truth"]["contact_frame"]
    print(variant, kick["name"], turn, rows[0]["frame"], "label", truth, round(seconds, 1), "s",
          flush=True)


def run_kick(variants: list[str], kick: Case, turns: int, picture_set: str) -> None:
    """All runs of one kick. The variants take turns, so that a slow hour hits all of them alike."""
    inputs = workflow_inputs(kick, picture_set)
    folder = OUT / picture_set
    for turn in range(turns):
        for variant in variants:
            ask_variant(folder, variant, kick, turn, inputs)


def main() -> None:
    """Do what the command line asks for."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variants", type=lambda text: text.split(","))
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--kicks", type=lambda text: text.split(","), default=[])
    parser.add_argument("--pictures", choices=PICTURE_SETS, default="chain")
    options = parser.parse_args()
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        jobs = [pool.submit(run_kick, options.variants, kick, options.turns, options.pictures)
                for kick in strong_kicks(options.kicks)]
        for job in jobs:
            job.result()
    print(ask.count["requests"], "requests")


if __name__ == "__main__":
    main()
