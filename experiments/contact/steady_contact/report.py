"""The scores and the steadiness of the variants, from the answers in out/. Asks nobody.

    pipeline/workflow/.venv/bin/python -B experiments/contact/steady_contact/report.py VARIANT [--pictures lower_quality]
        a line for each kick, then a line for each clip
    ... report.py --compare chain,vote [--pictures lower_quality]
        a line for each variant

"Right" is within 2 frames of the hand label. A kick is "steady" when all its runs gave a frame and
those frames lie within 2 frames of each other, whether they are right or not.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(ROOT / "experiments/contact/evals/contact"),
                str(ROOT / "pipeline/workflows_hosted/contact_decision_sheet")]
from contact_report import NEAR_FRAMES, FrameIndex, print_table_line  # noqa: E402
from definition_builder import JsonObject  # noqa: E402
from eval_cases import CASES_FILE, Case  # noqa: E402
from steady_blocks import agreement, read_answer  # noqa: E402

TURNS = 3
# Two answers whose boxes overlap less than this on average are taken to be about different players
SAME_PLAYER_OVERLAP = 0.3
NEAR_TILES = 1               # tiles of the first sheet that still count as the same answer
# Model calls of a variant for one kick, the rough contact before it not counted
MODEL_CALLS = {"chain": 3, "temperature_0": 3, "vote": 9, "three_chains": 9}


class KickRuns(NamedTuple):
    """All runs of a variant on one kick."""

    kick: Case
    answers: list[JsonObject]

    @property
    def frames(self) -> list[FrameIndex | None]:
        """The contact frame of each run."""
        return [answer["frame"] for answer in self.answers]

    @property
    def errors(self) -> list[int | None]:
        """How many frames each run is off, later than the hand label being positive."""
        truth = self.kick["truth"]["contact_frame"]
        return [None if frame is None else frame - truth for frame in self.frames]

    @property
    def right(self) -> int:
        """How many runs are right."""
        return sum(error is not None and abs(error) <= NEAR_FRAMES for error in self.errors)

    @property
    def is_steady(self) -> bool:
        """Whether all runs gave a frame and those lie close together."""
        given = [frame for frame in self.frames if frame is not None]
        return len(given) == len(self.frames) and max(given) - min(given) <= NEAR_FRAMES


def read_runs(folder: Path, variant: str) -> list[KickRuns]:
    """The stored runs of a variant on every kick with a strong label."""
    kicks = [case for case in json.loads(CASES_FILE.read_text()) if case["label"] == "strong"]
    runs = []
    for kick in kicks:
        paths = [folder / variant / ("%s_%d.json" % (kick["name"], turn)) for turn in range(TURNS)]
        answers = [json.loads(path.read_text()) for path in paths if path.is_file()]
        if answers:
            runs.append(KickRuns(kick, answers))
    return runs


def first_sheet_tiles(answers: list[JsonObject]) -> list[int | None]:
    """The tile each run named on the first sheet."""
    return [read_answer(answer["first_sheet"]).get("contact_tile") for answer in answers]


def tiles_differ(tiles: list[int | None]) -> bool:
    """Whether the runs named clearly different tiles, or only some of them named one."""
    named = [tile for tile in tiles if tile is not None]
    if len(named) < len(tiles):
        return bool(named)
    return max(named) - min(named) > NEAR_TILES


def where_they_part(runs: KickRuns) -> str:
    """The first question at which the runs of an unsteady kick give different answers."""
    if runs.is_steady:
        return ""
    if "boxes" not in runs.answers[0]:
        return "not kept"
    boxes = [read_answer(answer["boxes"]).get("boxes") or [] for answer in runs.answers]
    if min(agreement(boxes[0], others) for others in boxes) < SAME_PLAYER_OVERLAP:
        return "kicker box"
    return "first sheet" if tiles_differ(first_sheet_tiles(runs.answers)) else "last look"


def print_kicks(all_runs: list[KickRuns]) -> None:
    """A table with a line for each kick."""
    print("| kick | label | frames | off by | steady | right | parts at |")
    print("|---|---|---|---|---|---|---|")
    for runs in sorted(all_runs, key=lambda one: (one.kick["clip"], one.kick["shot"])):
        frames = ", ".join("none" if frame is None else str(frame) for frame in runs.frames)
        errors = ", ".join("-" if error is None else "%+d" % error for error in runs.errors)
        print_table_line(runs.kick["name"], [
            str(runs.kick["truth"]["contact_frame"]), frames, errors,
            "yes" if runs.is_steady else "NO", "%d/%d" % (runs.right, len(runs.frames)),
            where_they_part(runs)])


def score_cells(group: list[KickRuns]) -> list[str]:
    """For some kicks: how many were right in 3, 2, 1 and 0 runs, steady ones, and right runs."""
    by_right = [sum(runs.right == count for runs in group) for count in (3, 2, 1, 0)]
    steady = sum(runs.is_steady for runs in group)
    right_runs = sum(runs.right for runs in group)
    all_runs = sum(len(runs.frames) for runs in group)
    return [*map(str, by_right), "%d/%d" % (steady, len(group)), "%d/%d" % (right_runs, all_runs)]


SCORE_TITLES = "3 of 3 right | 2 of 3 | 1 of 3 | never | steady kicks | right runs"


def print_clips(all_runs: list[KickRuns]) -> None:
    """A table with a line for each clip and one for all."""
    print("\n| clip | %s |\n|%s" % (SCORE_TITLES, "---|" * 7))
    for clip in dict.fromkeys(runs.kick["clip_name"] for runs in all_runs):
        print_table_line(clip, score_cells(
            [runs for runs in all_runs if runs.kick["clip_name"] == clip]))
    print_table_line("all", score_cells(all_runs))


def print_variants(folder: Path, variants: list[str]) -> None:
    """A table with a line for each variant, its model calls and its time."""
    print("| variant | %s | model calls | middle time, 9 in 10 under |\n|%s"
          % (SCORE_TITLES, "---|" * 9))
    for variant in variants:
        all_runs = read_runs(folder, variant)
        seconds = sorted(answer["seconds"] for runs in all_runs for answer in runs.answers)
        slow = seconds[int(0.9 * (len(seconds) - 1))]
        time_cell = "%.0f s, %.0f s" % (statistics.median(seconds), slow)
        print_table_line(
            variant, [*score_cells(all_runs), str(MODEL_CALLS[variant]), time_cell])


def main() -> None:
    """Print what the command line asks for."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", nargs="?", default="chain")
    parser.add_argument("--compare", type=lambda text: text.split(","))
    parser.add_argument("--pictures", default="chain", help="a folder of out/")
    options = parser.parse_args()
    folder = HERE / "out" / options.pictures
    if options.compare:
        print_variants(folder, options.compare)
        return
    all_runs = read_runs(folder, options.variant)
    print_kicks(all_runs)
    print_clips(all_runs)


if __name__ == "__main__":
    main()
