"""Print the tables of README.md from the stored scores, and draw one pair's similarity.

From the project root, after score_pairs.py:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/tables.py

Writes similarity_against_offset.png next to this file (no footage in it).
"""
from collections.abc import Callable, Iterable

import matplotlib
import numpy as np
from numpy.typing import NDArray

import alignment
import kicks
from score_pairs import (CLOSE_ERRORS, NARROW, NO_KICK, OTHER_CLIP, SAME_KICK, SEARCHED_SPEED,
                         STORED_SPEED, WIDE, PairScore, film_rates, load_scores, shows_contact)
from timelines import MOTION, NARROW_TIMELINES, WIDE_TIMELINES

matplotlib.use("Agg")               # no window: the plot only goes to a file
import matplotlib.pyplot as plt  # noqa: E402

# The same recording shown twice, found by eye and by near-equal contact pictures. Lining these up
# says nothing about different cameras, so they are kept out of all tables but their own.
SAME_RECORDING = [("seriea_2", "seriea_8"), ("seriea_3", "seriea_6")]

FAR_OFF = 10                        # frames; chosen by hand for the list of failures
DISAGREES = 3                       # frames; a contact further than this from the others is doubted
FEWEST_OTHERS = 3                   # shots that must have a say before one is doubted
SUREST_PART = 0.25                  # of the pairs, by similarity
POSE = "pose"

PLOT_FILE = kicks.HERE / "similarity_against_offset.png"
PLOTTED_PAIR = ("yamal_1", "yamal_4")   # the live shot and its first wide replay
LINE_COLOURS = {MOTION: "#0b6bcb", POSE: "#c2410c"}

DESCRIPTIONS = {NARROW: list(NARROW_TIMELINES), WIDE: list(WIDE_TIMELINES)}
Group = tuple[str, list[PairScore]]     # a table row's name and its pairs


def main() -> None:
    """Print every table in the order of the README."""
    scores = [score for score in load_scores()
              if (score.first, score.second) not in SAME_RECORDING]
    for stretch in (NARROW, WIDE):
        print_lining_up(scores, stretch)
        print_same_moment(scores, stretch)
    print_far_off(scores)
    print_double_check(scores)
    print_same_recording(load_scores())
    draw_similarity()


# ---- B: lining up in time
def print_lining_up(scores: list[PairScore], stretch: str) -> None:
    """A row for each clip, then totals: hits, middle error, and chance."""
    print(f"\n### {stretch}: within 2 / within 5 frames / middle error in frames (seconds)\n")
    print_row(["pairs", "number", *DESCRIPTIONS[stretch], "chance"])
    print_row(["---"] * (len(DESCRIPTIONS[stretch]) + 3))
    placed = [score for score in scores
              if score.stretch == stretch and score.error_frames is not None]
    for name, members in lining_up_groups(placed):
        by_description = [[score for score in members if score.description == description]
                          for description in DESCRIPTIONS[stretch]]
        cells = [hits_and_error(group) for group in by_description]
        print_row([name, str(len(by_description[0])), *cells, chance(by_description[0])])


def lining_up_groups(scores: list[PairScore]) -> list[Group]:
    """The rows of the table: clips first, then what is wanted over all of them."""
    stored = [score for score in scores if score.speed_choice == STORED_SPEED]
    same_kick = [score for score in stored if score.relation == SAME_KICK]
    checked = [score for score in same_kick if score.both_checked]
    known = [score for score in checked if has_speed(score.first) and has_speed(score.second)]
    searched = [score for score in scores
                if score.speed_choice == SEARCHED_SPEED and score.both_checked]
    surest = [score for description in DESCRIPTIONS[scores[0].stretch]
              for score in surest_part(checked, description)]
    return [
        *[(f"{clip} ({truth_of(clip)})", of_clip(same_kick, clip)) for clip in kicks.clips.NAME],
        ("**all checked by hand**", checked),
        ("all, run's frames", [score for score in same_kick if not score.both_checked]),
        ("checked, both speeds stored", known),
        ("checked, speed searched", searched),
        ("checked, most similar quarter", surest),
        ("control: other clips", [score for score in stored if score.relation == OTHER_CLIP]),
    ]


def truth_of(clip: str) -> str:
    """Where the contact frames of a clip come from."""
    is_checked = any(shot.checked_contact is not None for shot in kicks.shots_of_clip(clip))
    return "checked" if is_checked else "run's"


def of_clip(scores: list[PairScore], clip: str) -> list[PairScore]:
    """The pairs whose first shot is of this clip."""
    return [score for score in scores if clip_of(score.first) == clip]


def clip_of(shot_name: str) -> str:
    """The clip in a shot's name."""
    return shot_name.rsplit("_", 1)[0]


def shot_named(name: str) -> kicks.Shot:
    """The shot with this name."""
    return next(shot for shot in kicks.all_shots() if shot.name == name)


def has_speed(shot_name: str) -> bool:
    """Whether the run measured how fast this shot plays."""
    return shot_named(shot_name).speed is not None


def surest_part(scores: list[PairScore], description: str) -> list[PairScore]:
    """The pairs that a description finds most similar."""
    ranked = sorted((score for score in scores if score.description == description),
                    key=similarity_of, reverse=True)
    return ranked[:round(SUREST_PART * len(ranked))]


def similarity_of(score: PairScore) -> float:
    """What pairs are ranked by."""
    return score.similarity


def hits_and_error(scores: list[PairScore]) -> str:
    """The cell of one description."""
    if not scores:
        return "-"
    errors = np.abs([score.error_frames for score in scores])
    seconds = np.abs([score.error_seconds for score in scores])
    hits = [str(int((errors <= limit).sum())) for limit in CLOSE_ERRORS]
    return " / ".join([*hits, f"{np.median(errors):.0f} ({np.median(seconds):.2f})"])


def chance(scores: list[PairScore]) -> str:
    """What picking any allowed offset at random gives on average, in the form of a cell."""
    if not scores:
        return "-"
    hits = [f"{sum(score.chance_within[str(limit)] for score in scores):.0f}"
            for limit in CLOSE_ERRORS]
    middle = np.median([score.chance_middle_error for score in scores])
    return " / ".join([*hits, f"{middle:.0f}"])


# ---- A: the same moment or not
def print_same_moment(scores: list[PairScore], stretch: str) -> None:
    """How often a same-kick pair is more similar than another pair, for each clip."""
    print(f"\n### {stretch}: same kick more similar than ...\n")
    stored = [score for score in scores
              if score.stretch == stretch and score.speed_choice == STORED_SPEED]
    relations = [OTHER_CLIP, NO_KICK] if stretch == WIDE else [OTHER_CLIP]
    print_row(["clip", *[f"{description}: {relation}" for relation in relations
                         for description in DESCRIPTIONS[stretch]]])
    print_row(["---"] * (len(relations) * len(DESCRIPTIONS[stretch]) + 1))
    for clip in [*kicks.clips.NAME, None]:
        cells = [
            separation([score for score in stored if score.description == description
                        and clip in (None, clip_of(score.first), clip_of(score.second))], relation)
            for relation in relations for description in DESCRIPTIONS[stretch]
        ]
        print_row([clip or "**all**", *cells])


def separation(scores: list[PairScore], relation: str) -> str:
    """The area under the curve: the share of (same kick, other) pairs of pairs ranked rightly.

    0.5 is no better than a coin. Equal similarities count half.
    """
    same = similarities(score for score in scores if score.relation == SAME_KICK)
    other = similarities(score for score in scores if score.relation == relation)
    if not len(same) or not len(other):
        return "-"
    differences = same[:, None] - other[None]
    return f"{((differences > 0).mean() + (differences == 0).mean() / 2):.2f}"


def similarities(scores: Iterable[PairScore]) -> NDArray[np.float64]:
    """The similarities of these pairs."""
    return np.array([score.similarity for score in scores])


# ---- C: where it fails
def print_far_off(scores: list[PairScore]) -> None:
    """Hits by the two kinds of view, then every hand-checked pair that is far off."""
    checked = checked_narrow_pairs(scores)
    errors: dict[tuple[str, str], dict[str, float]] = {}
    for score in checked:
        errors.setdefault((score.first, score.second), {})[score.description] = score.error_frames
    print_hits_by_view(errors)
    print(f"\n### pairs more than {FAR_OFF} frames off with motion or pose\n")
    print_row(["pair", "views", "motion", "pose"])
    print_row(["---"] * 4)
    for (first, second), error in errors.items():
        if max(abs(error[MOTION]), abs(error[POSE])) > FAR_OFF:
            print_row([f"{first}, {second}", views_of(first, second),
                       f"{error[MOTION]:+.0f}", f"{error[POSE]:+.0f}"])


def checked_narrow_pairs(scores: list[PairScore]) -> list[PairScore]:
    """The hand-checked same-kick pairs of the narrow stretch, at the stored speeds."""
    return [score for score in scores if score.stretch == NARROW and score.both_checked
            and score.relation == SAME_KICK and score.speed_choice == STORED_SPEED
            and score.error_frames is not None]


def print_hits_by_view(errors: dict[tuple[str, str], dict[str, float]]) -> None:
    """How many pairs of each combination of views are within the smallest limit."""
    print("\n### hits by view\n")
    print_row(["views", "pairs", "motion within 2", "pose within 2"])
    print_row(["---"] * 4)
    for views in sorted({views_of(*pair) for pair in errors}):
        members = [error for pair, error in errors.items() if views_of(*pair) == views]
        hits = [str(sum(abs(error[description]) <= CLOSE_ERRORS[0] for error in members))
                for description in (MOTION, POSE)]
        print_row([views, str(len(members)), *hits])


def views_of(first: str, second: str) -> str:
    """Both views in words, in alphabetical order."""
    return " + ".join(sorted(kicks.view_words(shot_named(name)) for name in (first, second)))


# ---- the run's own contact frames, and the matches as a check on them
def print_double_check(scores: list[PairScore]) -> None:
    """How good the run's contacts are themselves, then which shots the matches would doubt."""
    checked = checked_narrow_pairs(scores)
    pairs = [score for score in checked if score.description == POSE]
    errors = np.abs([error_of_run(score) for score in pairs])
    hits = [int((errors <= limit).sum()) for limit in CLOSE_ERRORS]
    print(f"\n### the run's own contacts line up {hits} of {len(pairs)} pairs, "
          f"middle error {np.median(errors):.0f}\n")
    print_row(["description", "wrong contacts doubted", "right contacts doubted"])
    print_row(["---"] * 3)
    for description in DESCRIPTIONS[NARROW]:
        doubts = doubted_by_others(
            [score for score in checked if score.description == description])
        counts = [f"{sum(group)} of {len(group)}" for group in (
            [doubts[name] for name in doubts if is_run_wrong(name)],
            [doubts[name] for name in doubts if not is_run_wrong(name)])]
        print_row([description, *counts])


def rate_of(score: PairScore) -> float:
    """Frames of the second film for one of the first."""
    return film_rates(shot_named(score.first), shot_named(score.second), STORED_SPEED)[0]


def run_lateness(shot_name: str) -> int:
    """How many frames the run's contact is after the hand-checked one."""
    shot = shot_named(shot_name)
    return shot.run_contact - shot.checked_contact


def is_run_wrong(shot_name: str) -> bool:
    """Whether the run's contact is further off than a hit may be."""
    return abs(run_lateness(shot_name)) > CLOSE_ERRORS[0]


def error_of_run(score: PairScore) -> float:
    """The error, in frames of the second film, if the run's two contacts are laid together."""
    return run_lateness(score.second) - rate_of(score) * run_lateness(score.first)


def doubted_by_others(scores: list[PairScore]) -> dict[str, bool]:
    """{shot: whether the middle word of the other shots is far from the run's contact}."""
    words: dict[str, list[float]] = {}
    for score in scores:
        # Where the match puts the second contact if the first is believed, less the run's own.
        disagreement = score.error_frames - error_of_run(score)
        words.setdefault(score.second, []).append(disagreement)
        words.setdefault(score.first, []).append(-disagreement / rate_of(score))
    return {name: bool(abs(np.median(said)) > DISAGREES)
            for name, said in words.items() if len(said) >= FEWEST_OTHERS}


def print_same_recording(scores: list[PairScore]) -> None:
    """The two pairs that were left out, as a check that the method works at all."""
    print("\n### the same recording shown twice: error in frames\n")
    for score in scores:
        if (score.first, score.second) in SAME_RECORDING and score.speed_choice == STORED_SPEED:
            print(score.stretch, score.description, score.first, score.second,
                  f"{score.error_frames:+.1f}", f"similarity {score.similarity:.2f}")


def print_row(cells: list[str]) -> None:
    """One row of a markdown table."""
    print("| " + " | ".join(cells) + " |")


# ---- the plot
def draw_similarity() -> None:
    """One pair's similarity at every offset, with the offset the contact frames give."""
    figure, axes = plt.subplots(figsize=(8, 4))
    for description, colour in LINE_COLOURS.items():
        draw_line(axes, NARROW_TIMELINES[description], description, colour)
    axes.axvline(0, color="#444", linestyle="--", label="where the hand-checked contacts meet")
    axes.set_xlabel("frames too early (-) or too late (+)")
    axes.set_ylabel("similarity")
    axes.set_title("Lamine Yamal: the live shot slid along its first wide replay")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(PLOT_FILE, dpi=150)


def draw_line(axes: plt.Axes, make: Callable, name: str, colour: str) -> None:
    """One description's line; the dot is the offset it would choose."""
    first, second = [make(shot_named(shot_name)) for shot_name in PLOTTED_PAIR]
    assert shows_contact(first) and shows_contact(second)
    rates = film_rates(first.shot, second.shot, STORED_SPEED)
    matches = alignment.all_matches(first.rows, second.rows, rates)
    true_row = second.shot.contact - second.first_frame
    row_in_first = first.shot.contact - first.first_frame
    errors = [match.position_of(row_in_first) - true_row for match in matches]
    values = [match.similarity for match in matches]
    axes.plot(errors, values, color=colour, linewidth=2, label=name)
    axes.plot(errors[int(np.argmax(values))], max(values), "o", color=colour, markersize=8)


if __name__ == "__main__":
    main()
