"""Print the README's tables from the stored results, a row for each clip.

    pipeline/workflow/.venv/bin/python -B experiments/camera/camera_from_body/tables.py

A value is the middle one of the clip's views. "-" means there is nothing to measure.
"""
import json
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from stored import CLIPS, OUT, given_views

WAYS = ["contact", "up to contact", "window", "window and ball"]
CLOSE_DIRECTION = 5.0       # degrees
KEEP_LIMITS = (2.0, 4.0)    # % of his height: a label is kept if the check is within this
GROSS_ERROR = 10.0          # % of his height: a joint further off is plainly wrong
NOTICEABLE = 0.1            # % of his height: smaller changes in a witness count as none
WORST_BODY = 15.0           # %; a body that misses a witness by more is not the kicker's

Row = dict[str, Any]
Column = Callable[[list[Row]], str]


def main() -> None:
    """Print every table."""
    held_out = json.loads((OUT / "held_out.json").read_text())
    circularity = json.loads((OUT / "circularity.json").read_text())
    labels = json.loads((OUT / "labels.json").read_text())
    refused = json.loads((OUT / "refused.json").read_text())
    print_counts(held_out)
    for is_pair in (False, True):
        for way in WAYS:
            print_cameras(held_out, way, is_pair)
    for is_pair in (False, True):
        print_returned([row for row in circularity["returned"] if row["is_pair"] == is_pair])
    print_witnessed(circularity["witnessed"])
    print_labels(labels["joints"])
    print_against_sureness(labels)
    print_joints(labels["joints"])
    print_moved(labels["moved"])
    print_refused(refused)


# ---------------------------------------------------------------- printing

def print_table(title: str, rows: list[Row], columns: dict[str, Column], key: str = "clip",
                names: Iterable[str] = CLIPS) -> None:
    """A markdown table: a line for each name of `key`, then one for all."""
    print(f"\n### {title}\n")
    print("| " + " | ".join([key, *columns]) + " |")
    print("|" + "---|" * (len(columns) + 1))
    for name in names:
        own = [row for row in rows if row[key] == name]
        print_line(name, own, columns)
    print_line("**all**", rows, columns)


def print_line(name: str, rows: list[Row], columns: dict[str, Column]) -> None:
    """One line of a table."""
    cells = [column(rows) if rows else "-" for column in columns.values()]
    print("| " + " | ".join([name, *cells]) + " |")


def middle(field: str, digits: int = 1) -> Column:
    """A column with the middle value of a field."""
    def cell(rows: list[Row]) -> str:
        """The middle of what is known."""
        known = [row[field] for row in rows if row.get(field) is not None]
        return f"{np.median(known):.{digits}f}" if known else "-"
    return cell


def spread(field: str, digits: int = 1) -> Column:
    """A column with the smallest and largest value of a field."""
    def cell(rows: list[Row]) -> str:
        """Smallest to largest."""
        return f"{min(row[field] for row in rows):.{digits}f} to " \
               f"{max(row[field] for row in rows):.{digits}f}"
    return cell


def count(passes: Callable[[Row], bool]) -> Column:
    """A column that counts the rows that pass."""
    def cell(rows: list[Row]) -> str:
        """How many pass."""
        return str(sum(passes(row) for row in rows))
    return cell


def share_of(passes: Callable[[Row], bool]) -> Column:
    """A column with the share of the rows that pass."""
    def cell(rows: list[Row]) -> str:
        """The share, in whole percent."""
        return f"{100 * np.mean([passes(row) for row in rows]):.0f}%"
    return cell


def number(rows: list[Row]) -> str:
    """How many rows there are."""
    return str(len(rows))


# ---------------------------------------------------------------- the tables

def print_counts(held_out: list[Row]) -> None:
    """How many views could be held out."""
    one_each = [row for row in held_out if row["way"] in ("window", "none")]
    columns: dict[str, Column] = {
        "solved views": views_of_clip,
        "held out": count(lambda row: not row["is_pair"]),
        "with a body": count(lambda row: not row["is_pair"] and row["way"] != "none"),
        "and a usable truth": count(lambda row: not row["is_pair"]
                                     and bool(row.get("truth_usable"))),
        "pairs tried": count(lambda row: row["is_pair"]),
        "pairs with a body": count(lambda row: row["is_pair"] and row["way"] != "none"),
        "and a usable truth ": count(lambda row: row["is_pair"] and bool(row.get("truth_usable")))}
    print_table("Views", one_each, columns)


def views_of_clip(rows: list[Row]) -> str:
    """The solved views of the clips in these rows."""
    return str(sum(len(given_views(clip)) for clip in {row["clip"] for row in rows}))


def print_cameras(held_out: list[Row], way: str, is_pair: bool) -> None:
    """The solved cameras against the true ones, for one way of fitting."""
    rows = [row for row in held_out if row["way"] == way and row["is_pair"] == is_pair
            and row.get("truth_usable") and not row.get("failed")]
    columns = {"fits": number, "place, m": middle("position_metres", 0),
               "direction, deg": middle("direction_degrees"), "within 5 deg": count(is_close),
               "distance, times the true": spread("distance_ratio"),
               "zoom, %": spread("zoom_percent", 0), "his joints, %": middle("joint_miss"),
               "same, true camera": middle("true_miss"), "pitch points, %": middle("pitch_miss", 0),
               "pitch points, px": middle("pitch_pixels", 0), "ball, %": middle("ball_miss", 0),
               "ball, true camera": middle("true_ball_miss", 0)}
    body = "every pair of views" if is_pair else "all other views"
    print_table(f"Fitted: {way}; body from {body}", rows, columns)


def is_close(row: Row) -> bool:
    """Whether the solved camera looks from nearly the right direction."""
    return row["direction_degrees"] <= CLOSE_DIRECTION


def print_returned(rows: list[Row]) -> None:
    """How far the body moves when a view comes back."""
    rows = [row for row in rows if row["truth_usable"]]
    columns = {"views": number, "kept by the motion step": count(is_recovered_used),
               "without / true": middle("without_to_true"),
               "without / solved": middle("without_to_recovered"),
               "solved / true": middle("recovered_to_true")}
    for joint in ("right_wrist", "left_knee", "right_ankle"):
        columns[f"wrong {joint}, true"] = middle(f"{joint}_true")
        columns[f"wrong {joint}, solved"] = middle(f"{joint}_recovered")
    print_table("The view put back, cm", rows, columns)


def is_recovered_used(row: Row) -> bool:
    """Whether the motion step kept the view with the solved camera."""
    return row["recovered_used"]


def print_witnessed(rows: list[Row]) -> None:
    """Bodies judged by a view that none of them has seen."""
    fields = ("without", "with_true", "with_recovered")
    rows = [row for row in rows if None not in [row[field] for field in fields]
            and row["without"] <= WORST_BODY]
    columns = {"tests": number, **{field.replace("_", " "): middle(field) for field in fields},
               "true: better": count(changed("with_true", -1)),
               "true: worse": count(changed("with_true", 1)),
               "solved: better": count(changed("with_recovered", -1)),
               "solved: worse": count(changed("with_recovered", 1))}
    print_table("Judged by a view not used, %", rows, columns)


def changed(field: str, sign: int) -> Callable[[Row], bool]:
    """Whether a body's miss changed noticeably, down (sign -1) or up (1), from `without`."""
    def passes(row: Row) -> bool:
        """Whether this row did."""
        return sign * (row[field] - row["without"]) > NOTICEABLE
    return passes


def print_labels(rows: list[Row]) -> None:
    """The check on ViTPose's joints, with both limits."""
    columns: dict[str, Column] = {"joints": number, "check": middle("check"),
                                  "truth": middle("truth"), "rank correlation": correlation}
    for limit in KEEP_LIMITS:
        columns[f"kept at {limit:.0f}%"] = share_of(within(limit))
        columns[f"kept are off ({limit:.0f}%)"] = middle_truth(limit, True)
        columns[f"rejected are off ({limit:.0f}%)"] = middle_truth(limit, False)
    print_table("The check on ViTPose's joints, %", rows, columns)


def print_against_sureness(labels: Row) -> None:
    """The check against ViTPose's own sureness, each keeping the same number of joints."""
    print("\n### The check or ViTPose's sureness, the same number kept\n")
    print("| truth from | kept | off, check | over 10% | off, sureness | over 10% |")
    print("|---|---|---|---|---|---|")
    for source, title in (("joints", "the same body"), ("independent", "other views")):
        check, truth, sureness = [np.array([row[field] for row in labels[source]])
                                  for field in ("check", "truth", "sureness")]
        kept = int((check <= KEEP_LIMITS[1]).sum())
        by_check, by_sureness = truth[np.argsort(check)[:kept]], truth[np.argsort(-sureness)[:kept]]
        cells = [f"{np.median(chosen):.1f} | {100 * np.mean(chosen > GROSS_ERROR):.0f}%"
                 for chosen in (by_check, by_sureness)]
        print(f"| {title} | {kept} | " + " | ".join(cells) + " |")


def correlation(rows: list[Row]) -> str:
    """How well the check ranks the joints by their truth."""
    return f"{spearmanr([row['check'] for row in rows], [row['truth'] for row in rows])[0]:.2f}"


def within(limit: float) -> Callable[[Row], bool]:
    """Whether the check is within a limit."""
    def passes(row: Row) -> bool:
        """Whether this joint is kept."""
        return row["check"] <= limit
    return passes


def middle_truth(limit: float, kept: bool) -> Column:
    """A column with the middle truth of the kept, or of the rejected joints."""
    def cell(rows: list[Row]) -> str:
        """The middle truth of the chosen joints."""
        chosen = [row for row in rows if within(limit)(row) == kept]
        return middle("truth")(chosen)
    return cell


def print_joints(rows: list[Row]) -> None:
    """Which joints fail the check."""
    named = [{**row, "part": row["joint"].split("_")[-1]} for row in rows]
    sided = [{**row, "part": "hidden side" if row["hidden_side"] else "near side"}
             for row in rows if row["joint"] != "nose"]
    columns = {"joints": number, "check": middle("check"), "truth": middle("truth"),
               "fail at 4%": share_of(lambda row: row["check"] > KEEP_LIMITS[1])}
    parts = ["nose", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe"]
    print_table("Which joints fail", named, columns, "part", parts)
    print_table("Near and hidden side", sided, columns, "part", ["near side", "hidden side"])


def print_moved(rows: list[Row]) -> None:
    """How much of a known error shows."""
    columns = {"tries": number, "share of the move left": middle("share_left", 2),
               "fail at 4% before": share_of(lambda row: row["before"] > KEEP_LIMITS[1]),
               "after": share_of(lambda row: row["after"] > KEEP_LIMITS[1])}
    print_table("A joint moved by 10%", rows, columns, "way", sorted({row["way"] for row in rows}))


def print_refused(rows: list[Row]) -> None:
    """The refused shots."""
    judged = [{**row, "changes": [test["with"] - test["without"] for test in row["witnessed"]
                                  if test["with"] is not None and test["without"] <= WORST_BODY]}
              for row in rows if "witnessed" in row]
    unjudged = [{**row, "changes": []} for row in rows if "witnessed" not in row]
    columns: dict[str, Column] = {
        "refused": number, "with a body and joints": count(lambda row: "fit_miss" in row),
        "8 pictures or more": count(lambda row: row.get("pictures", 0) >= 8),
        "direction accepted": count(lambda row: row.get("accepted", False)),
        "and a possible place": count(lambda row: row.get("accepted", False)
                                      and not row["odd_place"]),
        "tests by solved views": tests, "better": better, "worse": worse}
    print_table("The refused shots", judged + unjudged, columns)


def all_changes(rows: list[Row]) -> np.ndarray:
    """What adding the refused shots did to every witness, % of his height."""
    return np.array([change for row in rows for change in row["changes"]])


def tests(rows: list[Row]) -> str:
    """How many witnesses were asked."""
    return str(len(all_changes(rows)))


def better(rows: list[Row]) -> str:
    """How many witnesses the added view brought nearer."""
    return str(int((all_changes(rows) < -NOTICEABLE).sum()))


def worse(rows: list[Row]) -> str:
    """How many witnesses it moved away."""
    return str(int((all_changes(rows) > NOTICEABLE).sum()))


if __name__ == "__main__":
    main()
