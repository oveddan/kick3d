"""Makes the tables from results/*.jsonl: tables.md, and per_view.jsonl with one row a clip, view and method.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/tables.py
"""
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CLIPS = ["Serie A", "Lamine Yamal", "nQh0", "Pulisic", "Bellingham", "De Bruyne", "Ronaldo", "Vinícius"]
A, FOOT, B, BOTH, GRASS = "A physics, drag", "A physics, drag, from the foot", "B size", "A and B together", "yardstick: on the grass"
MPH = 2.23694


def read(name: str) -> list[dict]:
    path = RESULTS / name
    return [json.loads(line) for line in open(path)] if path.exists() else []


def middle_and_nine(rows: list[dict], field: str) -> str:
    sizes = [abs(row[field]) for row in rows]
    return "%.0f / %.0f" % (np.median(sizes), np.percentile(sizes, 90)) if sizes else "-"


def middle(values, form="%.1f") -> str:
    values = [value for value in values if value is not None]
    return form % np.median(values) if values else "-"


def table(heads: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [heads, ["---"] * len(heads), *rows]) + "\n"


HEADS = ["answered", "instants", "distance", "along the view", "across it", "height", "speed off, m/s (mph)", "direction off, deg"]


def cells(stretches: list[dict], pictures: list[dict]) -> list:
    speeds = [abs(row["speed_ms"] - row["reference_ms"]) for row in stretches if "speed_ms" in row]
    speed = "%.1f (%.0f)" % (np.median(speeds), MPH * np.median(speeds)) if speeds else "-"
    return ["%d of %d" % (sum(row["answered"] for row in stretches), len(stretches)), len(pictures), *[middle_and_nine(pictures, field) for field in ("off_cm", "along_cm", "across_cm", "height_cm")],
            speed, middle([row.get("direction_off_deg") for row in stretches], "%.0f")]


def summary(stretches, pictures, wanted, keep, only_answered=False) -> list[list]:
    rows = []
    for method in wanted:
        some = [row for row in stretches if row["method"] == method and keep(row)]
        seen = [row for row in pictures if row["method"] == method and keep(row) and (row["answered"] or not only_answered)]
        if some:
            counted = cells([row for row in some if row["answered"] or not only_answered], seen)
            rows.append([method, "%d of %d" % (sum(row["answered"] for row in some), len(some)), *counted[1:]])
    return rows


def reference_error(pictures: list[dict]) -> list[list]:
    places = defaultdict(dict)
    for row in pictures:
        if row["kind"] == "long" and row["views"] >= 3:
            places[row["clip"], row["shot"], row["frame"]][row["source"]] = np.array(row["reference"])
    off = defaultdict(list)
    for (clip, _, _), of_source in places.items():
        for one, other in combinations(sorted(of_source), 2):
            step = of_source[one] - of_source[other]
            off[clip, one, other].append(dict(off_cm=100 * float(np.linalg.norm(step)), height_cm=100 * float(step[2])))
    return [[clip, one, other, len(rows), middle_and_nine(rows, "off_cm"), middle_and_nine(rows, "height_cm")] for (clip, one, other), rows in off.items()]


def instants(runs: list[dict], pictures: list[dict]) -> list[list]:
    rows = []
    for clip in CLIPS:
        live = [row for row in runs if row["kind"] == "live" and row["clip"] == clip]
        counted = {key: {(row["source"], row["t"]) for row in pictures if row["clip"] == clip and row["kind"] == "long" and (row["views"] >= 3) == key} for key in (True, False)}
        rows.append([clip, len(live), max((row["instants_by_3"] or 0 for row in live), default=0), max((row["instants_by_2"] or 0 for row in live), default=0),
                     len(counted[True]), len(counted[False])])
    return rows


def held_back(runs: list[dict], stretches: list[dict]) -> list[list]:
    rows = []
    for run in runs:
        if run["kind"] != "live" or "only 2 views" not in (run["why_not"] or ""):
            continue
        said = []
        for method in (A, FOOT, B):
            some = sorted((row for row in stretches if row["source"] == run["run"] and row["method"] == method), key=lambda row: row["shot"])
            said.append("; ".join("shot %d: %s" % (row["shot"], "-" if "speed_ms" not in row else "%.0f (%.0f)%s" % (
                row["speed_ms"], MPH * row["speed_ms"], "" if row["answered"] else " declined")) for row in some))
        rows.append([run["clip"], run["run"], "%.1f (%.0f)" % (run["speed_ms"], MPH * run["speed_ms"]), *said])
    return rows


def main() -> None:
    stretches, pictures = read("stretches.jsonl"), read("pictures.jsonl")
    model, model_pictures = read("model_stretches.jsonl"), read("model_pictures.jsonl")
    runs, control, touches = read("runs.jsonl"), read("control.jsonl"), read("touches_one_view.jsonl")
    every = [A.replace(", drag", ", no drag"), A, FOOT, B, BOTH, "A and B, from the foot", GRASS]
    parts = ["All distances in cm, middle / 9 in 10. \"Answered\" is how many views the method did not decline.\n"]

    def add(title, heads, rows):
        parts.append("## %s\n\n%s" % (title, table(heads, rows)))
    several = {"long": ("long tracks", lambda row: row["kind"] == "long"), "live": ("live runs, the 0.2 s after the shot", lambda row: row["kind"] == "live")}
    add("Instants with an answer to compare with", ["clip", "live runs stored", "most instants by 3+ views in a live run", "most by 2", "long tracks, instants by 3+", "by 2"], instants(runs, pictures))
    add("The several-view answer's own error: the same frame in two separate tracks", ["clip", "one", "other", "pictures", "distance", "height"], reference_error(pictures))
    for kind, (name, of_kind) in several.items():
        for rolling_ball, words in ((False, "ball in the air"), (True, "ball on the grass")):
            for only_answered in (True, False):
                rows = summary(stretches, pictures, every, lambda row: of_kind(row) and row["rolling"] == rolling_ball and row["views"] >= 3, only_answered)
                if rows:
                    add("Summary, %s, %s, %s" % (name, words, "answers it stands by" if only_answered else "every fit, also the declined"), ["method", *HEADS], rows)
    for method in (A, B, FOOT):
        rows = []
        for clip in CLIPS:
            for kind in ("long", "live"):
                some = summary(stretches, pictures, [method], lambda row: row["clip"] == clip and row["kind"] == kind and not row["rolling"] and row["views"] >= 3)
                if some:
                    rows.append([clip, kind, *some[0][1:]])
        add("%s, ball in the air, 3+ views, one row a clip (every fit)" % method, ["clip", "runs", *HEADS], rows)
    rows = []
    for clip in CLIPS:
        for method in (A, FOOT, B):
            some = summary(stretches, pictures, [method], lambda row: row["clip"] == clip and row["kind"] == "live" and row["views"] == 2)
            if some:
                rows.append([clip, *some[0]])
    add("Only two views: distance from the two-view answer, live runs (every fit)", ["clip", "method", *HEADS], rows)
    rows = []
    for low, high in ((0.12, 0.35), (0.35, 0.6), (0.6, 0.9), (0.9, 9)):
        of_length = lambda row: low <= row["seconds"] < high and not row["rolling"] and row["views"] >= 3 and row["kind"] == "long"
        keys = {(row["source"], row["shot"], row["start"]) for row in stretches if of_length(row)}
        made_up = [row["made_up_off_cm"] for row in control if low <= row["seconds"] < high]
        for method in (A, B):
            rows.append(["%.2f to %.2f s" % (low, high) if high < 9 else "over 0.9 s", method, len(keys), middle_and_nine([row for row in pictures if row["method"] == method and (row["source"], row["shot"], row["start"]) in keys], "off_cm"),
                         middle(made_up, "%.0f") if method == A else "-"])
    add("By length of the flight (every fit)", ["flight", "method", "views", "distance", "same fit on made-up flights, plain gravity, 1 px noise"], rows)
    add("Touches and bounces seen from one view", ["clip", "in the several-view tracks, a view each", "found", "invented"],
        [[clip, *[sum(row[field] for row in touches if row["clip"] == clip) for field in ("touches", "found", "invented")]] for clip in CLIPS])
    if model:
        asked = {(row["clip"], row["source"], row["shot"], row["start"]) for row in model}
        frames = {(row["clip"], row["source"], row["shot"], row["start"], row["frame"]) for row in model_pictures}
        same = [row for row in stretches if (row["clip"], row["source"], row["shot"], row["start"]) in asked]
        same_pictures = [row for row in pictures if (row["clip"], row["source"], row["shot"], row["start"], row["frame"]) in frames]
        names = ["C model, plain", "C model, helped", A, B, GRASS]
        together, together_pictures = model + same, model_pictures + same_pictures
        for several_views in (True, False):
            rows = summary(together, together_pictures, names, lambda row: (row["views"] >= 3) == several_views)
            if rows:
                add("The model beside the others on the same frames, %s" % ("3+ views" if several_views else "two views only"), ["method", *HEADS], rows)
        add("The model, one row a clip", ["clip", "method", *HEADS], [[clip, *row] for clip in CLIPS for row in summary(model, model_pictures, names[:2], lambda row: row["clip"] == clip)])
        by_question = defaultdict(dict)
        for row in model_pictures:
            by_question[row["method"], row["clip"], row["shot"], row["frame"]][row["round"]] = np.array(row["place"])
        rows = []
        for name in names[:2]:
            steps = [both[1] - both[2] for (method, *_), both in by_question.items() if method == name and len(both) == 2]
            rows.append([name, len(steps), middle_and_nine([dict(off_cm=100 * float(np.linalg.norm(step))) for step in steps], "off_cm"), middle_and_nine([dict(off_cm=100 * float(step[2])) for step in steps], "off_cm")])
        add("The model asked twice: how far its two answers are apart", ["method", "places", "distance", "height"], rows)
    add("Runs held back because two views saw the ball at contact: launch speed, m/s (mph)", ["clip", "run", "two-view answer", A, FOOT, B], held_back(runs, stretches))
    (HERE / "tables.md").write_text("# Tables\n\nMade by `tables.py`.\n\n" + "\n".join(parts))

    everything, everything_pictures = stretches + model, pictures + model_pictures
    keys = sorted({(CLIPS.index(row["clip"]), row["kind"], row["shot"], row["rolling"], row["views"] >= 3, row["method"]) for row in everything})
    with open(RESULTS / "per_view.jsonl", "w") as file:
        for number, kind, shot, rolling_ball, enough, method in keys:
            keep = lambda row: (row["clip"], row["kind"], row["shot"], row["rolling"], row["views"] >= 3) == (CLIPS[number], kind, shot, rolling_ball, enough)
            row = summary(everything, everything_pictures, [method], keep)[0]
            file.write(json.dumps(dict(clip=CLIPS[number], kind=kind, shot=shot, ball="on the grass" if rolling_ball else "in the air", reference="3+ views" if enough else "2 views",
                                       method=method, **dict(zip(HEADS, row[1:]))), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
