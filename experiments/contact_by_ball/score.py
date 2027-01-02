"""Scores the contact frames read off ball and boot against the model's and the eval's. Free.

    pipeline/workflow/.venv/bin/python -I -B experiments/contact_by_ball/score.py --project FOLDER \\
        --truth FOLDER [--clip NAME] [--clips FILE] [--out FOLDER] [--second FOLDER] [--results FOLDER]

--truth: a folder with the contact eval's truth files. --clip: only this clip, by its name or the name
of its truth file. --second: looks of a second pass over the same shots. Writes results.json,
results.md and reference/CLIP.json into --results: the folder of this file, or with --clip the one
of --out.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pipeline/workflows_run")]
from contact_by_ball import Contact, contact_from_looks  # noqa: E402
from stored_shots import Shot, read_run  # noqa: E402

Row = dict[str, Any]  # one shot

NEAR = 2  # frames: as the contact eval counts a right frame
OTHER_STARTS = (-0.4, -0.2, 0.2, 0.4)  # seconds by which the rough frame is moved, as a check
TIGHT_INTERVAL = 6  # frames, for the reference intervals
REFERENCE_NOTE = ("Read off the ball's and the boot's motion by contact_by_ball.py. Not truth: a "
                  "second, independent reading. Which kick is meant came from the stored run.")


def truth_of(truth: list[Row] | None, shot: Shot) -> Row | None:
    """The eval's entry for the shot that covers most of this one."""
    for entry in truth or []:
        shared = min(entry["end"], shot.last) - max(entry["start"], shot.first)
        if shared > (shot.last - shot.first) / 2:
            return entry
    return None


def score_shot(clip: Row, shot: Shot, entry: Row | None, folders: list[Path],
               frames_per_second: float) -> Row:
    """One row: every frame that was given for this shot."""
    row: Row = dict(
        clip=clip["name"], shot=shot.number, model=shot.by_model,
        truth=entry and entry["scoring_contact"],
        shows_kick=entry and (None if entry.get("unsure") else entry["shows_scoring_kick"]),
        frame=None, first=None, last=None, verdict="not found",
        why="no box of the kicker" if shot.rough is None or shot.kicker_box is None
        else "not looked at")
    for folder in folders:
        file = folder / "looks" / ("%s_%d_%d.json" % (clip["truth"], shot.number, shot.rough))
        if not file.exists():
            continue
        looks = json.loads(file.read_text())
        if folder is folders[0]:
            first_looks = looks
        contact = contact_from_looks(looks, frames_per_second, shot.rough)
        if folder is not folders[0]:
            row.update(again=contact.frame, again_verdict=contact.verdict,
                       again_same_detections=looks == first_looks)
            continue
        row.update(frame=contact.frame, first=contact.first, last=contact.last,
                   verdict=contact.verdict, why=contact.why, **numbers_of(contact))
        row["other_starts"] = [
            contact_from_looks(looks, frames_per_second,
                               shot.rough + round(seconds * frames_per_second)).frame
            for seconds in OTHER_STARTS]
    return row


def numbers_of(contact: Contact) -> Row:
    """What speaks for the chosen change, in short."""
    if not contact.changes:
        return {}
    change = contact.changes[0]
    return dict(foot=contact.foot, distance=round(change.distance, 2),
                speed_change=round(change.speed_change, 2), clearness=round(change.clearness, 1),
                ball_width=round(contact.evidence.ball_width, 1),
                candidates=[round(each.moment) for each in contact.changes])


def off(row: Row, name: str) -> int | None:
    """Frames outside the eval's contact: 0 from its first to its last frame, negative before it."""
    if row[name] is None or row["truth"] is None:
        return None
    first, last = row["truth"]
    return min(row[name] - first, 0) + max(row[name] - last, 0)


def right(rows: list[Row], name: str) -> str:
    """How many frames are right, of the shots whose contact the eval knows."""
    known = [row for row in rows if row["truth"] is not None]
    good = sum(row[name] is not None and abs(off(row, name)) <= NEAR for row in known)
    return "%d of %d" % (good, len(known)) if known else "-"


def table_row(name: str, rows: list[Row]) -> str:
    """One line of the table: a clip, or the total."""
    by_verdict = {verdict: [row for row in rows if row["verdict"] == verdict]
                  for verdict in ("found", "uncertain", "not found")}
    found, unsure = by_verdict["found"], by_verdict["uncertain"]
    apart = [abs(row["frame"] - row["model"]) for row in found if row["model"] is not None]
    cells = [name, len(rows), *map(len, by_verdict.values()),
             right(found, "frame"), right(found, "model"),
             right(unsure, "frame"), right(unsure, "model"), right(rows, "model"),
             "%g" % median(apart) if apart else "-"]
    return "| " + " | ".join(map(str, cells)) + " |"


HEAD = ("| clip | picked shots | found | uncertain | not found | found: right | the model on those "
        "| uncertain: right | the model on those | the model on all | typical frames from the model "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|")


def shot_table(rows: list[Row]) -> str:
    """Every shot."""
    lines = ["| clip | shot (page) | model | ball and boot | interval | eval | model off | ball and "
             "boot off | verdict | why |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        interval = "-" if row["first"] is None else "%d to %d" % (row["first"], row["last"])
        known = ("%d to %d" % tuple(row["truth"]) if row["truth"]
                 else "no kick" if row["shows_kick"] is False else "-")
        cells = [row["clip"], row["shot"] + 1, row["model"], row["frame"], interval, known,
                 off(row, "model"), off(row, "frame"), row["verdict"], row["why"]]
        lines.append("| " + " | ".join("-" if cell is None else str(cell) for cell in cells) + " |")
    return "\n".join(lines)


def clip_table(clips: list[Row], rows: list[Row]) -> str:
    """One line a clip, the total, and the clips apart that the limits were not set on."""
    lines = [HEAD] + [table_row(clip["name"], [row for row in rows if row["clip"] == clip["name"]])
                      for clip in clips]
    lines.append(table_row("**all**", rows))
    for name, used in (("used for setting limits", True), ("not used for setting limits", False)):
        names = [clip["name"] for clip in clips if clip.get("used_for_limits", False) is used]
        if names:
            lines.append(table_row("**%d clips %s**" % (len(names), name),
                                   [row for row in rows if row["clip"] in names]))
    return "\n".join(lines)


def steadiness(rows: list[Row]) -> str:
    """Whether another start, or looking a second time, gives another frame."""
    found = [row for row in rows if row["verdict"] == "found"]
    moved = [row for row in found
             if any(other != row["frame"] for other in row["other_starts"])]
    text = ("The rough frame moved by 0.2 and 0.4 s both ways: the frame stays the same in %d of %d "
            "found shots." % (len(found) - len(moved), len(found)))
    twice = [row for row in found if row.get("again") is not None]
    if twice:
        apart = [abs(row["again"] - row["frame"]) for row in twice]
        text += (" Looked at a second time: the same frame in %d of %d found shots, at most %d apart, "
                 "with identical detections in %d. Identical detections show that nothing is random, not "
                 "how the frame would change with others." % (
                     apart.count(0), len(apart), max(apart),
                     sum(row["again_same_detections"] for row in twice)))
    return text


def reference(clip: Row, video: str, rows: list[Row]) -> Row:
    """The intervals of the shots where both signs are clear and agree."""
    shots = [dict(shot=row["shot"], first=row["first"], last=row["last"], frame=row["frame"])
             for row in rows if row["verdict"] == "found"
             and row["last"] - row["first"] <= TIGHT_INTERVAL]
    differs = [row["shot"] for row in rows if row["verdict"] == "found"
               and row["truth"] is not None and abs(off(row, "frame")) > NEAR]
    return dict(title=clip["name"], video=video, run=clip["run"], note=REFERENCE_NOTE,
                eval_says_otherwise=differs,
                picked_shots=len(rows), shots_given=len(shots),
                left_out=[row["shot"] for row in rows
                          if row["shot"] not in {shot["shot"] for shot in shots}], shots=shots)


def main() -> None:
    """All clips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--clip")
    parser.add_argument("--clips", type=Path, default=HERE / "clips.json")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--second", type=Path)
    parser.add_argument("--results", type=Path)
    chosen = parser.parse_args()
    if not chosen.truth.is_dir():
        parser.error("no folder %s" % chosen.truth)
    clips = [clip for clip in json.loads(chosen.clips.read_text())
             if chosen.clip in (None, clip["name"], clip["truth"])]
    if not clips:
        parser.error("no clip %s in %s" % (chosen.clip, chosen.clips))
    results = chosen.results or (chosen.out if chosen.clip else HERE)
    folders = [chosen.out] + ([chosen.second] if chosen.second else [])
    everything: list[Row] = []
    references: dict[str, Row] = {}
    for clip in clips:
        video, frames_per_second, shots = read_run(
            chosen.project / "app/explorer/runs" / clip["run"])
        file = chosen.truth / (clip["truth"] + ".json")
        truth = json.loads(file.read_text())["shots"] if file.exists() else None
        rows = [score_shot(clip, shot, truth_of(truth, shot), folders, frames_per_second)
                for shot in shots]
        references[clip["truth"]] = reference(clip, video, rows)
        everything += rows
    missing = sum(row["why"] == "not looked at" for row in everything)
    if missing:
        parser.error("no kept detections for %d of %d shots in %s: look.py makes them" % (
            missing, len(everything), chosen.out / "looks"))
    (results / "reference").mkdir(parents=True, exist_ok=True)
    for name, intervals in references.items():
        (results / "reference" / (name + ".json")).write_text(
            json.dumps(intervals, indent=1, ensure_ascii=False) + "\n")
    (results / "results.json").write_text(
        json.dumps(everything, indent=1, ensure_ascii=False) + "\n")
    (results / "results.md").write_text("\n\n".join([
        "# The contact frame from ball and boot, against the model's",
        "Made by `score.py`. Frames count in each view's own pictures. \"Typical\" is the median. "
        "The eval's frames were marked by eye, by an AI. \"Right\" is within %d frames of them." % NEAR,
        clip_table(clips, everything), steadiness(everything), "## Every picked shot",
        shot_table(everything)]) + "\n")
    print(clip_table(clips, everything), steadiness(everything), "Written to %s" % results, sep="\n")


if __name__ == "__main__":
    main()
