"""Rebuilds, from the files of a stored run of the chain, what every Workflow answered in it.

Only record.py uses this. The stored runs keep no full answers, so they are put together again from
events.jsonl, the traces and motion.json. Pictures become a few letters, and only the people at
contact are kept in the numbers of a view: the runner passes both on without looking inside.
"""
import json
from pathlib import Path
from typing import Any

# Decoded JSON of a stored run; its shape differs from event to event.
Json = dict[str, Any]

STORED_RUNS = {
    "debruyne": "pipeline/workflows_run/out/run1/debruyne",
    # Serie A, where the motion and the ball were both refused.
    "seriea_failing": "app/explorer/runs/20261228-120005-ebd9dc/out",
}
# What `note` in run.py adds to an answer before it writes the event.
ADDED_TO_EVENTS = ("t", "step", "shot", "where", "workflow", "parts", "seconds", "pose",
                   "pose_name", "finder", "motion_pose", "toe_note", "looked_further_out")
LOOKS_FOR_THE_BALL = 45     # more than run.py's MOST_PICTURES (40), so that it needs two requests


def _events(folder: Path) -> list[Json]:
    """Every event of the run, in the order it was written."""
    return [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]


def _answer_part(event: Json) -> Json:
    """The event without what the runner added to the answer."""
    return {key: value for key, value in event.items() if key not in ADDED_TO_EVENTS}


def _by_shot(events: list[Json], step: str) -> dict[str, Json]:
    """The events of one step, by shot number written as text (as JSON will have it)."""
    return {str(event["shot"]): event for event in events if event["step"] == step}


def _contacts(folder: Path, events: list[Json]) -> dict[str, Json]:
    """Rough and exact contact of each picked shot, with the kicker's box from the trace files."""
    contacts = {}
    for shot, event in _by_shot(events, "contact").items():
        trace_file = folder / ("trace_%s.json" % shot)
        box = json.loads(trace_file.read_text())["box"][0] if trace_file.exists() else None
        contacts[shot] = {"coarse": event["coarse"], "frame": event["frame"], "box": box,
                          "confidence": event["confidence"], "why": event["why"]}
    return contacts


def _joints(event: Json) -> Json:
    """The people and the ball in one contact picture, as two answers give them."""
    person = {name: event[name] for name in ("xy", "conf", "score", "turn")}
    toes = [event["left_toe"] or [None, None], event["right_toe"] or [None, None]]
    return {"people": [person] if event["xy"] else [], "toes": toes,
            "toe_conf": event["toe_conf"], "note": event["toe_note"],
            "ball": event["ball_in_picture"]}


def _view_numbers(stored_view: Json) -> Json:
    """One view in numbers with the people of the contact picture only."""
    return dict(stored_view, people={"0": stored_view["people"].get("0", [])[:1]})


def story(data_root: Path, name: str) -> Json:
    """All answers of one stored run, by step and shot."""
    folder = data_root / STORED_RUNS[name]
    events, results = _events(folder), json.loads((folder / "motion.json").read_text())
    cuts = next(event for event in events if event["step"] == "cuts")
    picks = [event for event in events if event["step"] == "pick"]
    cameras = _by_shot(events, "camera")
    joints = _by_shot(events, "joints")
    return {
        "cuts": {"shots": cuts["shots"], "frames": cuts["frames_read"], "fps": cuts["fps"]},
        "picks": [dict(_answer_part(event), shot=event["shot"]) for event in picks],
        "contacts": _contacts(folder, events),
        "cameras": {shot: _answer_part(event) for shot, event in cameras.items()},
        "joints": {shot: _joints(event) for shot, event in joints.items()},
        "numbers": {str(view["shot"]): _view_numbers(view) for view in results["given"]},
        "motion": results["motion"], "body": results["body"], "ball": results["ball"],
        "scene": json.loads((folder / "scene.json").read_text()),
        "ball_looks": LOOKS_FOR_THE_BALL,
    }
