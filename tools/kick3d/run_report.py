"""What a run made, one row a step: done or refused and why, from how many views, in how many seconds and
paid requests.

No limit is set here. Every verdict ("good", "rough", "refused") is the one the run itself gave, and every
check comes with the limit that the code which made it wrote beside it.
"""
from collections.abc import Callable
from typing import Any

from run_folder import (Event, RunFolder, WholeMove, last_event, last_event_of_each_shot, shots_without_kick,
                        used_shots)

Row = dict[str, Any]  # step, state, verdict, says, why, and what else a step has to tell

DONE, REFUSED, UNFINISHED, MISSING = "done", "refused", "unfinished", "not in this run"
# the events behind each row, in the order of the steps
EVENTS = {
    "cuts": ("cuts",), "sheets": ("sheet",), "pick": ("pick",), "contact": ("rough_contact", "contact"),
    "camera": ("camera",), "joints": ("joints",), "body": ("body3d",), "motion": ("body3d_seq",),
    "fitted body": ("body3d_solved", "body_solver_failed"), "ball": ("ball",), "scene": ("scene",),
}
# the Workflows behind each row: every one in STEPS of pipeline/workflows_run/run.py (a test holds them together)
WORKFLOWS = {
    "cuts": ("video-to-shots", "video-to-pieces", "kick3d-piece-cuts", "kick3d-join-cuts"),
    "sheets": ("sheet-frames", "kick3d-sheets"),
    "pick": ("kick3d-pick",),
    "contact": ("kick3d-contact", "contact-frames", "kick3d-contact-exact"),
    "camera": ("contact-to-camera",),
    "joints": ("kick3d-picture", "contact-toes", "contact-joints"),
    "body": ("kick3d-body",),
    "motion": ("follow-camera", "kicker-crops", "kick3d-motion-joints", "kicker-joints", "view-to-numbers",
               "kick3d-motion-further"),
    "fitted body": ("body-solver", "kick3d-body-solver"),
    "ball": ("ball-crops", "kick3d-ball-looks", "kick3d-ball", "kick3d-ball-streaks"),
    "scene": ("kick3d-combine",),
}
HOSTED = "workflow, hosted"  # as pipeline/workflows_run/run.py writes it
LETTERS_OF_REASON = 230
WIDTHS = (12, 15, 8, 5)  # letters of the columns of the text


def make_row(step: str, state: str, says: str, **more: Any) -> Row:
    """A row with every field that all rows have."""
    return {"step": step, "state": state, "verdict": None, "says": says, "why": [], **more}


def missing_row(step: str, says: str = "") -> Row:
    """The row of a step that left nothing."""
    return make_row(step, MISSING, says)


def as_reasons(why: Any) -> list[str]:
    """`why` of an event: a list, one text, or nothing."""
    return [str(reason) for reason in (why if isinstance(why, list) else [why]) if reason]


def in_words(shots: list[int]) -> str:
    """The numbers of shots."""
    return ", ".join(map(str, shots)) or "none"


# ---- the steps of a run
def row_of_cuts(run: RunFolder) -> Row:
    """How many shots the video has."""
    event = last_event(run.events, "cuts")
    if not event:
        return missing_row("cuts")
    says = "%d shots" % len(event.get("shots") or [])
    if event.get("frames_read") and event.get("fps"):
        says += " in %d frames, %g a second" % (event["frames_read"], event["fps"])
    return make_row("cuts", UNFINISHED if event.get("partial") else DONE, says, shots=event.get("shots"))


def row_of_sheets(run: RunFolder) -> Row:
    """Of how many shots a sheet was drawn."""
    sheets = last_event_of_each_shot(run.events, "sheet")
    if not sheets and last_event(run.events, "pick"):  # the pick is made from them
        return make_row("sheets", DONE, "drawn for the pick; this run wrote no event about them")
    return make_row("sheets", DONE, "%d shots drawn" % len(sheets)) if sheets else missing_row("sheets")


def row_of_pick(run: RunFolder) -> Row:
    """Which shots show the kick."""
    events = last_event_of_each_shot(run.events, "pick")
    if not events:
        return missing_row("pick")
    picked = [shot for shot, event in events.items() if event.get("picked")]
    return make_row("pick", DONE if picked else REFUSED,
                    "%d of %d shots show the kick: %s" % (len(picked), len(events), in_words(picked)),
                    shots=[{key: event.get(key) for key in ("shot", "picked", "kind", "description")}
                           for event in events.values()])


def events_of_kick_shots(run: RunFolder, step: str) -> dict[int, Event]:
    """The last event of a step for every shot that shows the kick."""
    left_out = shots_without_kick(run.events)
    return {shot: event for shot, event in last_event_of_each_shot(run.events, step).items()
            if shot not in left_out}


def row_of_shots(run: RunFolder, step: str, is_found: Callable[[Event], bool], found_what: str,
                 fields: tuple[str, ...]) -> Row:
    """The row of a step that has an answer for every shot with the kick."""
    events = events_of_kick_shots(run, step)
    if not events:
        return missing_row(step)
    found = [shot for shot, event in events.items() if is_found(event)]
    why = ["shot %d: %s" % (shot, "; ".join(as_reasons(event.get("why"))) or "no reason given")
           for shot, event in events.items() if shot not in found]
    return make_row(step, DONE if found else REFUSED,
                    "%d of %d shots %s: %s" % (len(found), len(events), found_what, in_words(found)),
                    why=why, views=len(found),
                    shots=[{"shot": shot, "found": shot in found,
                            **{key: event[key] for key in fields if key in event}}
                           for shot, event in events.items()])


def row_of_contact(run: RunFolder) -> Row:
    """In which shots the frame was found in which the foot meets the ball."""
    return row_of_shots(run, "contact", lambda event: event.get("frame") is not None,
                        "have a contact frame", ("frame", "confidence", "method", "ball", "why"))


def row_of_camera(run: RunFolder) -> Row:
    """Which cameras were solved. The score is how well a camera explains the picture, 0 to 1; whether
    it is accepted is decided by the limits in pipeline/live/cam/judge.py, not by the score alone."""
    row = row_of_shots(run, "camera", lambda event: bool(event.get("accepted")), "have a camera",
                       ("frame", "method", "score", "markings_on_paint", "why"))
    scores = ["%d: %.2f" % (shot["shot"], shot["score"]) for shot in row.get("shots", ())
              if shot["found"] and shot.get("score") is not None]
    if scores:
        row["says"] += " (score, 0 to 1, of shot %s)" % ", ".join(scores)
    return row


def row_of_joints(run: RunFolder) -> Row:
    """In which shots the kicker's joints were found at contact."""
    def has_joints(event: Event) -> bool:
        return bool(event.get("xy") or event.get("frames"))

    row = row_of_shots(run, "joints", has_joints, "have the kicker's joints",
                       ("frame", "pose", "pose_name", "score", "pose_note", "toe_note", "why"))
    models = sorted({shot["pose_name"] for shot in row.get("shots", ()) if shot.get("pose_name")})
    if models:
        row["says"] += ", by " + " and ".join(models)
    return row


def failed_checks(event: Event) -> list[dict[str, Any]]:
    """The checks that an event failed, each with its value and the limit its code has."""
    return [{"check": name, "value": check.get("value"), "limit": check.get("limit")}
            for name, check in (event.get("checks") or {}).items() if check.get("ok") is False]


def row_of_verdict(run: RunFolder, step: str, event_name: str, says: Callable[[Event], str]) -> Row:
    """The row of a step that gives a verdict on what it made."""
    event = last_event(run.events, event_name)
    if not event:
        return missing_row(step)
    verdict = event.get("verdict")
    row = make_row(step, REFUSED if verdict == REFUSED else DONE, says(event), verdict=verdict,
                   why=as_reasons(event.get("why")), failed_checks=failed_checks(event))
    if event.get("provisional"):
        row.update(state=UNFINISHED, says="only an early one, from shots %s; %s" % (
            in_words(event.get("from_shots") or []), row["says"]))
    return row


def say_body(event: Event) -> str:
    """From which views the body at contact was made."""
    shots = used_shots(event)
    if not event.get("joints") and not event.get("xyz"):
        return "no 3D body at contact"
    return "3D body at contact from %d views (shots %s)" % (len(shots), in_words(shots))


def say_motion(event: Event) -> str:
    """How long the motion is and from which views."""
    shots, times = used_shots(event), event.get("times") or []
    if not times:
        return "no motion"
    says = "from %.2f to %.2f s around contact, %d views (shots %s)" % (
        times[0], times[-1], len(shots), in_words(shots))
    if event.get("peak_foot_speed") is not None:
        says += ", kicking foot %.1f m/s" % event["peak_foot_speed"]
    return says


def say_ball(event: Event) -> str:
    """Where the ball was found, and its speed with what the code says about showing it."""
    contact, launch = event.get("contact"), event.get("launch")
    parts = ["at contact in %d views" % contact["n_views"] if contact and "n_views" in contact
             else "not found at contact"]
    if launch and launch.get("speed_ms") is not None:
        parts.append("leaves at %.1f m/s%s" % (
            launch["speed_ms"], "" if launch.get("use") else ", a speed the code says not to show"))
    if event.get("track"):
        parts.append("seen in flight at %d instants" % len(event["track"]))
    return ", ".join(parts)


def row_of_body(run: RunFolder) -> Row:
    """The one 3D body at contact."""
    row = row_of_verdict(run, "body", "body3d", say_body)
    return dict(row, views=len(used_shots(last_event(run.events, "body3d"))))


def row_of_motion(run: RunFolder) -> Row:
    """The body through the kick."""
    row = row_of_verdict(run, "motion", "body3d_seq", say_motion)
    return dict(row, views=len(used_shots(last_event(run.events, "body3d_seq"))))


def is_left_over(run: RunFolder, event_name: str, made_from: str) -> bool:
    """Whether a result is of the run that this one was made from: `rerun` keeps the old events of the steps
    it does not repeat, and then there is no newer result than the one it should have been made from."""
    result, source = last_event(run.events, event_name), last_event(run.events, made_from)
    return bool(result and (source is None or result.get("t", 0) < source.get("t", 0)))


def row_of_fitted_body(run: RunFolder) -> Row:
    """The body with limbs of fixed length that is fitted to the motion."""
    if is_left_over(run, "body3d_solved", "body3d_seq"):
        return missing_row("fitted body", "there is only that of the run this one was made from")
    failed = last_event(run.events, "body_solver_failed")
    if failed and not last_event(run.events, "body3d_solved"):
        return make_row("fitted body", REFUSED, "the motion stays as it is", why=as_reasons(failed.get("why")))
    return row_of_verdict(run, "fitted body", "body3d_solved",
                          lambda event: "limbs of fixed length, %d instants" % len(event.get("times") or []))


def row_of_ball(run: RunFolder) -> Row:
    """The ball at contact and just after it."""
    return row_of_verdict(run, "ball", "ball", say_ball)


def row_of_scene(run: RunFolder) -> Row:
    """What the scene of the kick has in it."""
    if not run.scene and is_left_over(run, "scene", "body3d"):
        return missing_row("scene", "there is only that of the run this one was made from")
    scene = run.scene or (last_event(run.events, "scene") or {}).get("scene") or {}
    if not scene:
        return missing_row("scene")
    return make_row("scene", DONE, "%s, %d ball points, %d cameras" % (
        ", ".join(str(player.get("role")) for player in scene.get("players") or []) or "no player",
        len(ball_points(scene)), len((scene.get("cameras") or {}).get("at_shot") or [])))


# ---- the whole move
def ball_points(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """The ball of a scene: a list in the chain's own, {"points"} in the whole move's."""
    ball = scene.get("ball") or []
    return (ball.get("points") or []) if isinstance(ball, dict) else ball


def end_of_whole_move(whole_move: WholeMove) -> dict[str, Any]:
    """Its summary, or if that is not there its last event, which has the same fields."""
    return (whole_move.summary or last_event(whole_move.events, "whole_done")
            or last_event(whole_move.events, "whole_refused") or {})


def coverage_of_ball(scene: dict[str, Any]) -> dict[str, Any] | None:
    """For how much of the move the ball is known in 3D, or None if the scene does not say."""
    quality, points = (scene.get("quality") or {}).get("ball") or {}, ball_points(scene)
    if not points or not quality.get("instants"):
        return None
    return {"instants": quality["instants"], "measured": quality.get("measured", 0),
            "fitted": quality.get("fitted", 0), "from": points[0]["t"], "to": points[-1]["t"]}


def rows_of_whole_move(whole_move: WholeMove | None) -> list[Row]:
    """A row for every part of the whole move, or one that says that there is none."""
    if whole_move is None:
        return [missing_row("whole move")]
    end = end_of_whole_move(whole_move)
    if not end:
        return [make_row("whole move", UNFINISHED, "it has no verdict: it was stopped or is still going")]
    verdict = end.get("verdict")
    rows = [make_row("whole move", REFUSED if verdict == REFUSED else DONE, "all its parts together",
                     verdict=verdict, why=as_reasons(end.get("stopped")) or as_reasons(end.get("reasons")),
                     seconds=end.get("seconds"), paid_requests=end.get("paid"))]
    parts = dict(end.get("parts") or {}, **({"goalkeeper": end["goalkeeper"]} if end.get("goalkeeper") else {}))
    for name, part in parts.items():
        given = part.get("verdict")
        row = make_row("- " + name, {REFUSED: REFUSED, "none": MISSING}.get(given, DONE), "", verdict=given,
                       why=as_reasons(part.get("why")))
        coverage = coverage_of_ball(whole_move.scene) if name == "ball" else None
        if coverage:
            row.update(coverage=coverage, says="in 3D at %d of %d instants from %.2f to %.2f s: %d measured, %d fitted"
                       % (coverage["measured"] + coverage["fitted"], coverage["instants"], coverage["from"],
                          coverage["to"], coverage["measured"], coverage["fitted"]))
        rows.append(row)
    return rows


# ---- time and money
def add_times(rows: list[Row], run: RunFolder) -> None:
    """Puts seconds and requests into the rows, or only when a step ended if the requests are not known.

    The steps of a run overlap, so the seconds of the rows do not add up to those of the run.
    """
    for row in rows:
        mine = [request for request in run.requests if request.get("workflow") in WORKFLOWS[row["step"]]]
        if mine:
            started = min(request["start"] for request in mine)
            ended = max(request["start"] + request["seconds"] for request in mine)
            row.update(started=round(started, 1), ended=round(ended, 1), seconds=round(ended - started, 1),
                       paid_requests=sum(request.get("where") == HOSTED for request in mine),
                       failed_requests=sum(bool(request.get("error")) for request in mine))
            if row["state"] == MISSING:
                row.update(state=UNFINISHED, says="it was worked on, but has no event of its own")
        else:
            times = [event["t"] for event in run.events
                     if event.get("step") in EVENTS[row["step"]] and "t" in event]
            row.update({"ended": max(times)} if times else {})


def outcome_of_run(run: RunFolder) -> dict[str, Any]:
    """How the run as a whole ended."""
    done = last_event(run.events, "done")
    if not run.events:
        return {"state": MISSING, "says": "the events of the run are not in this folder"}
    if not done:
        return {"state": UNFINISHED, "says": "it has no end: it was stopped or is still going"}
    refused = done.get("refused") or []
    seconds = done.get("seconds", run.timing.get("seconds"))
    if done.get("error"):
        state, says = "broke off", str(done["error"])
    elif refused:
        state, says = REFUSED, "it came to its end without: " + ", ".join(refused)
    else:
        state, says = DONE, "it came to its end"
    return {"state": state, "says": says, "seconds": seconds}


def total_of_requests(run: RunFolder) -> dict[str, Any]:
    """The paid requests of the run: those it wrote down itself, else the count in its last event."""
    hosted = [request for request in run.requests if request.get("where") == HOSTED]
    done = last_event(run.events, "done") or {}
    return {"paid_requests": len(hosted) if run.requests else None,
            # the key helper's count, which has the calls of every program that ran at the same time
            "calls_counted_by_key_helper": done.get("calls"), "cost_usd": done.get("cost_usd")}


def make_report(run: RunFolder) -> dict[str, Any]:
    """The whole report, as `report --json` prints it."""
    makers = (row_of_cuts, row_of_sheets, row_of_pick, row_of_contact, row_of_camera, row_of_joints,
              row_of_body, row_of_motion, row_of_fitted_body, row_of_ball, row_of_scene)
    rows = [make(run) for make in makers]
    add_times(rows, run)
    settings = last_event(run.events, "settings") or {}
    return {"run": run.folder.name, "folder": str(run.folder),
            "outcome": dict(outcome_of_run(run), **total_of_requests(run)),
            "settings": {key: value for key, value in settings.items() if key not in ("t", "step")},
            "rows": rows + rows_of_whole_move(run.whole_move), "unreadable": run.unreadable}


# ---- as text
def shorten(text: str) -> str:
    """A reason in one line of readable length. The middle goes: the check is at its front, the limit at its end."""
    text, half = " ".join(text.split()), LETTERS_OF_REASON // 2
    return text if len(text) <= LETTERS_OF_REASON else text[:half] + " ... " + text[-half:]


def line_of_row(row: Row) -> str:
    """One row of the table."""
    state = row["verdict"] if row["verdict"] in ("good", "rough") and row["state"] == DONE else row["state"]
    seconds, paid = row.get("seconds"), row.get("paid_requests")
    cells = (row["step"], state, "" if seconds is None else "%.1f" % seconds, "" if paid is None else str(paid))
    return "  ".join(cell.ljust(width) for cell, width in zip(cells, WIDTHS)) + "  " + row["says"]


def as_text(report: dict[str, Any]) -> str:
    """The report for a person, or an agent that only wants to read it."""
    outcome = report["outcome"]
    lines = ["Run %s: %s, %s" % (report["run"], outcome["state"], shorten(outcome["says"]))]
    facts = []
    if outcome.get("seconds") is not None:
        facts.append("%.1f seconds" % outcome["seconds"])
    if outcome["paid_requests"] is not None:
        facts.append("%d paid requests" % outcome["paid_requests"])
    elif outcome["calls_counted_by_key_helper"] is not None:
        facts.append("%s model calls" % outcome["calls_counted_by_key_helper"])
    if facts:
        lines.append("The run took " + ", ".join(facts) + ". Steps overlap: their seconds do not add up.")
    lines += ["", "  ".join(name.ljust(width) for name, width in zip(
        ("step", "result", "seconds", "paid"), WIDTHS)) + "  what came out"]
    for row in report["rows"]:
        lines.append(line_of_row(row).rstrip())
        lines += ["    why: " + shorten(reason) for reason in row["why"]]
    if report["unreadable"]:
        lines += ["", "Could not be read: " + ", ".join(report["unreadable"])]
    return "\n".join(lines + [
        "", "Verdicts say how well the views agree, not how right the 3D is: no true 3D is known.",
        "Look at the pictures too: `kick3d.py pictures` with the same folder."])
