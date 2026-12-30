"""Writes the fixtures of this folder from the stored runs, which are not in git. Asks nobody.

    pipeline/workflow/.venv/bin/python -B tests/workflow_fixtures/record.py

Where Roboflow's own answer was stored, that is the expected answer; `from` in each file says so.
Only what is marked "recorded here" is what the local engine said on 2026-12-28. Run it again only
after a block was changed on purpose, and look at the difference: it makes the tests agree with
whatever the blocks say now where nothing else is stored.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# `tests` is a package of the project's folder
sys.path.insert(0, str(HERE.parents[1]))
from tests.workflow_engine import (DE_BRUYNE_VIDEO, ROOT, WORKFLOWS_RUN, Json, kit,  # noqa: E402
                                   run_step, runner)

# feed.py is there, and it imports modules that kit.paths() makes importable
sys.path.append(str(ROOT / "pipeline/workflows_hosted/motion"))
kit.paths()
import feed  # noqa: E402
import numpy as np  # noqa: E402

RUN4 = WORKFLOWS_RUN / "out/run4"       # the seven clips of 2026-12-27
HOSTED_KICK = ROOT / "pipeline/workflows_hosted/motion/out/hosted/debruyne.json"
FAR_FROM_KICKER = 0.75                  # of the longer side of his box
FIRST_BODY_JOINT = 5                    # the five before it are of the head
PEOPLE_KEPT = 2                         # in each picture of the film's fixture

Views = list[dict[str, Json]]           # as the definitions take them


# ---- files
def write(name: str, **content: Json) -> None:
    """Write a fixture and say how large it is."""
    text = json.dumps(content, separators=(",", ":")) + "\n"
    (HERE / (name + ".json")).write_text(text)
    print(name, round(len(text) / 1000, 1), "kB")


def load(path: Path) -> Json:
    """The content of a JSON file."""
    return json.loads(path.read_text())


def load_events(clip: str) -> list[dict[str, Json]]:
    """What run 4 reported of a clip, in order."""
    lines = (RUN4 / clip / "events.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


# ---- one kick: the views, the motion, the ball and the body
def people_near(people: list[dict[str, Json]], box: list[float]) -> list[dict[str, Json]]:
    """Without the people far from the kicker's box: no rule ever picks them, and they are half of
    the file. box: [left, top, right, bottom] in pixels."""
    left, top, right, bottom = box
    centre = np.array([(left + right) / 2, (top + bottom) / 2])
    furthest = FAR_FROM_KICKER * max(right - left, bottom - top)
    near = []
    for person in people:
        middle = np.median(np.array(person["xy"])[FIRST_BODY_JOINT:], 0)
        if np.linalg.norm(middle - centre) < furthest:
            near.append(person)
    return near


def record_kick() -> None:
    """The fixtures debruyne_views, motion, ball and body."""
    hosted, given = load(HOSTED_KICK), feed.given("debruyne")
    views = feed.views(given, False)
    for view in views:
        seen = hosted["people"][str(view["shot"])]
        view["people"] = {offset: people_near(people, view["box"])
                          for offset, people in seen.items()}
    hosted["motion"].pop("seconds_in_block")
    write("debruyne_views",
          about="Four cameras of one kick, numbers only: cameras, clock, box, and the people our "
                "pose model saw in each picture",
          views=views, fps=given["fps"])
    answers_of = "Roboflow's answers of 2026-12-24"
    write("motion", **{"from": answers_of + " (pipeline/workflows_hosted/motion/out/hosted/debruyne.json)"},
          motion=hosted["motion"], body=hosted["body"], ball_looks=hosted["looks"])
    record_ball(hosted, views, given["fps"], answers_of)
    record_body(views, given["contact_views"])


def record_ball(hosted: dict[str, Json], views: Views, fps: float, answers_of: str) -> None:
    """The fixture ball. hosted: Roboflow's answers; answers_of: where they are from, in words."""
    before_streaks = run_step("kick3d-ball", views=views, motion=hosted["motion"],
                              body=hosted["body"], fps=fps, finds=hosted["finds"], streaks=[])
    write("ball", **{"from": answers_of + ", except flight and streak_looks: recorded here"},
          finds=hosted["finds"], streaks=hosted["streaks"],
          ball_without_streaks=hosted["ball_without_streaks"], ball=hosted["ball"],
          flight=before_streaks["flight"], streak_looks=before_streaks["streak_looks"])


def record_body(views: Views, contact_views: Views) -> None:
    """The fixture body: only the contact picture of each view. contact_views: with the cameras."""
    at_contact = [dict(shot=view["shot"], camera=contact["camera"], score=view["score"],
                       people=view["people"]["0"])
                  for view, contact in zip(views, contact_views)]
    write("body",
          **{"from": "recorded here; the same as Roboflow's body of 2026-12-24 (motion.json) but "
                     "for views/N/person, which counts in another list"},
          views=at_contact, body=run_step("kick3d-body", views=at_contact)["body"])


# ---- the scenes
def record_scenes() -> None:
    """The fixture combine: a motion; no motion but one body; nothing at all."""
    clips = {clip: scene_of(clip) for clip in ("debruyne", "ronaldo", "vinicius")}
    write("combine", **{"from": "Roboflow's answers, run4 of 2026-12-27"}, clips=clips)


def scene_of(clip: str) -> dict[str, Json]:
    """What kick3d-combine was given for a clip, and the scene it made."""
    motion, events = load(RUN4 / clip / "motion.json"), load_events(clip)
    views = [dict(shot=event["shot"], contact=event["frame"], camera=event["camera"])
             for event in events if event["step"] == "camera" and event["accepted"]]
    views.sort(key=lambda view: view["shot"])
    inputs = dict(motion=motion["motion"], body=motion["body"], ball=motion["ball"], views=views,
                  fps=events[0]["fps"])
    return dict(inputs=inputs, scene=load(RUN4 / clip / "scene.json"))


# ---- the steps that read the video
def record_film() -> None:
    """The fixture debruyne_film: what the steps that read the video say, no pictures."""
    events, video = load_events("debruyne"), str(DE_BRUYNE_VIDEO)
    cuts = events[0]
    camera = next(event for event in events if event["step"] == "camera" and event["shot"] == 0)
    numbers = numbers_of_first_view()
    view = dict(shot=0, contact=camera["frame"], range=cuts["shots"][0][:2],
                camera=camera["camera"], score=camera["score"], box=numbers["box"])
    found = {key: camera[key] for key in ("frame", "accepted", "camera", "score", "from_contact",
                                          "method", "choice")}
    pieces = run_step("video-to-pieces", path=video, most=runner.PIECE)["pieces"]
    piece_cuts = [run_step("kick3d-piece-cuts", piece=piece) for piece in pieces]
    write("debruyne_film",
          **{"from": "run4 of 2026-12-27; pieces, candidates and sheet: recorded here"},
          shots=cuts["shots"], fps=cuts["fps"], frames=cuts["frames_read"],
          pieces=[without_video(piece) for piece in pieces],
          candidates=[candidate for one in piece_cuts for candidate in one["candidates"]],
          sheet=sheet_of(video, cuts["shots"][0]), found=found,
          kicker_box=load(RUN4 / "debruyne/trace_0.json")["box"][0], view=view, numbers=numbers)


def numbers_of_first_view() -> dict[str, Json]:
    """The view of shot 0 as kick3d-motion-further was given it, without toes and with only the
    people near the kicker."""
    given = load(RUN4 / "debruyne/motion.json")["given"]
    numbers = next(view for view in given if view["shot"] == 0)
    numbers.pop("toes")
    numbers["people"] = {offset: people_near(people, numbers["box"])[:PEOPLE_KEPT]
                         for offset, people in numbers["people"].items()}
    return numbers


def without_video(piece: dict[str, Json]) -> dict[str, Json]:
    """What is stored of a piece: all but the video itself and its size."""
    return {key: value for key, value in piece.items() if key not in ("video", "bytes")}


def sheet_of(video: str, shot: list[Json]) -> dict[str, Json]:
    """Which pictures the sheets of a shot are made of, and what is said of the shot."""
    taken = run_step("sheet-frames", path=video, n=0, shot=shot)
    sheets = run_step("kick3d-sheets", pictures=taken["pictures"], row=taken["row"])
    return dict(row=taken["row"], shot=sheets["shot"])


def main() -> None:
    """Write all fixtures but ball_track.json, which pipeline/workflows_run/track_check.py writes."""
    record_kick()
    record_scenes()
    record_film()


if __name__ == "__main__":
    main()
