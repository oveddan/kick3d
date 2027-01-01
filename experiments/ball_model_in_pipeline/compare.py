"""The pipeline's ball steps with two detectors, on every stored run that has what they need.

    KICK3D_DATA=CHECKOUT_WITH_THE_RUNS KICK3D_KEYHELPER=http://127.0.0.1:8798 \\
        pipeline/workflow/.venv/bin/python -B experiments/ball_model_in_pipeline/compare.py plan|kick|whole|table [--first]

plan    the runs, how many pictures each has, and the calls to expect. Asks nothing.
kick    the live run's ball step (kick_step.py).
whole   ball_tiles, ball_join, ball_track and who of pipeline/whole_move/, as its run.py orders them.
table   results.json and results.md (measures.py).
--first only the newest run of each clip. The others are of the same few films: they show how much a result moves
        between runs.

Reads the stored runs, writes only below out/. What is there already is not made again.
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import swap

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = Path(os.environ.get("KICK3D_DATA") or swap.ROOT)
MOVES = DATA / "pipeline/whole_move/out"
STEPS = ("ball_tiles", "ball_join", "ball_track", "who")
FILMS = {"4ow3pfN9g88": "Serie A", "7fq5-PfVlCg": "Lamine Yamal", "pulisic-bicycle-kick": "Pulisic", "yfbTTmvIGG0": "Bellingham",
         "RNVDMLhgVbk": "De Bruyne", "nQh0yHggxbQ": "Modric", "Nt8198a0acA": "Ronaldo", "PfofPAS4M2I": "Vinicius",
         "iZ68OskGqow": "iZ68", "WjlYe1KJY-4": "WjlY", "PERsk0hw-rg": "PERs", "Y1YgnpYyQfc": "Y1Yg",
         "OfxGQEaQDvc-goal": "OfxG", "dC6DwrxLmkA-goal": "dC6D", "dC6DwrxLmkA-goal-trimmed": "dC6D trimmed", "g4SPwv2vW4Y": "g4SP"}
FRAMES_TO_FILM = {7519: "4ow3pfN9g88", 6244: "7fq5-PfVlCg", 5310: "pulisic-bicycle-kick", 4743: "yfbTTmvIGG0",
                  1355: "RNVDMLhgVbk", 3699: "Nt8198a0acA", 3687: "PfofPAS4M2I"}
AT_ONCE = 6


class Move(NamedTuple):
    """A stored whole move: its folder, with the files as they were before the ball was looked for."""

    clip: str
    name: str
    folder: Path
    state: dict
    clocks: dict


class Kick(NamedTuple):
    """A stored live run with what its motion step was sent."""

    clip: str
    name: str
    motion: Path
    video: Path
    frames_per_second: float


def read(file: Path) -> dict:
    return json.loads(file.read_text())


def film_of(video: str) -> str:
    """The name of the film's folder, or of the file where it has none."""
    return Path(video).parent.name if Path(video).parent.name not in ("video", "_dropped") else Path(video).stem


def moves() -> list[Move]:
    """Every stored move with cameras, the scorer and clocks from before the ball; the newest of a clip first, copies once.

    The ball step changes clocks.json and state.json. The copies from before it are *_scorer.json; where the ball step
    never ran (Ronaldo's and Vinicius's folders) the files themselves are still the ones from before."""
    found, known = [], set()
    for folder in sorted(MOVES.iterdir(), reverse=True):
        untouched = not (folder / "ball.json").exists() and not (folder / "sightings.json").exists()
        ending = "" if untouched and not (folder / "state_scorer.json").exists() else "_scorer"
        needed = [folder / name for name in ("state%s.json" % ending, "clocks%s.json" % ending, "long_cams.pkl", "long_joints.pkl", "live_events.jsonl", "pts.json")]
        if not all(file.exists() for file in needed):
            continue
        state, clocks = read(needed[0]), read(needed[1])
        if not any(state["launch_place"]) or not any(clocks["late"].values()) or not Path(state["video"]).exists():
            continue  # a folder made from a finished scene, or one whose views' clocks were never settled
        same = json.dumps([state["shots"], state["kick_frame"], state["launch_place"], clocks["late"]], sort_keys=True)
        if same not in known:
            known.add(same)
            found.append(Move(FILMS[film_of(state["video"])], folder.name, folder, state, clocks))
    newest_first = sorted(found, key=lambda move: (move.name[:1].isdigit(), move.name), reverse=True)
    return sorted(newest_first, key=lambda move: list(FILMS.values()).index(move.clip))


def kicks() -> list[Kick]:
    """Every stored live run with a motion.json, newest first within a clip, the same inputs once."""
    found, known = [], set()
    files = [*sorted(DATA.glob("app/explorer/runs/*/out/motion.json"), reverse=True),
             *sorted(DATA.glob("pipeline/workflows_run/out/run*/*/motion.json"), reverse=True)]
    for file in files:
        given = read(file).get("given")
        events = [json.loads(line) for line in (file.parent / "events.jsonl").read_text().splitlines() if line.strip()]
        cuts = [event for event in events if event["step"] == "cuts" and event.get("frames_read")]
        recorded = file.parent.parent / "recorded.jsonl"
        video = DATA / json.loads(recorded.open().readline())["video"] if recorded.exists() and file.parent.name == "out" else None
        if not video or not video.exists() or video.parent.name == "_dropped":
            name = FRAMES_TO_FILM.get(cuts[-1]["frames_read"]) if cuts else None
            options = [*DATA.glob("video/%s/source*.mp4" % name), *DATA.glob("video/%s.mp4" % name)] if name else []
            video = options[0] if options else None
        same = json.dumps(given, sort_keys=True)
        if given and video and same not in known:
            known.add(same)
            name = file.parent.parent.name if file.parent.name == "out" else "%s-%s" % (file.parent.parent.name, file.parent.name)
            found.append(Kick(FILMS[film_of(str(video))], name, file, video, cuts[-1]["fps"]))
    return sorted(found, key=lambda kick: list(FILMS.values()).index(kick.clip))


def first_of_each(cases: list) -> list:
    """The newest run of every clip."""
    return [case for number, case in enumerate(cases) if case.clip not in {other.clip for other in cases[:number]}]


def run_step(command: list[str], log: Path, **more: str) -> bool:
    """One process; what it says goes to `log`."""
    with open(log, "a") as said:
        return subprocess.run([sys.executable, "-B", *command], stdout=said, stderr=said, env={**os.environ, **more}).returncode == 0


def make_kick(kick: Kick, tag: str) -> str:
    """The live ball step of one run with one detector."""
    folder = OUT / "kick" / kick.name / tag
    if not (folder / "kick.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        run_step([str(HERE / "kick_step.py"), tag, str(kick.motion), str(kick.video), str(kick.frames_per_second), str(folder)], folder / "said.txt")
    return "%s %s %s: %s" % (kick.clip, kick.name, tag, "done" if (folder / "kick.json").exists() else "FAILED")


def launch_place(move: Move, tag: str) -> list[float]:
    """Where the search of the whole move starts. It is the live run's ball at contact if that was there when the move
    began, else the middle of the kicker's feet: then no detector had a part in it and it stays as stored."""
    balls = [event for line in (move.folder / "live_events.jsonl").read_text().splitlines() if line.strip()
             for event in [json.loads(line)] if event["step"] == "ball"]
    stored = (balls[-1].get("contact") or {}).get("position") if balls else None
    if stored != move.state["launch_place"]:
        return move.state["launch_place"]
    for kick in kicks():
        if kick.clip == move.clip and (read(kick.motion)["ball"].get("contact") or {}).get("position") == stored:
            make_kick(kick, tag)
            ours = read(OUT / "kick" / kick.name / tag / "kick.json")["ball"].get("contact") or {}
            return ours.get("position") or stored
    print(move.clip, move.name, "starts at the stored ball: its live run is not stored", flush=True)
    return stored


def prepare(move: Move, tag: str) -> Path:
    """A folder of its own with the files the ball steps read. The people finder's answers come along: it is another model."""
    folder = OUT / "whole" / move.name / tag
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("long_cams.pkl", "long_joints.pkl", "pts.json", "live_events.jsonl"):
        shutil.copyfile(move.folder / name, folder / name)
    if (move.folder / "people").exists():
        shutil.copytree(move.folder / "people", folder / "people", dirs_exist_ok=True)
    (folder / "clocks.json").write_text(json.dumps(move.clocks))
    (folder / "state.json").write_text(json.dumps(dict(
        move.state, run=str(folder / "live_events.jsonl"), launch_place=launch_place(move, tag)), indent=1))
    return folder


def make_whole(move: Move, tag: str, same_film: Path | None = None) -> str:
    """The ball steps of one move with one detector. same_film: a finished folder whose answers are used where the
    very same pictures are asked about."""
    folder = OUT / "whole" / move.name / tag
    if (folder / "who.json").exists():
        return "%s %s %s: there" % (move.clip, move.name, tag)
    prepare(move, tag)
    if same_film and (same_film / "answers").exists():
        shutil.copytree(same_film / "answers", folder / "answers", dirs_exist_ok=True)
    for step in STEPS:
        if not run_step([str(HERE / "step_with_model.py"), tag, step], folder / "said.txt", KICK3D_WHOLE_MOVE=str(folder),
                        KICK3D_WHOLE_QUICK="tiles,looks,short,cameras"):
            return "%s %s %s: FAILED at %s" % (move.clip, move.name, tag, step)
    return "%s %s %s: done" % (move.clip, move.name, tag)


def plan() -> None:
    """What there is, and the requests the stored moves needed."""
    print("| clip | runs for the kick | runs for the whole move | newest move | views | pictures in the film | requests of a move, stored |\n|" + "---|" * 7)
    total = 0
    for clip in FILMS.values():
        of_kick = [kick for kick in kicks() if kick.clip == clip]
        of_move = [move for move in moves() if move.clip == clip]
        asked = [len(list(move.folder.glob("answers/kick3d-ball-looks*"))) or 50 for move in of_move]
        total += 2 * (sum(asked) + 3 * len(of_kick) + 30 * len(of_move))
        print("| %s | %d | %d | %s | %s | %s | %s |" % (
            clip, len(of_kick), len(of_move), of_move[0].name if of_move else "", of_move[0].state["shots"] if of_move else "",
            of_move[0].state["frames_read"] if of_move else "", asked[0] if of_move else ""))
    print("at most about", total, "calls for everything, both detectors")


def main() -> None:
    what, only_first = sys.argv[1], "--first" in sys.argv
    if what == "plan":
        return plan()
    if what == "table":
        import measures
        return measures.write_table(first_of_each(moves()), first_of_each(kicks()), moves(), kicks())
    with ThreadPoolExecutor(AT_ONCE) as pool:
        if what == "kick":
            cases = first_of_each(kicks()) if only_first else kicks()
            jobs = [pool.submit(make_kick, kick, tag) for kick in cases for tag in swap.MODELS]
        else:
            cases = first_of_each(moves()) if only_first else moves()
            newest = {move.clip: move for move in first_of_each(moves())}
            jobs = [pool.submit(make_whole, move, tag, None if newest[move.clip] == move else OUT / "whole" / newest[move.clip].name / tag)
                    for move in cases for tag in swap.MODELS]
        for job in jobs:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
