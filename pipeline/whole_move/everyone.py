"""Every player near the action added to a stored whole move: an experiment, not part of the live run. EVERYONE.md.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B pipeline/whole_move/everyone.py \\
        EVENTS_OR_RUN_FOLDER VIDEO NAME [--base NAME_OF_STORED_SCENE] [--against HAND_SCENE]

Works in pipeline/whole_move/out/NAME-everyone and writes the new scene auto-NAME-everyone.json. The stored scene
is auto-BASE.json; without --base it is auto-NAME.json. Nothing about the clip is typed in.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "passer")]  # as step.py does: `clip` must be ours
os.environ["KICK3D_GOALKEEPER"] = "0"  # he is in the stored scene, or refused

import stored_setup  # noqa: E402
from run import Stopped, WholeMove, paid_so_far  # noqa: E402

COPIED = ("state.json", "clocks.json", "long_cams.pkl", "pts.json", "live_events.jsonl", "base_scene.json")


def men_of(folder: Path) -> list[str]:
    """The men who are followed, as everyone_follow.py wrote them."""
    return list(json.loads((folder / "everyone_men.json").read_text()))


def give_copies(move: WholeMove, man: str) -> None:
    """A folder of his own, so that the men's bodies can be made side by side."""
    own = move.folder / "men" / man
    own.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        shutil.copyfile(move.folder / name, own / name)


def make_all(move: WholeMove, men: list[str]) -> None:
    """One program a man, side by side. One that fails only loses its man."""
    def make(man: str) -> None:
        try:
            move.step("everyone_body", man, folder=move.folder / "men" / man)
        except Stopped as error:
            (move.folder / "men" / man / "failed.txt").write_text(str(error))

    list(move.pool.map(make, men))


def add_everyone(move: WholeMove, asked: argparse.Namespace) -> None:
    """The steps, in order."""
    move.step("everyone_who")
    if asked.until == "who":
        return
    move.step("everyone_follow")
    men = men_of(move.folder)
    for man in men:
        give_copies(move, man)
    make_all(move, men)
    move.step("everyone_mixed")
    make_all(move, json.loads((move.folder / "everyone_mixed.json").read_text())["again"])
    move.step("everyone_scene", *(["--against", str(asked.against.resolve())] if asked.against else []))


def main() -> None:
    """Runs it for one clip and says how it went."""
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("events", type=Path)
    options.add_argument("video", type=Path)
    options.add_argument("name")
    options.add_argument("--base")
    options.add_argument("--against", type=Path)
    options.add_argument("--until", choices=("who",))
    asked = options.parse_args()
    if not asked.events.exists():
        raise SystemExit("not there: %s" % asked.events)
    folder = HERE / "out" / (asked.name + "-everyone")
    began, paid, move, result = time.time(), paid_so_far(folder), None, dict(name=asked.name)
    try:
        move, scene, file = stored_setup.prepare(asked.events, asked.video, asked.base or asked.name, folder.name)
        if scene is None:
            raise Stopped("no stored scene to add anybody to")
        shutil.copyfile(file, folder / "base_scene.json")
        result.update(base=str(file), base_is_shown=stored_setup.is_shown(file),
                      seconds_to_setup=round(time.time() - began, 1))
        (folder / "everyone.json").write_text(json.dumps(result))
        add_everyone(move, asked)
        result = json.loads((folder / "everyone.json").read_text())
    except (Stopped, SystemExit) as error:
        result.update(stopped=str(error))
    finally:
        if move:
            move.end_all()
    result.update(seconds=round(time.time() - began, 1), paid=paid_so_far(folder) - paid)
    (folder / "everyone.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
