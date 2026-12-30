"""Moves the files git does not know (weights, stored runs, cut pictures, virtual environments) to
where the folders moved: the root was tidied on 29 December 2026. To be run once, in a checkout that
has the new folders and still has local files at the old places.

    python3 tools/move_local_data.py            # dry run: says what it would do, changes nothing
    python3 tools/move_local_data.py --do-it    # moves

Stop the page server and every job of the project first; it refuses while one runs from an old place.
Nothing is overwritten: what already exists at the new place stays, the old one stays too, and both are
named at the end. Only `__pycache__` folders, `.DS_Store` files and folders left empty are deleted.
video/ and node_modules/ stay in the root. Needs only Python itself.

Two things are mended after the move: links that point at an old place, and the path of the run in the
state files of whole_move/out, which its steps read. Both are looked for in the new places on every run, so
if this is interrupted, run it again: it goes on where it stopped. It has no way to undo the move, so it first
prints the command that copies the whole folder.

Virtual environments hold absolute paths. They are moved like the rest, and each is looked at: if a
package in it is installed by its path in this project it must be built again; if not, its
`bin/python`, which is what every command of this project calls, works at the new place, but the
other commands in its `bin/` (pip, activate, ...) still name the old one.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

# {old place: new place}. No old place is inside another one.
NEW_PLACES: dict[str, str] = {
    **{name: f"pipeline/{name}" for name in (
        "autocam", "body_solver", "cuts_cloud", "live", "passer", "pitchcam", "ronaldo", "step1", "vitpose",
        "vitpose_wholebody", "whole_move", "workflow", "workflows_hosted", "workflows_local", "workflows_run")},
    **{name: f"app/{name}" for name in ("explorer", "scene_format")},
    **{name: f"training/{name}" for name in ("dataset", "labels", "ball_detector")},
    **{f"kick_pose_{name}": f"training/pose_finetunes/{name}" for name in (
        "v1", "v2", "v3", "v4", "v5", "v5_repeat", "v6", "v6b", "v7", "v7_onestage", "v8", "v9", "v10", "local",
        "diag")},
    "ball": "experiments/ball/ball_track",
    "ball_model": "experiments/ball/ball_model",
    "contact": "experiments/contact/contact_frame",
    "evals": "experiments/contact/evals",
    "experiments/steady_contact": "experiments/contact/steady_contact",
    "experiments/action_recognition": "experiments/contact/action_recognition",
    "camera": "experiments/camera",
    "autocam_rf": "experiments/camera/autocam_rf",
    "experiments/camera_from_body": "experiments/camera/camera_from_body",
    "experiments/video_streaming_api": "experiments/cloud_video/video_streaming_api",
    "experiments/batched_block": "experiments/cloud_video/batched_block",
    **{name: f"experiments/{name}" for name in ("embeddings", "checks", "fresh", "tracking")},
    **{name: f"experiments/body/{name}" for name in (
        "baseline", "sam3d_confidence", "heels", "feetconf", "foottest", "bodyfit", "body_rig", "uncertainty")},
    **{name: f"experiments/first_kick/{name}" for name in (
        "marks", "results", "frames", "sequence", "timing", "consensus")},
}
REBUILT_BY_ITSELF = ("__pycache__", ".DS_Store")
ENVIRONMENT = ".venv"

WHOLE_MOVE_OUTPUTS = "whole_move/out"      # at its old place
STATE_FILES = "state*.json"
RUN_IN_STATE_FILE = re.compile(r'("run"\s*:\s*)("(?:[^"\\]|\\.)*")')

MOST_FILES_NAMED = 40


class Plan(NamedTuple):
    """What there is to do. Every path is absolute."""
    moves: list[tuple[Path, Path]]          # (from, to), a whole folder where the new place has none
    in_the_way: list[tuple[Path, Path]]     # (old, new): both exist, neither is touched
    environments: list[Path]                # at their old places


def new_place(path: Path) -> Path:
    """Where a path of the old layout is now. A path that did not move comes back as it is."""
    if not path.is_relative_to(ROOT):
        return path
    inside = path.relative_to(ROOT)
    for old, new in NEW_PLACES.items():
        if inside.is_relative_to(old):
            return ROOT / new / inside.relative_to(old)
    return path


def old_place(path: Path) -> Path:
    """Where a path of the new layout was before. A path that did not move comes back as it is."""
    if not path.is_relative_to(ROOT):
        return path
    inside = path.relative_to(ROOT)
    # the longest first: experiments/camera has folders in it that came from elsewhere
    for old, new in sorted(NEW_PLACES.items(), key=lambda places: -len(places[1])):
        if inside.is_relative_to(new):
            return ROOT / old / inside.relative_to(new)
    return path


def is_there(path: Path) -> bool:
    """Whether a path of the new layout exists, or will once what is at its old place has moved."""
    return path.exists() or old_place(path).exists()


def plan_moves(old: Path, new: Path, plan: Plan) -> None:
    """Adds what must happen to `old`: moved whole if `new` is free, merged if both are folders."""
    if old.name in REBUILT_BY_ITSELF:
        return
    if not os.path.lexists(new):
        plan.moves.append((old, new))
    elif old.is_dir() and new.is_dir() and not old.is_symlink() and not new.is_symlink():
        for entry in sorted(old.iterdir()):
            plan_moves(entry, new / entry.name, plan)
    else:
        plan.in_the_way.append((old, new))


def links_and_environments(top: Path) -> Iterator[Path]:
    """Every link and every virtual environment in a file or folder. Environments are not entered."""
    if top.is_symlink() or top.name == ENVIRONMENT:
        yield top
    elif top.is_dir():
        for folder, folder_names, file_names in os.walk(top):
            for name in folder_names + file_names:
                path = Path(folder, name)
                if path.is_symlink() or name == ENVIRONMENT:
                    yield path
            folder_names[:] = [name for name in folder_names if name != ENVIRONMENT]


def make_plan() -> Plan:
    """Looks at every old place. Changes nothing."""
    plan = Plan([], [], [])
    for old, new in NEW_PLACES.items():
        if (ROOT / old).is_dir():
            plan_moves(ROOT / old, ROOT / new, plan)
    for source, _ in plan.moves:
        plan.environments.extend(path for path in links_and_environments(source) if not path.is_symlink())
    return plan


def moved_folders() -> Iterator[Path]:
    """Every folder that moved, where it is: at the old place, the new one, or part of it at each."""
    new_places = [ROOT / new for new in NEW_PLACES.values()]
    for folder in [ROOT / old for old in NEW_PLACES] + [
            new for new in new_places if not any(new != other and new.is_relative_to(other) for other in new_places)]:
        if folder.is_dir():
            yield folder


def wanted_target(link: Path) -> str | None:
    """What a link must point at after the move; None if what is written in it is right.

    link: where it is now, which may be an old place still.
    """
    written = os.readlink(link)
    if os.path.isabs(written):
        target = Path(os.path.normpath(written))
        target_now = new_place(target)
        return None if target_now == target else str(target_now)
    link_now = new_place(link)
    if is_there(Path(os.path.normpath(link_now.parent / written))):
        return None
    target_now = new_place(Path(os.path.normpath(old_place(link_now).parent / written)))
    if not is_there(target_now):            # it pointed at nothing before the move as well
        return None
    wanted = os.path.relpath(target_now, link_now.parent)
    return None if wanted == written else wanted


def links_to_mend() -> list[tuple[Path, str]]:
    """Every link in the moved folders that points at an old place -> (link, what it must point at)."""
    return [(path, wanted) for folder in moved_folders() for path in links_and_environments(folder)
            if path.is_symlink() and (wanted := wanted_target(path)) is not None]


def state_files_to_mend() -> list[tuple[Path, str]]:
    """The state files of the whole move that name a run at an old place -> (file, its text mended).

    Only that one path is changed: the rest of the file stays as it is to the byte.
    """
    found = []
    outputs = ROOT / WHOLE_MOVE_OUTPUTS
    for folder in (outputs, new_place(outputs)):
        for file in sorted(folder.rglob(STATE_FILES)):
            if file.is_symlink():
                continue
            text = file.read_bytes().decode()
            if not (written := RUN_IN_STATE_FILE.search(text)):
                continue
            run = Path(json.loads(written[2]))
            if new_place(run) != run:
                mended = json.dumps(str(new_place(run)), ensure_ascii=written[2].isascii())
                found.append((file, text[:written.start(2)] + mended + text[written.end(2):]))
    return found


def mend() -> tuple[int, int]:
    """Points links and state files at the new places -> how many of each. After the move."""
    links = links_to_mend()
    for link, target in links:
        beside = link.with_name(link.name + ".new")     # so that an interruption leaves the old link or the new one
        beside.unlink(missing_ok=True)
        beside.symlink_to(target)
        beside.replace(link)
    states = state_files_to_mend()
    for file, text in states:
        beside = file.with_name(file.name + ".new")
        beside.write_bytes(text.encode())
        beside.replace(file)
    return len(links), len(states)


def tracked_at_old_places() -> list[str]:
    """Files that git still has at an old place: then this checkout is from before the move."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", *NEW_PLACES], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout
    return [file for file in listed.split("\0") if file and new_place(ROOT / file) != ROOT / file]


def working_folder(process: str) -> str:
    """The folder a program works in; empty if it cannot be read or the program has ended."""
    told = subprocess.run(["lsof", "-a", "-p", process, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
    return next((line[1:] for line in told.splitlines() if line.startswith("n")), "")


def running_from_old_places() -> list[str]:
    """The programs whose command names something at an old place of this checkout."""
    listed = subprocess.run(["ps", "-axww", "-o", "pid=,command="], check=True, capture_output=True,
                            text=True).stdout
    found = []
    for line in listed.splitlines():
        process, _, command = line.strip().partition(" ")
        if re.match(r"\S*sh -\w*c ", command):      # a shell that was handed text: what it started is listed too
            continue
        by_full_path = any(f"{ROOT}/{old}/" in command for old in NEW_PLACES)
        from_the_root = any(f" {old}/" in " " + command for old in NEW_PLACES)
        if by_full_path or (from_the_root and working_folder(process) == str(ROOT)):
            found.append(line.strip()[:160])
    return found


def installed_by_path(environment: Path) -> list[str]:
    """The files of an environment that say a package is installed from this project's folder."""
    return [str(file.relative_to(environment))
            for pattern in ("*.pth", "*.egg-link", "*.dist-info/direct_url.json")
            for file in sorted(environment.glob(f"lib/python*/site-packages/{pattern}"))
            if str(ROOT) in file.read_text(errors="replace")]


def delete_leftovers(folder: Path) -> bool:
    """Deletes what rebuilds itself and the folders that are empty then -> whether `folder` is gone."""
    for entry in list(folder.iterdir()):
        if entry.name in REBUILT_BY_ITSELF and not entry.is_symlink():
            shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        elif entry.is_dir() and not entry.is_symlink():
            delete_leftovers(entry)
    if any(folder.iterdir()):
        return False
    folder.rmdir()
    return True


def carry_out(plan: Plan) -> None:
    """Moves, and clears what is empty."""
    for old, new in plan.moves:
        if os.path.lexists(new):
            raise SystemExit(f"{new} appeared meanwhile: nothing is overwritten, run this again")
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
    for old in NEW_PLACES:
        if (ROOT / old).is_dir():
            delete_leftovers(ROOT / old)


def shown(path: Path) -> str:
    """A path as seen from the root."""
    return str(path.relative_to(ROOT))


def tell_environments(environments: list[Path]) -> None:
    """Says for each environment whether it can be used after the move. Read before the move."""
    for environment in environments:
        by_path = installed_by_path(environment)
        place = shown(new_place(environment))
        if by_path:
            print(f"environment {place}: BUILD IT AGAIN, it has packages installed by path: {', '.join(by_path)}")
        else:
            print(f"environment {place}: {place}/bin/python works after the move; the other commands in its bin/ "
                  "name the old place, build it again only if you need those")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--do-it", action="store_true", help="move; without it nothing is changed")
    options = parser.parse_args()

    if tracked := tracked_at_old_places():
        named = "\n  ".join(tracked[:MOST_FILES_NAMED])
        more = f"\n  and {len(tracked) - MOST_FILES_NAMED} more" if len(tracked) > MOST_FILES_NAMED else ""
        raise SystemExit(f"git still has {len(tracked)} files at the old places. Nothing was moved. Check out the "
                         f"tidied branch first; if it is checked out, move these with git mv:\n  {named}{more}")
    running = running_from_old_places()
    if running:
        print("These programs run from an old place:\n  " + "\n  ".join(running))
        if options.do_it:
            raise SystemExit("Nothing was moved. Stop them first.")

    copy = ROOT.with_name(ROOT.name + "-before-the-move")
    print("The way back is a full copy of this folder, made before anything is moved:\n  "
          f"cp -Rc {shlex.quote(str(ROOT))} {shlex.quote(str(copy))}\n", flush=True)

    plan = make_plan()
    verb = "moved" if options.do_it else "would move"
    tell_environments(plan.environments)
    if options.do_it:
        carry_out(plan)
        links, states = mend()
    else:
        links, states = len(links_to_mend()), len(state_files_to_mend())
    for old, new in plan.moves:
        print(f"{verb} {shown(old)} -> {shown(new)}")
    for old, new in plan.in_the_way:
        print(f"LEFT {shown(old)}: {shown(new)} exists already")
    print(f"{verb}: {len(plan.moves)}; links pointed at new places: {links}; "
          f"state files pointed at new places: {states}; "
          f"left because something is in the way: {len(plan.in_the_way)}")
    if not options.do_it:
        print("Dry run: nothing was changed. Add --do-it to move.")
    if plan.in_the_way:
        sys.exit(1)


if __name__ == "__main__":
    main()
