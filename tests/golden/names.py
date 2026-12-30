"""The one place that says where each pinned function lives.

Every golden test asks for a function by the name it had in the ORIGINAL code (git `d28-all`). If
the refactor renames or moves a private function, enter that in RENAMED and nowhere else. The
fixtures keep the original names.
"""
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
# record.py points this at the original checkout; the tests use the repository they sit in.
SOURCE = Path(os.environ.get("KICK3D_GOLDEN_SOURCE", REPOSITORY))

BODY3D = "pipeline/live/body3d.py"
SEQUENCE = "pipeline/live/sequence.py"
BALL = "pipeline/live/ball.py"
JOINTS = "pipeline/live/joints.py"
CAMERA_TRACK = "pipeline/live/cam/ptz_track.py"

# Functions of which single calls are pinned: {file: original names}. The fixture file of each is
# calls/<module>.<function>.json.
PINNED_BY_CALLS = {
    BODY3D: ("order", "meet", "person", "joint", "work_out", "sides", "toe", "fits", "toes",
             "faults", "twist", "name", "doubled", "uneven", "far_off", "own", "left_out",
             "nobody_left", "solve", "seen_toe", "report", "standing"),
    SEQUENCE: ("around", "differ", "candidates", "settle", "struck", "smooth", "pack"),
    BALL: ("camera_view", "looks", "window", "mark_still", "off", "together",
           "at_contact", "path", "fit", "flight", "rounded", "feet_of", "solve", "launched",
           "speed_use", "report"),
}

# Functions and classes the scenarios look up one by one, by file.
USED_BY_SCENARIOS = {
    BODY3D: ("View", "solve", "far_off", "own", "nobody_left", "left_out", "faults", "twist",
             "doubled", "fits", "direction", "uneven", "refuse"),
    SEQUENCE: ("GROUPS", "LIMB", "GAP", "Hosted", "Track", "build", "speeds", "bodies", "name",
               "toes", "limb_speed", "report", "shared", "apart", "camera_at", "clock", "offsets",
               "follow", "around", "candidates", "settle", "differ", "smooth", "struck"),
    BALL: ("Sam", "Detector", "place", "speed_use", "path", "rounded", "refused", "at_contact",
           "flight", "mark_still", "mark_boots", "solve", "window", "looks", "together", "off",
           "feet_of", "ankles_left_out"),
    "pipeline/passer/touches.py": ("side", "noise", "scan", "pick", "is_bounce", "ankles", "find", "compare",
                          "start"),
    "pipeline/passer/resync.py": ("shared_time", "broken", "kink", "offsets", "sides", "flight_check",
                         "meeting"),
    "pipeline/passer/goal_look.py": ("meet", "off", "agree"),
    "pipeline/passer/goal_ball.py": ("solve", "mover", "facts"),
    "pipeline/passer/ball3d.py": ("meet", "off"),
    "pipeline/passer/flight.py": ("path",),
    "pipeline/passer/keeper.py": ("body", "to_limb", "met", "solve"),
    "pipeline/passer/long.py": ("one",),
    "pipeline/passer/others.py": ("body", "fit", "near", "start", "make"),
    "pipeline/passer/others_follow.py": ("known", "together", "link"),
    "pipeline/passer/back_touch.py": ("together", "ankles", "chosen"),
    "pipeline/passer/long_scene.py": ("player",),
    "pipeline/passer/long_fill.py": ("meet", "place"),
    "pipeline/passer/combine_block.py": ("combine",),
}

EVAL_CASES = "experiments/contact/evals/contact/build_cases.py"
RUN_EVAL = "experiments/contact/evals/contact/run_eval.py"
SHEET = "pipeline/workflows_hosted/contact_decision_sheet/sheet.py"
CROPS = "experiments/contact/contact_frame/decision_series/crops.py"
MOTION_BLOCK = "pipeline/workflows_hosted/motion/blocks/motion.py"

# What was renamed or moved since: {(original file, original name): (file today, name today)}.
# Where the new name is not there the original one is used, so the same table serves both.
RENAMED: dict[tuple[str, str], tuple[str, str]] = {
    (EVAL_CASES, "films"): (EVAL_CASES, "save_in_pieces"),
    (EVAL_CASES, "film"): (EVAL_CASES, "join_tiles"),
    (EVAL_CASES, "quality_of"): (EVAL_CASES, "jpeg_quality"),
    (EVAL_CASES, "one"): (EVAL_CASES, "build_case"),
    (RUN_EVAL, "ident"): (RUN_EVAL, "new_id"),
    (RUN_EVAL, "named"): (RUN_EVAL, "id_of_named"),
    (SHEET, "spread"): (SHEET, "first_sheet_places"),
    (SHEET, "last"): (SHEET, "last_sheet_places"),
    (BODY3D, "person"): (BODY3D, "rough_bodies"),
    (BODY3D, "name"): (BODY3D, "settle_sides"),
    (BODY3D, "standing"): (BODY3D, "standing_height"),
    (MOTION_BLOCK, "_look"): (MOTION_BLOCK, "_possible_kickers"),
    (CROPS, "match"): (CROPS, "match_tile_to_frame"),
    (CROPS, "NUMBER_ROWS"): (CROPS, "ROWS_HIDDEN_BY_NUMBER"),
}

# Attributes of pipeline/live/body3d.py `View` and pipeline/live/sequence.py `Track` that the fixtures read and set:
# {original name: name today}.
VIEW_ATTRIBUTES = {name: name for name in
                   ("shot", "people", "score", "pos", "R", "f", "k1", "ppm", "px", "ray", "ground",
                    "scale", "tall", "rays", "spot")}
TRACK_ATTRIBUTES = {name: name for name in
                    ("shot", "score", "k", "c", "cam", "xy", "conf", "swapped", "inner", "owner",
                     "same", "toe", "toe_conf")}

# Folders that moved, as the recorded answers spell them where a script prints a path: {today: then}.
MOVED_FOLDERS = {"experiments/contact/evals/contact": "evals/contact"}

# Folders the scripts put on sys.path for themselves; their neighbours are imported by bare name.
IMPORT_FOLDERS = ("pipeline/live", "pipeline/live/cam", "tools/keyhelper", "pipeline/passer")

_loaded: dict[str, types.ModuleType] = {}


class NameNotFound(LookupError):
    """A pinned function is not where the table says: enter its new place in RENAMED."""


def put_import_folders_first() -> None:
    """Puts the folders of IMPORT_FOLDERS at the front of sys.path, in their order."""
    folders = [str(SOURCE / folder) for folder in IMPORT_FOLDERS]
    sys.path[:] = folders + [place for place in sys.path if place not in folders]


def _load_by_bare_name(file: str) -> types.ModuleType:
    """A module of pipeline/live/, under the name its neighbours import it by."""
    loaded = importlib.import_module(Path(file).stem)
    found_at = Path(str(loaded.__file__)).resolve()
    assert found_at == (SOURCE / file).resolve(), "another %s was imported first" % file
    return loaded


def _load_by_own_name(file: str) -> types.ModuleType:
    """Any other script, under a name of its own: this project has five files called build.py."""
    own_name = "golden_" + file.replace("/", "_").removesuffix(".py")
    found = importlib.util.spec_from_file_location(own_name, SOURCE / file)
    if found is None or not (SOURCE / file).is_file():
        raise NameNotFound("NAME LOOKUP: there is no file %s" % file)
    loaded = importlib.util.module_from_spec(found)
    sys.modules[own_name] = loaded
    found.loader.exec_module(loaded)
    return loaded


def module(file: str) -> types.ModuleType:
    """The module in `file` (a path from the top of the source tree), imported once."""
    if file not in _loaded:
        put_import_folders_first()
        is_live = Path(file).parent in (Path("pipeline/live"), Path("pipeline/live/cam"))
        _loaded[file] = _load_by_bare_name(file) if is_live else _load_by_own_name(file)
    return _loaded[file]


def find_in(loaded: types.ModuleType, file: str, original_name: str) -> Any:
    """What had `original_name` in `file`, from this copy of the file."""
    name_today = RENAMED.get((file, original_name), (file, original_name))[1]
    for name in (name_today, original_name):
        if hasattr(loaded, name):
            return getattr(loaded, name)
    raise NameNotFound("NAME LOOKUP: %s has no `%s`" % (file, name_today))


def look_up(file: str, original_name: str) -> Any:
    """The function, class or constant that had `original_name` in `file` in the original code."""
    file_today = RENAMED.get((file, original_name), (file, original_name))[0]
    file_with_it = file_today if (SOURCE / file_today).is_file() else file
    return find_in(module(file_with_it), file, original_name)
