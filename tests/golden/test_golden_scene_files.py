"""The long Serie A scene and the scene with all players, written again from the stored results.

Those results (about 14 MB, most in pipeline/passer/out) are not in git: skipped on a clean checkout.
KICK3D_GOLDEN_DATA names a repository that has them, if it is not this one. The first scene,
seriea-pass.json, is an input here: writing it anew needs the local Workflow engine."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import names
import pytest

DATA = Path(os.environ.get("KICK3D_GOLDEN_DATA", names.REPOSITORY))
CODE_FOLDERS = ("pipeline/passer", "pipeline/live", "tools", "pipeline/pitchcam", "pipeline/autocam",
                "pipeline/ronaldo")
CLOCK_EVENTS = "pipeline/live/out/all-clips/seriea-trap/events.jsonl"    # the run the clocks are read from
SCENES = "pipeline/live/out/scenes"
# {script: (the file it writes, sha256 of what the original code wrote)}, in running order.
WRITTEN = {
    "long_scene": ("seriea-pass-long.json",
                   "8e6fb3e5dda42985765517dbca556a88e0a16c51575e8fa06a260164cde7a042"),
    "all_scene": ("seriea-pass-all.json",
                  "5c2c71054713106011a0a6a84d44cbd8e0938c5ce170c48836c6a4268732053b")}
RUN_WITHOUT_NETWORK = ("import sys, runpy; sys.path.insert(0, sys.argv.pop(1)); "
                       "import closed_network; closed_network.close(); sys.path.pop(0); "
                       "runpy.run_path(sys.argv[1], run_name='__main__')")


def _copy_code(root: Path) -> None:
    """The Python files of the source tree the two scripts may import."""
    for folder in CODE_FOLDERS:
        for file in (names.SOURCE / folder).rglob("*.py"):
            if "out" not in file.relative_to(names.SOURCE).parts:
                target = root / file.relative_to(names.SOURCE)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)


def _copy_results(root: Path) -> None:
    """The stored results they read. The two scenes they write are left out."""
    (root / "pipeline/passer/out").mkdir(parents=True)
    (root / SCENES).mkdir(parents=True)
    for file in (DATA / "pipeline/passer/out").iterdir():
        if file.suffix in (".json", ".pkl"):
            shutil.copyfile(file, root / "pipeline/passer/out" / file.name)
    (root / CLOCK_EVENTS).parent.mkdir(parents=True)
    for file in (CLOCK_EVENTS, SCENES + "/seriea-pass.json"):
        shutil.copyfile(DATA / file, root / file)


@pytest.mark.skipif(not (DATA / "pipeline/passer/out/others.json").is_file(),
                    reason="the stored results of pipeline/passer/ are not in git")
def test_scene_files_are_the_same_to_the_byte(tmp_path: Path) -> None:
    """long_scene.py, then all_scene.py, in a copy of the source tree."""
    _copy_code(tmp_path)
    _copy_results(tmp_path)
    environment = {key: value for key, value in os.environ.items() if key != "KICK3D_KEYHELPER"}
    environment["PYTHONPATH"] = str(tmp_path / "pipeline/passer")        # as when started by its path
    for script, (written, expected) in WRITTEN.items():
        own_folder = Path(__file__).resolve().parent
        program = tmp_path / "pipeline/passer" / (script + ".py")
        done = subprocess.run([sys.executable, "-B", "-c", RUN_WITHOUT_NETWORK, str(own_folder),
                               str(program)], cwd=tmp_path, env=environment, capture_output=True,
                              text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        found = hashlib.sha256((tmp_path / SCENES / written).read_bytes()).hexdigest()
        assert found == expected, "DIFFERENT RESULT in %s" % written
