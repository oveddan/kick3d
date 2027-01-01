"""What enters the Docker image: the files that are in git, and nothing that only lies in the same folders."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
found = importlib.util.spec_from_file_location("kick3d_image_files", PROJECT / "tools/setup/image_files.py")
image_files = importlib.util.module_from_spec(found)
found.loader.exec_module(image_files)

pytestmark = pytest.mark.skipif(not (PROJECT / ".git").exists(), reason="only in a checkout: git says which files belong to it")


def test_the_list_is_up_to_date():
    written = (PROJECT / image_files.IGNORE_FILE).read_text()
    assert written == image_files.ignore_text(image_files.files_of(PROJECT)), "run python3 tools/setup/image_files.py"


def test_every_file_that_is_needed_enters_and_no_picture():
    patterns = image_files.let_in((PROJECT / image_files.IGNORE_FILE).read_text())
    for name in image_files.files_of(PROJECT):
        assert image_files.enters(name, patterns) == image_files.is_wanted(image_files.PurePosixPath(name)), name


LEFT_OVERS = ["video/clip/source.mp4", "pipeline/passer/out_yamal/scene.json", "pipeline/passer/others.pkl", "pipeline/live/out/run/events.jsonl",
              "app/explorer/contact.html", "app/explorer/runs/1/events.jsonl", "pipeline/workflow/.venv/pyvenv.cfg", "node_modules/a/index.js",
              "pipeline/vitpose/hf_cache/hub/model.safetensors", "tools/keyhelper/log/helper.log", ".env", "tools/.env", "pipeline/live/crop.jpg",
              "journal/day.md", "pipeline/a_new_folder/notes.md"]


def test_what_lies_about_in_a_checkout_stays_out(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    for name in LEFT_OVERS:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("left over")
    assert set(image_files.files_of(tmp_path, "--others")) == set(LEFT_OVERS)
    assert image_files.not_in_git_but_entering(tmp_path) == []
    (tmp_path / "pipeline/live/new_step.py").write_text("")
    assert image_files.not_in_git_but_entering(tmp_path) == ["pipeline/live/new_step.py"]  # it does notice one
