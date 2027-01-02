"""A whole move can be made of a video that is not in the project's folder: its scene then has the whole path.

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import subprocess
import sys
from pathlib import Path

WHOLE_MOVE = Path(__file__).resolve().parent.parent / "pipeline/whole_move"
NAME_IT = """
import sys
from pathlib import Path
sys.path.insert(0, %r)
from setup_views import path_in_scene
print(path_in_scene(Path(sys.argv[1]), Path(sys.argv[2])))
""" % str(WHOLE_MOVE)


def named(video: Path, project: Path) -> str:
    answer = subprocess.run([sys.executable, "-B", "-c", NAME_IT, str(video), str(project)],
                            capture_output=True, text=True, check=False)
    assert answer.returncode == 0, answer.stderr
    return answer.stdout.splitlines()[-1]


def test_a_video_in_the_project_is_named_from_its_folder(tmp_path: Path) -> None:
    assert named(tmp_path / "project/video/clip.mp4", tmp_path / "project") == "video/clip.mp4"


def test_a_video_elsewhere_is_named_by_its_whole_path(tmp_path: Path) -> None:
    assert named(tmp_path / "films/clip.mp4", tmp_path / "project") == str(tmp_path / "films/clip.mp4")


def test_a_folder_whose_name_only_begins_the_same_is_elsewhere(tmp_path: Path) -> None:
    assert named(tmp_path / "project-2/clip.mp4", tmp_path / "project") == str(tmp_path / "project-2/clip.mp4")
