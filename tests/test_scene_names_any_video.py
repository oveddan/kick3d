"""A whole move can be made of a video that is not in the project's folder: its scene then has
only the file name, because scenes are served and passed on.

In a program of its own: the modules of pipeline/whole_move/ have names that others here use too.
"""
import json
import os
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


WRITE_SCENE = """
import json, os, sys
from pathlib import Path
folder = Path(os.environ["KICK3D_WHOLE_MOVE"])
sys.path[:0] = [%r, %r]
import scene
scene.SCENES = folder
# Only what needs a real run is replaced: the rest of the file is written as always.
scene.load_cameras = lambda: {}
scene.players = lambda bodies, state: []
scene.views = lambda state, cameras: []
scene.ball = lambda answer: dict(points=[])
scene.ball_notes = lambda answer: {}
scene.seen_in_pictures = lambda poses: dict(joints={}, ball={})
scene.judge = lambda *parts: None
scene.tell_scene = lambda *parts: None
scene.verdicts.show_what_there_is = lambda there: set()
scene.verdicts.overall = lambda: ("good", [])
scene.verdicts.read = lambda: {}
sys.argv = ["scene.py"]
scene.main()
""" % (str(WHOLE_MOVE), str(WHOLE_MOVE.parent / "passer"))


def named(video: Path, project: Path) -> str:
    answer = subprocess.run([sys.executable, "-B", "-c", NAME_IT, str(video), str(project)],
                            capture_output=True, text=True, check=False)
    assert answer.returncode == 0, answer.stderr
    return answer.stdout.splitlines()[-1]


def test_a_video_in_the_project_is_named_from_its_folder(tmp_path: Path) -> None:
    assert named(tmp_path / "project/video/clip.mp4", tmp_path / "project") == "video/clip.mp4"


def test_a_video_elsewhere_is_named_by_its_file_only(tmp_path: Path) -> None:
    assert named(tmp_path / "films/clip.mp4", tmp_path / "project") == "clip.mp4"


def test_a_folder_whose_name_only_begins_the_same_is_elsewhere(tmp_path: Path) -> None:
    assert named(tmp_path / "project-2/clip.mp4", tmp_path / "project") == "clip.mp4"


def texts_in(value: object) -> list[str]:
    """Every text in a JSON value, the names of its fields too."""
    if isinstance(value, dict):
        return [text for name, each in value.items() for text in [name, *texts_in(each)]]
    if isinstance(value, list):
        return [text for each in value for text in texts_in(each)]
    return [value] if isinstance(value, str) else []


def test_a_written_scene_does_not_say_where_on_this_machine_the_video_is(tmp_path: Path) -> None:
    folder = tmp_path / "my-clip"
    folder.mkdir()
    state = dict(
        video=str(tmp_path / "films/clip.mp4"), run=str(tmp_path / "runs/my-run/events.jsonl"), frames_per_second=50.0,
        shots=[0], left_out={}, window=[-5.0, 2.5], kick_frame={"0": 7}, shot_range={"0": [0, 20]}, shot_speed={},
        cuts=[], frames_read=20, launch_place=[0.0, 0.0, 0.0], launch_velocity=[0.0, 0.0, 0.0], followed=[],
        scorer_wears_white=False, touches=[])
    files = dict(state=state, ball=dict(ball=[], touches=[]), bodies_scorer=dict(times=[]), clocks=dict(late={"0": 0.0}))
    for name, content in files.items():
        (folder / (name + ".json")).write_text(json.dumps(content))
    done = subprocess.run([sys.executable, "-B", "-c", WRITE_SCENE], capture_output=True, text=True, check=False,
                          env={**os.environ, "KICK3D_WHOLE_MOVE": str(folder)})
    assert done.returncode == 0, done.stderr
    for file in (folder / "auto-my-clip.json", folder / "scene.json"):
        scene = json.loads(file.read_text())
        assert scene["video"]["path"] == "clip.mp4"
        for text in texts_in(scene):
            assert not text.startswith("/"), text
            assert not any(home in text for home in ("/Users/", "/home/", str(Path.home()), str(tmp_path))), text
