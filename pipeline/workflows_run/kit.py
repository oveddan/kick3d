"""What the blocks on this laptop keep between two Workflow requests.

The open video, the camera workers, and the pictures round each contact. Only that: the steps
themselves are in blocks_local.py, and a hosted block could keep none of this.
Everything in pipeline/live/ is imported, not changed.
"""
import importlib
import json
import os
import subprocess
import sys
import threading
import urllib.request
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # these need numpy and pipeline/live/, which the camera workers load for themselves
    import numpy as np
    from numpy.typing import NDArray
    from parallel_run import Cores
    from sequence import Shot
    Picture = NDArray[np.uint8]  # shape (height, width, 3), BGR

ROOT = Path(__file__).resolve().parents[1]
FULL_WIDTH, FULL_HEIGHT = 1920, 1080  # pixels: cameras and joints count in a picture of this size

# Camera workers. With the process of the networks they take all cores but two.
CORES_LEFT_FREE = 3
CORES_IF_UNKNOWN = 4
FEWEST_WORKERS, MOST_WORKERS = 2, 14
WORKERS = max(FEWEST_WORKERS,
              min(MOST_WORKERS, (os.cpu_count() or CORES_IF_UNKNOWN) - CORES_LEFT_FREE))
OPENCV_THREADS = 2  # in this process, beside the workers

# This run's own ViTPose, a process of its own.
POSE_PROGRAM = [str(ROOT / "workflow/.venv/bin/python"), "-B",
                str(ROOT / "workflows_run/pose_server.py")]
SAYS_IT_IS_READY = "ready on port "
MOST_SECONDS_TO_LOAD_POSES = 300  # 8 on a Mac, over 100 in a container on its CPU; one that stops is noticed at once
MOST_SECONDS_FOR_A_POSE = 20
MOST_SECONDS_FOR_A_POSE_ON_CPU = 300  # there 16 questions at once took 47 s and 32 took 121, and a later one waits for the earlier

# Pictures wanted from the file that lie closer than this are read in one go.
LARGEST_GAP_IN_ONE_READ = 60

_film_by_path: dict[str, Any] = {}  # Any: pipeline/live/finish.py's video, open
_shot_by_view: dict[tuple[str, int, int], "Shot"] = {}  # by path, shot number, contact frame
_lock = threading.RLock()  # for these two
# One of each a program: `pool` and `cams` (camera workers), `net`, `poses` (the ViTPose process)
# and `poses_at` (a Future: its address).
_one: dict[str, Any] = {}
toes_one_at_a_time = threading.Lock()  # the ViTPose service answers one request after another


def paths() -> None:
    """Puts the folders of pipeline/live/ first in `sys.path`, pipeline/live/cam before all.

    pipeline/step1/pick has a `common.py` too, and the solver in the workers needs its own.
    """
    for folder in ("workflow/cuts", "live", "live/cam"):
        path = str(ROOT / folder)
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def start() -> None:
    """Starts the camera workers and the process of the two networks.

    They load while the engine is still being imported.
    """
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"   # numpy's arithmetic library on a Mac
    os.environ["OPENBLAS_NUM_THREADS"] = "1"     # and on Linux
    paths()
    import end_with_parent
    import nets
    import parallel_run
    import solve
    pool = ProcessPoolExecutor(WORKERS, initializer=end_with_parent.begin, initargs=(solve.warm,))
    for _ in range(WORKERS):
        pool.submit(solve.warm)
    net = ProcessPoolExecutor(1, initializer=end_with_parent.begin)
    net.submit(nets.load)
    _one.update(pool=pool, cams=parallel_run.Cores(pool, WORKERS), net=net)
    importlib.import_module("cv2").setNumThreads(OPENCV_THREADS)


def start_poses(log: Path) -> None:
    """Starts this run's own ViTPose (pose_server.py). Does not wait. log: for its errors."""
    # the engine points Hugging Face at a folder of its own, where these weights are not
    environment = {name: value for name, value in os.environ.items() if not name.startswith("HF_")}
    with open(log, "w") as log_file:
        process = subprocess.Popen(POSE_PROGRAM, stdout=subprocess.PIPE, stderr=log_file, text=True,
                                   env=environment)
    _one.update(poses=process, poses_at=Future())
    threading.Thread(target=_wait_for_poses, args=(process, _one["poses_at"], log),
                     daemon=True).start()


def _wait_for_poses(process: "subprocess.Popen[str]", address: "Future[str]", log: Path) -> None:
    """Sets the address of the ViTPose process as soon as it says that it is ready."""
    for line in process.stdout:
        if line.startswith(SAYS_IT_IS_READY):
            port, _, device = line.removeprefix(SAYS_IT_IS_READY).strip().partition(" on ")
            _one["seconds_for_a_pose"] = MOST_SECONDS_FOR_A_POSE_ON_CPU if device == "cpu" else MOST_SECONDS_FOR_A_POSE
            address.set_result("http://127.0.0.1:%d/" % int(port))
            return
    address.set_exception(RuntimeError("ViTPose did not start, see %s" % log.name))


def look_at_person(picture: "Picture", box: Any) -> list[dict[str, Any]]:
    """The person in the box: 17 joints and two toes, in pixels of the picture.

    From this run's own ViTPose. Two answers, the surer first, if he may be upside down.
    box: left, top, right, bottom. Raises if ViTPose does not answer.
    """
    import joints
    import numpy as np
    image, box_in_crop, (left, top, _, _) = joints.cut(picture, box)
    question = json.dumps({"items": [{"image": image, "box": box_in_crop}]}).encode()
    address = _one["poses_at"].result(MOST_SECONDS_TO_LOAD_POSES)
    request = urllib.request.Request(address, question, {"Content-Type": "application/json"})
    with joints.client._OPENER.open(request, timeout=_one["seconds_for_a_pose"]) as answer:
        people = json.loads(answer.read())["items"][0]["people"]
    corner = [left, top]
    return [dict(person, xy=np.array(person["xy"]) + corner, conf=np.array(person["conf"]),
                 toes=np.array(person["toes"]) + corner, toe_conf=np.array(person["toe_conf"]))
            for person in people]


def stop() -> None:
    """Kills the processes that `start` and `start_poses` started, whatever they are at."""
    if "poses" in _one:
        _one["poses"].kill()
    for name in ("pool", "net"):
        if name in _one:
            for process in list((_one[name]._processes or {}).values()):
                process.kill()
    if "cams" in _one:
        _one["cams"].close()


def cameras() -> "Cores":
    """The camera workers, as pipeline/live/ hands work to them."""
    return _one["cams"]


def markings(picture: "Picture") -> Any:  # Any: whatever pipeline/live/cam's `nets.look` returns
    """What the two PnLCalib networks see of the pitch's lines, worked out in their own process."""
    import nets
    return _one["net"].submit(nets.look, full(picture)).result()


def full(picture: "Picture") -> "Picture":
    """The picture at 1920 x 1080; the same object if it has that size."""
    import cv2
    if picture.shape[:2] == (FULL_HEIGHT, FULL_WIDTH):
        return picture
    return cv2.resize(picture, (FULL_WIDTH, FULL_HEIGHT), interpolation=cv2.INTER_CUBIC)


def film(path: str) -> Any:  # Any: pipeline/live/finish.py's video
    """The video, opened once."""
    with _lock:
        if path not in _film_by_path:
            import finish
            _film_by_path[path] = finish.stored_video(path)
        return _film_by_path[path]


def view(path: str, view_of_shot: dict[str, Any]) -> "Shot":
    """pipeline/live/sequence.py's Shot for one view: its pictures and cameras round contact.

    Made anew if this process does not have it. view_of_shot: as contact-to-camera gives it.
    """
    key = path, view_of_shot["shot"], view_of_shot["contact"]
    with _lock:
        if key not in _shot_by_view:
            _shot_by_view[key] = _make_shot(path, view_of_shot)
        return _shot_by_view[key]


def _make_shot(path: str, view_of_shot: dict[str, Any]) -> "Shot":
    """A Shot that has read nothing yet."""
    import numpy as np
    import sequence
    facts = dict(shot=view_of_shot["shot"], frame=view_of_shot["contact"],
                 range=view_of_shot["range"], camera=view_of_shot["camera"],
                 score=view_of_shot["score"])
    no_body_yet = np.zeros((17, 3))
    shot = sequence.Shot(film(path), facts, no_body_yet, film(path).fps, cameras())
    shot.box = np.array(view_of_shot["box"], float)
    return shot


def pictures(path: str, frames: list[int]) -> dict[int, "Picture"]:
    """{frame number: picture, 1920x1080}.

    Those already read for the camera come from memory, the rest from the file.
    """
    found = _pictures_in_memory(path)
    for group in _group_near_frames(sorted(set(frames) - set(found))):
        grabbed = film(path).grab(group)
        found.update({frame: full(picture) for frame, picture in grabbed.items()})
    return {frame: found[frame] for frame in frames}


def _pictures_in_memory(path: str) -> dict[int, "Picture"]:
    """{frame number: picture} of all shots of this video that are kept here."""
    found = {}
    with _lock:
        for (path_of_shot, _, _), shot in _shot_by_view.items():
            if path_of_shot == path:
                # a copy of the items: another thread may be adding pictures
                for offset, picture in list(shot.keep.items()):
                    found[shot.contact + offset] = picture
    return found


def _group_near_frames(frames: list[int]) -> list[list[int]]:
    """Sorted frame numbers, split where the next is far away: each group is read in one go."""
    groups = []
    for frame in frames:
        if groups and frame - groups[-1][-1] < LARGEST_GAP_IN_ONE_READ:
            groups[-1].append(frame)
        else:
            groups.append([frame])
    return groups
