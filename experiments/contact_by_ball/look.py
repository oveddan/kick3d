"""Looks at every picture round the stored contact of every picked shot, and keeps what was seen.

    KICK3D_KEYHELPER=http://127.0.0.1:8799 pipeline/workflow/.venv/bin/python -I -B \\
        experiments/contact_by_ball/look.py --project FOLDER [--clips FILE] [--out FOLDER]

Paid (Roboflow), and it needs the ViTPose service. A shot that is kept is not asked again. FOLDER is
the project folder with the videos and the stored runs, which are not in git.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pipeline/workflows_run")]
import contact_by_ball_looks as looks  # noqa: E402
from stored_shots import Shot, read_run  # noqa: E402

MOST_REQUESTS = 4000  # paid, all runs of this script together
REQUESTS_AT_ONCE, SHOTS_AT_ONCE = 6, 3


class CountedRequests:
    """Asks the hosted service, a few at a time, and stops at the limit."""

    def __init__(self, record: Path) -> None:
        self.record, self.lock = record, threading.Lock()
        self.turn = threading.Semaphore(REQUESTS_AT_ONCE)
        self.sent = len(record.read_text().splitlines()) if record.exists() else 0

    def ask(self, name: str, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """Raises RuntimeError at the limit."""
        with self.turn:
            with self.lock:
                if self.sent >= MOST_REQUESTS:
                    raise RuntimeError("the limit of %d requests is reached" % MOST_REQUESTS)
                self.sent += 1
                with open(self.record, "a") as file:
                    file.write(json.dumps(dict(at=round(time.time(), 1),
                                               pictures=len(inputs["image"]))) + "\n")
            return looks.ask_hosted(name, inputs)


def file_of(out: Path, clip: dict[str, Any], shot: Shot) -> Path:
    """Where the looks of one shot are kept."""
    return out / "looks" / ("%s_%d_%d.json" % (clip["truth"], shot.number, shot.rough))


def main() -> None:
    """Every shot of every clip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--clips", type=Path, default=HERE / "clips.json")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--requests", type=Path, default=HERE / "out/requests.jsonl",
                        help="the one record of paid requests, whatever --out is")
    chosen = parser.parse_args()
    chosen.out.mkdir(parents=True, exist_ok=True)
    chosen.requests.parent.mkdir(parents=True, exist_ok=True)
    requests = CountedRequests(chosen.requests)

    def look(film: Any, clip: dict[str, Any], shot: Shot) -> None:
        file = file_of(chosen.out, clip, shot)
        if file.exists() or shot.kicker_box is None:
            return
        first, last = shot.window(film.fps)
        start = min(max(shot.box_frame, first), last)
        started = time.time()
        try:
            looks.write_looks(file, looks.look_at_stretch(
                film, first, last, start, shot.kicker_box, requests.ask))
        except (RuntimeError, OSError) as error:
            print(clip["name"], shot.number, "failed:", str(error)[:200], flush=True)
            return
        print(clip["name"], shot.number, "%d to %d, %.0f s" % (first, last, time.time() - started),
              "requests so far", requests.sent, flush=True)

    with ThreadPoolExecutor(SHOTS_AT_ONCE) as pool:
        for clip in json.loads(chosen.clips.read_text()):
            video, _, shots = read_run(chosen.project / "app/explorer/runs" / clip["run"])
            film = looks.open_film(chosen.project / video)
            list(pool.map(lambda shot: look(film, clip, shot), shots))


if __name__ == "__main__":
    main()
