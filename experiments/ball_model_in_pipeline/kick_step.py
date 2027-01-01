"""The live run's ball step on a stored run: the ball at the kick and just after it.

    python -B kick_step.py current|new MOTION_JSON VIDEO FRAMES_PER_SECOND FOLDER  ->  FOLDER/kick.json

MOTION_JSON is the run's own: `given` is what the motion step was sent. The motion step, kick3d-ball and the streaks
run on this laptop from the same definitions; only kick3d-ball-looks is asked at Roboflow. The order of the steps is
KickChain.look_for_ball of pipeline/workflows_run/run.py, unchanged.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import swap

tag, motion_file, video, frames_per_second, folder = sys.argv[1], *map(str, sys.argv[2:6])
swap.use_model(tag, Path(folder) / "requests.jsonl")
sys.path[:0] = [str(swap.ROOT / "pipeline" / part) for part in ("workflows_local", "workflows_run", "workflows_hosted")]
import engine  # noqa: E402
import hosted  # noqa: E402
import kit  # noqa: E402
import run as chain  # noqa: E402

kit.paths()


class LocalButForLooks:
    """Stands in for the chain's `Workflows`: everything runs here but the pictures for the detector."""

    def __init__(self) -> None:
        self.thread_pool = ThreadPoolExecutor(8)

    def ask(self, name: str, inputs: dict[str, Any], asked: list[str]) -> dict[str, Any]:
        """The first row of a definition's answer, from the engine here."""
        definition = json.loads((swap.ROOT / "pipeline" / chain.STEPS[name][1]).read_text())
        return engine.plain(engine.run(definition, inputs)[0])[0]

    def ask_in_batches(self, name: str, rows: list[dict], fields: dict[str, str], asked: list[str]) -> list[dict]:
        """One row a picture, from Roboflow, in the chain's own requests."""
        file = "../" + chain.STEPS[name][1].removesuffix(".json")
        parts = [{wanted: [row[field] for row in part] for wanted, field in fields.items()}
                 for part in chain.split_into_requests(rows)]
        return [row for answer in self.thread_pool.map(lambda inputs: hosted.run(file, inputs)[0], parts) for row in answer]


def main() -> None:
    """The ball step, or why there is none."""
    given = json.loads(Path(motion_file).read_text())["given"]
    workflows = LocalButForLooks()
    steps = chain.KickChain(Path(video), Path(folder), "local", workflows, None)
    steps.pictures_per_second = float(frames_per_second)
    answer = workflows.ask("kick3d-motion-further", dict(
        views=given, fps=steps.pictures_per_second, sides=chain.SIDES_OVER_WHOLE_WINDOW, body={}), [])
    seen: list[dict] = []
    ball = steps.look_for_ball(answer, given, [], seen)
    (Path(folder) / "kick.json").write_text(json.dumps(dict(
        ball=ball, seen=seen, looks=chain.looks_to_show(seen, ball), foot_of_motion=answer["motion"].get("kicking_foot"))))
    print(tag, len(seen), ball["verdict"], (ball.get("contact") or {}).get("position"), ball.get("why"))


if __name__ == "__main__":
    main()
