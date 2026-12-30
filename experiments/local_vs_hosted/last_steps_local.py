"""The chain's last steps one after another, all in the engine on this laptop, each fed by the one before.

    pipeline/workflow/.venv/bin/python -B experiments/local_vs_hosted/last_steps_local.py WORK_FOLDER VIDEO

Only what the ball detector and SAM 3 saw (kick3d-ball-looks) is taken from the recorded hosted
answers. Prints the seconds, and the result beside that of the same steps hosted.
"""
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline/workflows_local"), str(ROOT / "pipeline/workflows_run")]
import engine  # noqa: E402
import kit  # noqa: E402
import run as chain  # noqa: E402

kit.paths()
seconds_by_step: dict[str, list[float]] = {}


def ask(name: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """The first row of a definition's answer, from the engine here."""
    definition = json.loads((ROOT / "pipeline" / chain.STEPS[name][1]).read_text())
    started = time.time()
    answer = engine.plain(engine.run(definition, inputs)[0])[0]
    seconds_by_step.setdefault(name, []).append(round(time.time() - started, 2))
    return answer


def main() -> None:
    """Motion, ball, streaks and scene."""
    work, video = Path(sys.argv[1]), str(Path(sys.argv[2]).resolve())

    def recorded(name: str) -> list[dict[str, Any]]:
        """The recorded calls of a definition, in order."""
        return [json.loads(file.read_text()) for file in sorted(work.glob("calls/*_%s.json" % name))]

    [hosted_motion], hosted_balls = recorded("kick3d-motion-further"), recorded("kick3d-ball")
    [hosted_body], [hosted_scene] = recorded("kick3d-body"), recorded("kick3d-combine")
    started = time.time()
    motion = ask("kick3d-motion-further", hosted_motion["inputs"])
    finds = hosted_balls[0]["inputs"]["finds"]
    numbers = dict(views=hosted_motion["inputs"]["views"], motion=motion["motion"],
                   body=motion["body"], fps=hosted_motion["inputs"]["fps"], finds=finds)
    ball, streaks = ask("kick3d-ball", dict(numbers, streaks=[])), []
    for _ in range(chain.STREAK_ROUNDS):
        if not ball["streak_looks"]:
            break
        rows = ask("ball-crops", dict(path=video, looks=ball["streak_looks"]))["rows"]
        streaks.append(ask("kick3d-ball-streaks", dict(
            image=[row["image"] for row in rows], look=[row["look"] for row in rows],
            flight=ball["flight"]))["streaks"])
        ball = ask("kick3d-ball", dict(numbers, streaks=streaks))
    body = ask("kick3d-body", hosted_body["inputs"])["body"]
    ask("kick3d-combine", dict(hosted_scene["inputs"], motion=motion["motion"], ball=ball["ball"]))
    print("wall", round(time.time() - started, 1), seconds_by_step)
    there = hosted_balls[-1]["answers"][0]["ball"]
    print("motion the same:", motion["motion"]["joints"] == hosted_motion["answers"][0]["motion"]["joints"],
          "body the same:", body["joints"] == hosted_body["answers"][0]["body"]["joints"])
    for name, one in (("here", ball["ball"]), ("hosted", there)):
        print(name, one["verdict"], one["contact"]["position"], one["launch"]["speed_ms"],
              one["launch"]["velocity"], len(one["track"]))
    here_by_place = {row["n"]: row["position"] for row in ball["ball"]["track"]}
    apart = [max(abs(a - b) for a, b in zip(row["position"], here_by_place[row["n"]]))
             for row in there["track"] if row["n"] in here_by_place]
    print("track, cm apart, each point:", [round(100 * each, 1) for each in apart])


if __name__ == "__main__":
    main()
