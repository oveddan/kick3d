"""Ask the hosted Action Recognition block about our clips, with the only model that needs no
training: Cosmos 3 Edge, which the platform lists for action recognition.

From the project root:
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/contact/action_recognition/try_block.py picture CLIP
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/contact/action_recognition/try_block.py video CLIP

`picture` sends one frame of the clip as an ordinary Workflow run. `video` sends the whole file as
a video session, which is how the block is meant to be used. CLIP is a name such as debruyne.
The answer, or the service's own words of refusal, is kept in out/<way>_<clip>.json and is not
asked for again.
"""
import json
import sys
from pathlib import Path
from typing import Any

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_hosted"), str(ROOT / "pipeline/workflows_hosted/video")]
import clips  # noqa: E402
import hosted  # noqa: E402
import stream_test  # noqa: E402

DEFINITION = HERE / "action_recognition.json"
OUT = HERE / "out"

# The platform's name for the untrained model (inference/core/registries/roboflow.py, line 94).
UNTRAINED_MODEL = "nvidia/cosmos-3-edge-action-recognition"

# Seconds of video between two model calls. The shortest clip is 54 s, so several calls would run.
STRIDE_SECONDS = 4.0
PARAMETERS = {"model_id": UNTRAINED_MODEL, "stride_seconds": STRIDE_SECONDS}

SESSION_SECONDS = 180       # a video session is billed by time; opening one takes up to 82 s
SAMPLE_ANSWERS_KEPT = 3     # of a video session: enough to see what every frame was told

Answer = dict[str, Any]     # what is kept of one attempt, as JSON


def main() -> None:
    """Make the attempt named on the command line, unless it was made before, and print it."""
    way, clip = sys.argv[1:]
    attempt = {"picture": send_picture, "video": send_video}[way]
    kept_answer = OUT / f"{way}_{clip}.json"
    if not kept_answer.is_file():
        OUT.mkdir(exist_ok=True)
        kept_answer.write_text(json.dumps(attempt(video_file(clip)), indent=1))
    print(kept_answer.read_text())


def video_file(clip: str) -> Path:
    """The video of a clip."""
    return ROOT / "video" / clips.FILM[clip]


def send_picture(video: Path) -> Answer:
    """Run the Workflow once on the first frame of the video."""
    inputs = {"image": hosted.image(first_frame_as_jpeg(video)), **PARAMETERS}
    # hosted.run looks for the definition from its own folder and adds the ending .json
    definition = f"../../{DEFINITION.relative_to(ROOT).with_suffix('')}"
    try:
        rows, seconds = hosted.run(definition, inputs, tries=1)
    except RuntimeError as refusal:
        return {"refused": str(refusal)}
    return {"rows": rows, "seconds": seconds}


def first_frame_as_jpeg(video: Path) -> bytes:
    """The first frame of the video at its own size."""
    capture = cv2.VideoCapture(str(video))
    _, picture = capture.read()
    capture.release()
    _, jpeg = cv2.imencode(".jpg", picture)
    return jpeg.tobytes()


def send_video(video: Path) -> Answer:
    """Send the whole file through the Workflow, one run for each frame."""
    workflow = json.loads(DEFINITION.read_text())
    streamed = stream_test.stream(video, SESSION_SECONDS, workflow, "predictions", PARAMETERS)
    errors = stream_test.errors_in(streamed.rows)
    return {
        "ended": streamed.ended,
        "seconds": streamed.seconds,
        "frames_answered": len(streamed.rows),
        "frames_with_errors": len(errors),
        "first_errors": errors[:SAMPLE_ANSWERS_KEPT],
        # The timeline only grows, so the last answers hold everything that was found.
        "last_answers": [row.value for row in streamed.rows[-SAMPLE_ANSWERS_KEPT:]],
    }


if __name__ == "__main__":
    main()
