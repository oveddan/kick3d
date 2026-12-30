"""Run the Workflow of batched_stream.py on the first frames of a clip with the engine installed on
this machine, before any hosted session. No network and no key.

    pipeline/workflow/.venv/bin/python -B experiments/cloud_video/batched_block/check_locally.py

The inputs also go through the code that packs them for the hosted sandbox and out again.
"""
import datetime
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# batched_stream.py beside this file, engine.py: the open-source Workflow engine
sys.path[:0] = [str(HERE), str(ROOT / "pipeline/workflows_local")]
import engine  # noqa: E402
import batched_stream  # noqa: E402
import look_at_batch  # noqa: E402
import stream_test  # noqa: E402

BATCHES = (1, 8, 64)            # frames
FRAMES = 130                    # two batches of the largest size, and two frames over


def video_inputs(path: Path, count: int) -> list[dict[str, Any]]:
    """The first frames of a video as the engine takes them, numbered from 1 as the worker does."""
    import cv2
    from roboflow_workflows.execution_engine.entities.base import VideoMetadata
    video, inputs = cv2.VideoCapture(str(path)), []
    for number in range(1, count + 1):
        _, picture = video.read()
        about = VideoMetadata(video_identifier="clip", frame_number=number, fps=30,
                              frame_timestamp=datetime.datetime.now(), comes_from_video_file=True)
        inputs.append({"type": "numpy_object", "value": picture, "video_metadata": about})
    return inputs


def check_batch(batch: int, inputs: list[dict[str, Any]], size: stream_test.Size) -> None:
    """Assert that the block is called on every `batch`-th frame only, with the frames up to it."""
    running = engine.start(batched_stream.definition(batch, size))
    seen = [running.run(runtime_parameters={"image": [one]}, serialize_results=True)[0]["seen"]
            for one in inputs]
    for number, answer in enumerate(seen, start=1):
        is_full = number % batch == 0
        assert (answer is not None) == is_full, (batch, number, answer)
        if is_full:
            assert answer["frames"] == list(range(number - batch + 1, number + 1)), answer
    print("batch %d: %d calls in %d frames" % (batch, len(inputs) // batch, len(inputs)))


def check_packing() -> None:
    """Assert that JPEG bytes survive the way to the sandbox."""
    import cv2
    import numpy as np
    from roboflow_workflows.execution_engine.v1.dynamic_blocks import modal_executor
    jpeg = cv2.imencode(".jpg", np.full((180, 320, 3), 99, np.uint8))[1].tobytes()
    packed = modal_executor.serialize_for_modal_remote_execution(
        {"pictures": [jpeg, jpeg], "frame_numbers": [2, 1]})
    unpacked = modal_executor.deserialize_for_modal_remote_execution(packed)
    answer = look_at_batch.look_at_batch(None, **unpacked)["seen"]
    assert answer["frames"] == [1, 2] and answer["jpeg_bytes"] == 2 * len(jpeg)
    print("packing: the bytes come out as they went in")


def main() -> None:
    """Run every check. An AssertionError says which one failed."""
    clip = stream_test.DEFAULT_CLIP
    size = stream_test.shrunk_size(stream_test.read_clip(clip).size, stream_test.DEFAULT_WIDTH)
    inputs = video_inputs(clip, FRAMES)
    for batch in BATCHES:
        check_batch(batch, inputs, size)
    check_packing()


if __name__ == "__main__":
    main()
