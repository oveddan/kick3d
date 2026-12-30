"""The Python block "Measure" of kick3d-buffer-memory: this text runs on Roboflow's side.

Its result depends on this frame alone, except for the three entries that start with "in_block":
those are the memory in a variable of the block's code, kept for comparison.
"""
import os
import time
import uuid

LOADED = uuid.uuid4().hex[:8]       # new each time a sandbox loads this code
IN_BLOCK_MEMORY = {"frame": None, "brightness": None}


def measure(self: object, image: "WorkflowImageData") -> dict[str, dict]:
    """The frame's number and mean brightness, and where this ran."""
    started_at = time.time()
    frame = image.video_metadata.frame_number
    brightness = float(image.numpy_image.mean())
    previous_brightness = IN_BLOCK_MEMORY["brightness"]
    measured = {
        "frame": frame,
        "brightness": brightness,
        "in_block_previous_frame": IN_BLOCK_MEMORY["frame"],
        "in_block_previous_brightness": previous_brightness,
        "in_block_difference": (None if previous_brightness is None
                                else brightness - previous_brightness),
        "region": os.environ.get("MODAL_REGION"),
        "loaded": LOADED,
        "at": started_at}
    IN_BLOCK_MEMORY.update(frame=frame, brightness=brightness)
    measured["ms"] = round(1000 * (time.time() - started_at), 2)
    return {"measured": measured}
