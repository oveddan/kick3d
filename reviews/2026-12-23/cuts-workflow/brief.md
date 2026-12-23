# Review request: a shot-cut detector as a Workflow, and a proposed "video file input" for a Workflow engine

## Context
An open-source computer-vision Workflow engine runs graphs of blocks over images. Blocks can be custom Python. Its hosted service runs custom Python in a remote sandbox: a new block object is made for every call, and images are re-encoded as JPEG on the way in. Inputs are images (or lists of images) and parameters; there is no input that takes a video file.

We have a cheap shot-cut detector (shrink each frame to 64x36; a hard cut needs both a colour-histogram jump and a grey-picture jump; a dissolve is a cross-fade test over a 0.1 s window). Scores: 114 of 122 transitions with 10 false alarms on eight development videos; 14 of 14 with none on one unseen video.

## What was built
1. A stateless Workflow: the client decodes the video, shrinks frames, and sends overlapping runs of 500 frames as an image list in one request; a custom Python block returns the cut decisions for that run; the client merges runs and applies a 0.2 s minimum shot length. On the local open-source engine this gives exactly the same transitions as the standalone detector on nine videos. It has not been run on the hosted service.
2. A finding: the per-frame version of the block keeps earlier frames on `self`. Read from the hosted code path, `self` is new on every call, so that version would silently report no cuts.
3. A simulation of the hosted image path (JPEG re-encoding) changed the result slightly: 112 of 122 with 9 false alarms at 64x36; 114 of 122 with 10 at 160 px wide.
4. A proposed engine change, below: a new input type that takes a video file path, decodes it inside the engine and hands the frames to the Workflow as an image batch, so one call does the whole video with no client.

## Questions
1. Is the stateless overlapping-run design sound? Name any way it can give a different answer from a single pass over the whole video (run boundaries, the dissolve window, the minimum shot length applied in the client).
2. Is the claim about `self` and the silent failure a fair thing to report to the engine's maintainers as a defect, or is statelessness of hosted custom code something a user should simply expect? What is the most useful concrete ask?
3. Review the patch as a maintainer would: correctness, memory for a long video, security of taking a path, how it should take a URL or an upload instead, naming, and what tests are missing. Is "a video file as a Workflow input" the right shape, or would a "frame window" input (the previous N frames made available to a block) fit a per-frame engine better?
4. What would you cut or reword before showing this to the maintainers?

Be concrete and critical. Under 500 words.

## The patch
```diff
diff --git a/workflows/roboflow_workflows/execution_engine/v1/executor/runtime_input_assembler.py b/workflows/roboflow_workflows/execution_engine/v1/executor/runtime_input_assembler.py
index 9c3ca79c8..98ab859c9 100644
--- a/workflows/roboflow_workflows/execution_engine/v1/executor/runtime_input_assembler.py
+++ b/workflows/roboflow_workflows/execution_engine/v1/executor/runtime_input_assembler.py
@@ -7,6 +7,12 @@ from roboflow_workflows.execution_engine.profiling.core import (
     WorkflowsProfiler,
     execution_phase,
 )
+from roboflow_workflows.execution_engine.v1.executor.video_file_input import (
+    decode_video_file,
+    is_video_file_reference,
+)
+
+IMAGE_INPUT_TYPES = {"WorkflowImage", "InferenceImage"}
 
 
 @execution_phase(
@@ -20,6 +26,14 @@ def assemble_runtime_parameters(
     prevent_local_images_loading: bool = False,
     profiler: Optional[WorkflowsProfiler] = None,
 ) -> Dict[str, Any]:
+    for defined_input in defined_inputs:
+        value = runtime_parameters.get(defined_input.name)
+        if defined_input.type in IMAGE_INPUT_TYPES and is_video_file_reference(value):
+            runtime_parameters[defined_input.name] = decode_video_file(
+                parameter=defined_input.name,
+                reference=value,
+                prevent_local_loading=prevent_local_images_loading,
+            )
     input_batch_size = determine_input_batch_size(
         runtime_parameters=runtime_parameters,
         defined_inputs=defined_inputs,
diff --git a/workflows/roboflow_workflows/execution_engine/v1/executor/video_file_input.py b/workflows/roboflow_workflows/execution_engine/v1/executor/video_file_input.py
new file mode 100644
index 000000000..b08360a71
--- /dev/null
+++ b/workflows/roboflow_workflows/execution_engine/v1/executor/video_file_input.py
@@ -0,0 +1,83 @@
+"""Lets a `WorkflowImage` input be given as a whole video file.
+
+    {"type": "video_file", "value": "/path/match.mp4", "max_width": 320}
+
+becomes one batch with one image per decoded frame, each carrying `video_metadata`. Blocks need no change: a block that
+accepts batches with `output_dimensionality_offset=-1` sees all the frames in one call, any other block runs per frame.
+"""
+
+import os
+from datetime import datetime, timedelta, timezone
+from typing import Any, Dict, List
+
+import cv2
+from roboflow_workflows.errors import RuntimeInputError
+
+VIDEO_FILE_TYPE = "video_file"
+# Decoded frames are all held in memory at once.
+MAX_DECODED_BYTES = int(
+    os.getenv("WORKFLOWS_VIDEO_FILE_INPUT_MAX_DECODED_BYTES", str(4 * 1024**3))
+)
+
+
+def is_video_file_reference(value: Any) -> bool:
+    return isinstance(value, dict) and value.get("type") == VIDEO_FILE_TYPE
+
+
+def decode_video_file(
+    parameter: str, reference: Dict[str, Any], prevent_local_loading: bool
+) -> List[Dict[str, Any]]:
+    path, max_width = reference.get("value"), reference.get("max_width")
+    if prevent_local_loading:
+        raise _error(parameter, "this server does not read files from its own disk")
+    if not isinstance(path, str) or not os.path.isfile(path):
+        raise _error(parameter, "`value` must be the path of an existing file")
+    if max_width is not None and (not isinstance(max_width, int) or max_width < 1):
+        raise _error(parameter, "`max_width` must be a positive integer")
+    capture = cv2.VideoCapture(path)
+    try:
+        fps = capture.get(cv2.CAP_PROP_FPS) or None
+        frames, held_bytes = [], 0
+        while True:
+            success, frame = capture.read()
+            if not success:
+                break
+            height, width = frame.shape[:2]
+            if max_width is not None and width > max_width:
+                size = (max_width, max(1, round(height * max_width / width)))
+                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
+            held_bytes += frame.nbytes
+            if held_bytes > MAX_DECODED_BYTES:
+                raise _error(
+                    parameter,
+                    f"the decoded frames exceed {MAX_DECODED_BYTES} bytes; "
+                    "set or lower `max_width`, or send a shorter video",
+                )
+            frames.append(frame)
+    finally:
+        capture.release()
+    if not frames:
+        raise _error(parameter, "no frame could be decoded")
+    start = datetime.fromtimestamp(0, tz=timezone.utc)
+    return [
+        {
+            "type": "numpy_object",
+            "value": frame,
+            "video_metadata": {
+                "video_identifier": path,
+                "frame_number": index + 1,
+                "frame_timestamp": start + timedelta(seconds=index / (fps or 30.0)),
+                "fps": fps,
+                "comes_from_video_file": True,
+                "total_frames": len(frames),
+            },
+        }
+        for index, frame in enumerate(frames)
+    ]
+
+
+def _error(parameter: str, reason: str) -> RuntimeInputError:
+    return RuntimeInputError(
+        public_message=f"Runtime parameter `{parameter}` is a video file that cannot be used: {reason}.",
+        context="workflow_execution | runtime_input_validation",
+    )
diff --git a/workflows/tests/unit_tests/execution_engine/executor/test_video_file_input.py b/workflows/tests/unit_tests/execution_engine/executor/test_video_file_input.py
new file mode 100644
index 000000000..d51f284cf
--- /dev/null
+++ b/workflows/tests/unit_tests/execution_engine/executor/test_video_file_input.py
@@ -0,0 +1,58 @@
+import cv2
+import numpy as np
+import pytest
+from roboflow_workflows.core_steps.loader import KINDS_DESERIALIZERS
+from roboflow_workflows.errors import RuntimeInputError
+from roboflow_workflows.execution_engine.entities.base import WorkflowImage
+from roboflow_workflows.execution_engine.v1.executor import video_file_input
+from roboflow_workflows.execution_engine.v1.executor.runtime_input_assembler import (
+    assemble_runtime_parameters,
+)
+
+
+@pytest.fixture
+def video(tmp_path):
+    path = str(tmp_path / "clip.avi")
+    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
+    for shade in (0, 100, 200):
+        writer.write(np.full((48, 64, 3), shade, dtype=np.uint8))
+    writer.release()
+    return path
+
+
+def assemble(reference, prevent=False):
+    return assemble_runtime_parameters(
+        runtime_parameters={"image": reference},
+        defined_inputs=[WorkflowImage(type="WorkflowImage", name="image")],
+        kinds_deserializers=KINDS_DESERIALIZERS,
+        prevent_local_images_loading=prevent,
+    )["image"]
+
+
+def test_video_file_becomes_one_image_per_frame_in_order(video):
+    images = assemble({"type": "video_file", "value": video, "max_width": 32})
+
+    assert [i.numpy_image.shape for i in images] == [(24, 32, 3)] * 3
+    assert np.allclose([i.numpy_image.mean() for i in images], [0, 100, 200], atol=3)
+    assert [i.video_metadata.frame_number for i in images] == [1, 2, 3]
+    assert images[0].video_metadata.fps == 25
+    assert images[0].video_metadata.total_frames == 3
+
+
+def test_video_file_is_refused_where_local_files_are(video):
+    with pytest.raises(RuntimeInputError):
+        assemble({"type": "video_file", "value": video}, prevent=True)
+
+
+@pytest.mark.parametrize("width", [0, -1, "320"])
+def test_bad_width_is_refused(video, width):
+    with pytest.raises(RuntimeInputError):
+        assemble({"type": "video_file", "value": video, "max_width": width})
+
+
+def test_missing_file_and_too_much_video_are_refused(video, monkeypatch):
+    with pytest.raises(RuntimeInputError):
+        assemble({"type": "video_file", "value": video + ".missing"})
+    monkeypatch.setattr(video_file_input, "MAX_DECODED_BYTES", 10_000)
+    with pytest.raises(RuntimeInputError):
+        assemble({"type": "video_file", "value": video})
```
