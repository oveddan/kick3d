# Cut detector (custom Python blocks for Roboflow Workflows)

Tells you which shot of a video each frame is in. Three blocks, same comparison logic, three ways of getting at the frames:

| Form | Block / JSON | State | Result |
|---|---|---|---|
| stateful per frame | `CutDetector` / `cut_detector.json` | one dict per `video_identifier` on `self` | per frame: `shot_index`, `is_cut`, `frames_in_shot`, `change_score`, `cut_kind` |
| accumulate and finalise | `CutDetectorAccumulate` / `cut_accumulate.json` | fingerprints per video on `self` | empty until the last frame of a video file, then all shots |
| whole batch in one call | `CutDetectorBatch` / `cut_batch.json` | none | one result: `shots` [[start, end, kind]], per-frame `shot_index`, `n_frames` |

Files: `cut_common.py` (fingerprint, cross-fade test, per-video state helper), `cut_detector.py`, `cut_clip.py` (whole-clip finder),
`cut_blocks.py` (the two whole-clip run functions), `build_cut_workflow.py` (writes the three JSONs from those sources),
`run_cuts.py`, `tests/`.

    pipeline/workflow/.venv/bin/python pipeline/workflow/cuts/run_cuts.py VIDEO [--workflow cuts/cut_accumulate.json] [--pipeline]
    pipeline/workflow/.venv/bin/python pipeline/workflow/cuts/run_cuts.py VIDEO --batch --workflow pipeline/workflow/cuts/cut_batch.json [--width 320]
    pipeline/workflow/.venv/bin/python -m pytest pipeline/workflow/cuts/tests

Needs `ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=True` (run_cuts.py and the tests set it).

## How it decides
Each frame is shrunk to 64x36. A cut needs BOTH the colour histogram and the grey picture to jump (histogram alone fires on
lighting, grey alone on fast pans). Dissolves: both ends of a window (+-0.1 s) differ AND the frames between are a cross-fade
of the two ends (a per-pixel blend fit; true dissolves score 0.13-0.40, pans and zooms 0.53-0.70, limit 0.45). Parameters are
in seconds and turned into frames with the video's fps (`min_shot_seconds` 0.2, `span_seconds` 0.1). The whole-clip finder also
looks ahead: a jump that returns to the old picture within 0.1 s is a flash, not a cut.

## Results (looked at the frames where they disagree with the reference)
Ronaldo clip (3699 frames, 25 fps), reference list of 12 starts after 0:
- all three forms: found all 12, plus 3390 (crowd to close-up, a real cut the reference lacked); false 0; missed 0.
- The earlier version's false cuts 1537 (whip pan) and 2244 (zoom on the same player) are gone: they fail the cross-fade test.
Pulisic clip (5310 frames, 60 fps): hard cuts 524, 880, 1205, 1380, 1524, 1846 (USA logo sting wipes in), 1884 (sting ends);
dissolves 2804, 3360, 3796, 4225, 4586, 4948 (whole-clip form: 2802, 3357, 3791, 4229, 4585, 4946, the middle of each fade;
the per-frame form reports a few frames after it). False 0 (the whip pan at 651 is gone). Contact frames: live 273 in [0, 524),
front 2664 in [1884, 2802), side 3206 in [2802, 3357), low 3654 in [3357, 3791), in-goal 3912 in [3791, 4229).
Not checked: anything beyond these two clips; there is no labelled truth, only looking at frames.
Speed: per frame through ExecutionEngine.run about 500 fps (1080p decode included); InferencePipeline about 70 fps on a small
excerpt; the whole-clip block 0.2 s for 3699 frames at 320 px wide (decode excluded).
Known weakness: the frame-by-frame form reports a one-frame flash as one false cut (no look-ahead); the whole-clip forms do not.

## Memory between frames (frame-by-frame form), verified in tests/test_memory.py
State on `self`: works (lives with the compiled engine). Module-level variable: works but leaks across engines in the process.
`video_metadata` reaches the block when passed in the image dict. Built-in cache_set/cache_get, buffer and frame_delay all
work. InferencePipeline over a video file gives the same cuts as calling the engine per frame.

## Whole clip in one block (tests/test_batch.py, all run)
What works:
- A dynamic block gets ALL frames in ONE `run()` call: `accepts_batch_input: true` in the ManifestDescription (the image input
  is an ordinary `input_image` selector; the Workflow input is a plain `WorkflowImage`, and the caller passes a list of images).
  Counted: 1 call, 50 items for 50 frames. Order is preserved. Without the flag run() is called once per frame.
- ONE result from N inputs: add `output_dimensionality_offset: -1`. The engine then gives run() a Batch holding one Batch of the
  frames, so the code starts `clip = images[0]`. The run returns a plain dict (not a list) and the engine returns ONE result row.
  Outputs of kind `list_of_values` (a list of shots) carry the structure.
- Back to N: (a) a later per-frame block taking `$steps.w.order` as an input sees the whole list and can index it by
  `image.video_metadata.frame_number`; the clip-level scalar is repeated on every row. (b) Or keep offset 0 with
  `accepts_batch_input`: run() gets a flat Batch and must return a list of N dicts; the engine returns N rows. 
- Largest batch run locally (frames sent shrunk to 320 px wide, 166 KB each): 100 -> 740 MB peak, 500 -> 830 MB, 3699
  (Ronaldo) -> 1.6 GB, 5310 (Pulisic) -> 2.0 GB; 3699 at 640 px wide -> 3.5 GB; 500 frames at full 1080p -> 3.9 GB (so the
  full clip at 1080p, about 23 GB, is impractical: shrink before sending). Peak includes about 0.7 GB of Python and decode;
  the engine itself took 0.2-0.8 s in every case.
What does not:
- There is no video-file input kind in the engine (only WorkflowImage, WorkflowVideoMetadata, WorkflowParameter,
  WorkflowBatchInput); the caller (or InferencePipeline) decodes. A block cannot split a video file into frames itself.
- Whole-clip blocks need a caller that sends the frames as a batch; the hosted per-frame video path never does.
- Engine memory scales with clip length times frame size; no streaming.

The pattern to copy (camera solve per shot, replay sync, fit across time):
```
manifest: {"inputs": {"images": {"type": "DynamicInputDefinition", "selector_types": ["input_image"]}, ...params},
           "outputs": {"shots": {"kind": ["list_of_values"]}, ...},
           "accepts_batch_input": true, "output_dimensionality_offset": -1}
def run(self, images, ...):  clip = list(images[0]); ...; return {"shots": [...]}      # one dict
workflow inputs: {"type": "WorkflowImage", "name": "image"};  step: {"type": "MyBlock", "images": "$inputs.image"}
```
A downstream whole-clip block that needs per-shot frames can take the same image batch plus `$steps.cut.shots` (a step output with
`value_types: ["list"]`), both at clip level. Untested: a downstream block taking the clip-level result AND a second batch.

## Which form matches Roboflow's conventions
Read as precedent: `core_steps/transformations/byte_tracker/v3.py` (`self._trackers[video_identifier]`, fps from metadata),
`core_steps/analytics/velocity/v1.py`, `core_steps/fusion/frame_delay/v1.py` (reset when frame numbers go backwards),
`core_steps/fusion/video_clip_recorder/v1.py` (state per video, `last_frame_number`), `core_steps/models/roboflow/action_recognition/v2.py`
(uses `comes_from_video_file` and `total_frames` to flush the tail at the last frame of a file). All under
`roboflow_workflows/` in the venv. Every one runs frame by frame with state per `video_identifier`; none takes a whole clip.
So: stateful per frame matches their conventions and is the one I would propose as a built-in. Accumulate-and-finalise has a
precedent in the last-file-frame flush (action_recognition v2), but not for emitting a whole-clip result. Whole batch in one
call is supported by the engine but nothing built-in uses it.
Accumulate, checked: InferencePipeline fills `total_frames` for a video file and `frame_number` counts from 1, so
`frame_number >= total_frames` fires exactly once on the last frame (tested on the excerpt). For a live stream
`total_frames` is None and `comes_from_video_file` is false: the block never finishes (tested); use the frame-by-frame block there.

## Where custom Python blocks can run (public docs)
https://docs.roboflow.com/workflows/developer-guide/developer-guide/dynamic-python-blocks says local execution "only works in
your local deployment of `inference`" (switch: `ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS`), and that cloud execution exists on
Roboflow Serverless v2 in isolated containers where inputs and outputs must be serializable. Dedicated deployments: not mentioned.
UNKNOWN, untested: whether `self` state, or a whole-batch call, behaves on hosted/serverless. The installed block metadata
(Cache Get/Set, `prototypes/block.py`) warns that in-process state resets between calls on stateless or multi-replica HTTP runtimes.
