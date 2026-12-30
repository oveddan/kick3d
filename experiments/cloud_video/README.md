# Timing Roboflow's two current cloud video APIs

The earlier numbers (`experiments/cloud_video/video_streaming_api/README.md`) came from the API that
Roboflow now calls legacy. These two tests are for the same saved Workflow, `kick3d-stream-timing` in
`3d-sports`, on the APIs that replace it.

- **Cloud Jobs, 2026-12-28: fails on the clip as it is (AV1), works on an H.264 copy, slowly.**
- **Cloud Streaming: never run, and it cannot run now.** The key helper no longer forwards its
  calls: they would let any caller cancel, or read the results of, any streaming job in
  the workspace, or start one on any connected source.

| Script | API | What it does |
|---|---|---|
| `cloud_jobs_test.py` | Cloud Jobs, for stored files | uploads the clip, runs one job on every frame, fetches the results |
| `buffer_memory_test.py` | Cloud Jobs | the same job on a Workflow that keeps the frame before in the Buffer and Cache blocks |
| `cloud_streaming_test.py` | Cloud Streaming, for live sources | never run, only `--dry-run` works |

## Run

```sh
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/cloud_jobs_test.py --dry-run          # prints every request, sends nothing
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/cloud_streaming_test.py --dry-run

export KICK3D_KEYHELPER=http://127.0.0.1:8797       # it starts at most 5 jobs
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/cloud_jobs_test.py
```

Results go to `out/` (not in git), without tokens or signed addresses.

- The video and the result files go straight to and from the signed storage addresses that
  Roboflow answers with, without the key.
- A Cloud Job may process for at most 3600 s. The helper has no call that stops one; the app does.
- Should Cloud Streaming be taken up again: a streaming job is billed until it is cancelled, and it
  needs a source that is already connected. A file can only be one through Roboflow's connector
  program, which loops it, and live processing can skip frames. So its speed is
  bounded by the clip's 50 frames a second and is not a measure of how fast a file can be processed.

## Cloud Jobs, 2026-12-28

- **The clip as it is (AV1): no results.** Jobs `kick3d-9c917e1d` and `kick3d-bccff628` stopped 31 s after the stage started. Their logs: "Video has no results to publish after 0 errors".
- **An H.264 copy** (`copy_as_h264.py`, 262 MB, same 7,519 frames): job `kick3d-03ac901b` finished, on the same Workflow and settings. So most likely AV1 is what this route cannot take
  (the copy also has a new container).
- **The block does not reliably remember the frame before.** From frame 1350 the calls were shared between two sandboxes, in us-west and us-east, each with its own memory. At 6,165 of 7,518 steps
  the frame before had gone to the other one. A cut finder that compares neighbouring frames in the block's memory cannot be trusted here.

## Results

| | Cloud Jobs | Cloud Streaming (never run) |
|---|---|---|
| Date | 2026-12-28, H.264 copy | |
| Wall time, start to finish | 1803 s | not applicable |
| of which upload / ingest / job / fetching | 8.4 s / 0.3 s / 1793 s / 1.5 s | not applicable |
| Frames back, of 7,519 | 7,519 | not applicable |
| Once each and in order | yes | |
| Results a second | 4.5 | |
| Time from frame to frame, middle and worst | 166 ms, 3.1 s | |
| `latencyMs`, middle and worst | not given | |
| Gaps and frames left out | | |
| Python block's own `ms`, middle and worst | 0.15, 29.5 | |
| Block remembered the frame before | no, two sandboxes | |
| Credits, from the job's `billing` | 1.50, all for Python: 751.9 s, which is 0.1 s a frame | |

## Can the Workflow itself remember the frame before? (Buffer and Cache blocks)

**Result, 2026-12-29, one Cloud Job (1,515 s): yes. The Buffer block and the Cache blocks each held the previous frame at 7,518 of 7,518 steps, although the two Python blocks ran in more than nine sandboxes in two regions; the variable inside the Python block was right at 634 of 7,518. A hosted Workflow on Cloud Jobs can find cuts by comparing neighbouring frames, at about 5 frames a second and 3.0 custom-Python credits for this clip, against 12.6 s on this machine.** The paragraph below was written before the run.

**Status, 2026-12-29: right on this machine, not yet run on Cloud Jobs.** The key helper that was
running refused the Cloud Jobs calls (HTTP 403), and no job was started. The Workflow is saved as `kick3d-buffer-memory` in
`3d-sports`; it cannot be changed from here.

Roboflow's suggestion: one pipeline runs a whole video job, so state held by the Workflow should
last, even when the Python blocks run in changing sandboxes.

```
frame -> shrink -> measure (Python) -> buffer, length 2 --> compare (Python) -> cache set
              \--------------------> cache get ----------/
```

- `measure` (`measure_block.py`) gives the frame number, mean brightness and region. For comparison
  it also keeps the frame before in a variable, as the block of 2026-12-28 did.
- `compare` (`compare_block.py`) keeps nothing: it is given the frame before by the buffer and by the cache.
- Cache get always runs before cache set within a frame, because the set stores what `compare`
  returns and `compare` needs the get. The blocks alone would not ensure that. Between frames, both ways need the frames to be run one after the other.

```sh
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py local   # no calls
export KICK3D_KEYHELPER=http://127.0.0.1:PORT      # must allow a job on kick3d-buffer-memory
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/buffer_memory_test.py job     # billed
```

How often each memory held frame N-1:

| | This machine, first 400 frames | Cloud Jobs, 7,519 frames |
|---|---|---|
| Variable in the Python block | 399 of 399 | 634 of 7,518 (2026-12-28, other Workflow: 1,353 of 7,518) |
| Buffer block | 399 of 399 | 7,518 of 7,518 |
| Cache blocks | 399 of 399 | 7,518 of 7,518 |
| Once each and in order | yes | yes, 7,519 rows |
| Wall time, results a second, credits | not comparable | 1,515 s, 4.96, 3.01 for two Python blocks (2026-12-28, one Python block: 1,803 s, 4.5, 1.50) |

The local run has one process and one frame at a time, so it shows that the definition is right,
not that it holds on Cloud Jobs. **Can a hosted Workflow on Cloud Jobs find cuts by comparing neighbouring
frames, and at what speed and cost? Not known until the job has run.**

A job may process for at most 3600 s. With one Python block a frame, the first to the
last frame took 1,675 s; if a second block doubles that, this job comes close to the limit.
