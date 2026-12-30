# One call to a Python block for every N frames of a streamed video

**Yes: on the hosted streaming route a Python block can be called once per N frames with those N frames in hand.** Measured 2026-12-28, eight sessions on
`video/4ow3pfN9g88/source.mp4` (1080p, 7519 frames), every one with the sandbox in us-east. Batching took the clip from 25-26 to 64-94 frames a second. It removes
most of the cost of the trip, not all of it.

```sh
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/batched_block/check_locally.py                 # no network
KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B experiments/cloud_video/batched_block/batched_stream.py --batch 32
pipeline/workflow/.venv/bin/python -B experiments/cloud_video/batched_block/batched_stream.py --table        # the sessions in out/
```

## The Workflow

`batched_block.json` is the definition as last sent (N = 64). The Workflow still runs once per frame; all steps but the last run on the worker.

1. `image_preprocessing`: shrink to 320 x 180.
2. `image_stack`: the last N pictures as JPEGs, newest first. At most 64.
3. `property_definition` and `buffer`: the frame number, and the last N of them. The stack carries no numbers.
4. `continue_if`: go on only if the frame number is a multiple of N. The conditions have no remainder operation, so it asks whether number / N equals the same rounded.
5. The Python block (`look_at_batch.py`): decodes the N pictures and answers.

On the other frames the block is not called and the output is empty. Those frames took the worker 8.5-9.2 ms, against 7.4 ms this morning for a Workflow with no
Python block, so a skipped block makes no trip.

All the stock steps are in the hosted service's own list of blocks (one call).

## Measured

In the order they ran, 15:54 to 16:08. Same Workflow for every N, also for N = 1.

| N | Frames a second | Trips a second | Frame with a trip (ms) | Frame without (ms) | In the block (ms) | JPEGs a trip (kB) | Frames answered |
|---|---|---|---|---|---|---|---|
| 1 | 26.3 | 26.4 | 38 | - | 0.7 | 10 | 1642 |
| 32 | 72.3 | 2.3 | 139 | 9.1 | 17 | 306 | 5615 |
| 8 | 75.1 | 9.4 | 43 | 8.7 | 4.0 | 77 | 5834 |
| 64 | 73.4 | 1.2 | 318 | 8.7 | 29 | 613 | 5696 |
| 1 | 24.9 | 25.0 | 37 | - | 0.6 | 10 | 1995 |
| 32 | 63.7 | 2.0 | 210 | 9.2 | 14 | 305 | 3968 |
| 8 | 73.4 | 9.2 | 43 | 8.5 | 3.4 | 76 | 5208 |
| 64 | 93.6 | 1.5 | 144 | 8.5 | 23 | 614 | 7248 |

- Milliseconds are medians, on the worker's clock, from taking a frame to taking the next. So "with a trip" also holds the frame's other steps, about 9 ms.
- In every session, up to the last full batch: no frame missing, repeated or out of order in the block, every trip full, no errors. The brightness of the decoded
  pictures fits the file best with no shift, so each number came with its own picture.
- kB are the JPEGs alone, before they are packed for the trip.

## What can be concluded

- **Batching is much faster here.** Both controls were slower than all six batched sessions, in turn and in the same region.
- **The cost does not go to zero.** Beyond a plain frame, the block cost about 29 ms a frame at N = 1 and 2 to 6 ms a frame in batches. A trip gets longer the more it
  carries. Decoding is 0.4-0.5 ms a frame of that; the rest was not taken apart. Sending the pictures is the likely part.
- **Which N is best is not known.** The two sessions at 64 gave 73 and 94. N = 8 gave nearly the same twice (75, 73) and waits the least.
- **Not known: a far region.** This morning's 98 ms (us-central) and 505 ms (us-west) a frame did not come up. A fixed cost for distance would be shared by N frames, but
  that was not measured. Nothing here lets us choose the region.

## What is lost

- The answer comes every N frames, and for the first frame of a batch N - 1 frames late.
- The frames after the last full batch never reach the block: up to N - 1. For this clip 7 at N = 8, and 31 at 32 or 64. The gate would need a second condition for the
  last frame number, given as an input.
- The pictures are JPEGs (quality 75) that the block must decode, without their video metadata.
- A rule that looks across a batch's edge still has to remember frames itself. This block keeps nothing, so memory between batches was not tested.
- At most 64 frames, a limit of `image_stack`.

## Limits

- No session went through the whole clip: each was held to 120 s, opening included. The worker stops some time before the limit it is given (`shutdown_reserve` in its
  code), which is why seven of the eight ended by themselves after 91 to 94 s.
- One clip, one width, one quarter of an hour.
- Used: 8 sessions (each also fetches relay addresses) and 1 other call.
