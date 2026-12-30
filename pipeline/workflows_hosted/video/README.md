# A whole video file through a hosted Workflow

`stream_test.py` sends one clip with Roboflow's own SDK (`inference_sdk.webrtc`, `VideoFileSource`) to a hosted worker, which runs a Workflow on every frame.
`cuts_stream.py` does the same with our cut finder. Both ran against Roboflow on 2026-12-28.

```sh
KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/video/stream_test.py [CLIP] [--max-seconds 900] [--width 320] [--acks] [--bare]
KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/video/cuts_stream.py [CLIP] [--stored SHOTS.json] [--max-seconds 600]
```

The helper must have been started after 2026-12-28, when the video call was added. The default clip is `video/4ow3pfN9g88/source.mp4` (55 MB, 7519 frames, 1080p).

## What holds

- The file goes in whole. The Workflow runs once per frame. In the six sessions with a Python block no frame that came back was missing, repeated or out of order; `--bare` cannot tell.
- A Python block remembers the frame before in a variable of its code. Not on `self`.
- No pictures come back, only the block's answer. That was so from the first run.

## Speed

| Run, on the default clip | Answers a second | Session open after (s) | Whole clip (s) |
|---|---|---|---|
| As the SDK does it: 1080p to the block, each frame waits for word that the last answer came (`--acks --width 0`) | 7.9 | 46 | not finished: 6604 frames in 900 s |
| Not waiting for that word (`--width 0`) | 15.1 | 37 | not finished: 2236 frames in 200 s |
| And shrunk to 320 wide first by Roboflow's resize step (the default) | 41.3 | 40 | **234** |
| And no Python block at all (`--bare`) | 134.5 | 43 | **107** |

**What costs the time is the trip to the Python block.** It runs in a sandbox apart from the worker, and every frame is sent there. Without it the worker takes a frame every
7.4 ms; with it, 24 ms at best, though the block itself needs under 1 ms.

**The trip varies more than the settings do.** The cut finder sends pictures of the same 320 wide, and its three sessions ran at 2.9, 10.1 and 2.0 answers a second. In the
last two the sandbox said where it was: us-central, 98 ms a frame, and us-west, 505 ms a frame, with 0.4 and 0.5 ms spent in the block. Distance is the likely reason; where the
worker was is not known, and two sessions do not prove it. So the first three rows, one run each with the place not recorded, do not show how much either setting gives.
`stream_test.py` now records the place. Nothing in the call lets us choose it that we have tried.

A session took 14 to 82 s to open, 37 to 48 s in five of seven. Whether that is a cold start was not separated from the rest of the connecting.

## Cutting into shots

`cuts_block.py` keeps the fingerprints of the last frames and calls the cut finder of `pipeline/workflows_run/hosted/kick3d-piece-cuts.json` unchanged on the few round the frame being
judged. It answers a few frames late, since the rule looks ahead.

- **On this machine, no network:** the same cuts as the laptop on all 7 clips. With the JPEG trip imitated, 6 of 7 the same; on the Pulisic clip one cut is a frame early
  (3356 for 3357), as in the piecewise Workflow.
- **Hosted: no clip has finished**, so there is no hosted list of shots for a whole video yet. Up to where each session got, the cuts were the laptop's, to the frame:

| Session | Frames | Cuts so far (the first shot counted) | Answers a second | Ended |
|---|---|---|---|---|
| `4ow3pfN9g88`, first version of the block | 581 of 7519 | 2 of 16 | 2.9 | our limit, 400 s |
| `4ow3pfN9g88` | 5622 of 7519 | 13 of 16 | 10.1 | the connection closed after 578 s, our limit was 600; reason not known |
| `RNVDMLhgVbk` (De Bruyne) | 191 of 1355 | 2 of 11 | 2.0 | our limit, 160 s |

The piecewise Workflow does `4ow3pfN9g88` in 15.7 s (`pipeline/workflows_run/cuts.json`) and stays the one to use.

Not tried: fewer trips, by letting Roboflow's `image_stack` step collect frames and calling the block once for many.

## How it goes

Two calls through the helper (relay addresses, then the session), which adds the key. The file and the answers then travel straight between this machine and the worker, without
a key. "Seconds to upload" is until the last piece is handed over; up to 256 kB may still be on its way.

The worker holds each frame until the answer before is acknowledged; how many it may run ahead is set on its side. Without `--acks` this side never sends that word, and the
worker then does not wait. It still runs every frame.

Cost: two calls against the helper's cap, and worker time. The script names no plan; the installed worker code then takes `webrtc-gpu-small`. The price is not in the code.
`--max-seconds` stops both sides.
