# The two pages

| page | start | open |
|---|---|---|
| Explorer: one prepared clip (Pulisic), every step | `python3 explorer/serve.py` | http://localhost:8780/ |
| Live: drop a video, watch results arrive | `workflow/.venv/bin/python -B explorer/serve_live.py` | http://localhost:8781/live.html |

Run both from the project folder. They can run at the same time. Both answer this machine only.

## Live page: run modes

Set the starting mode with `--mode`; the small menu under the drop zone overrides it for one run.

| mode | what runs | what is real |
|---|---|---|
| `replay` (default) | `replay.py` prints a stored run from `replays/` | The results. **The times of the 7fq5 replay are made up.** The page shows "REPLAY, staged times" |
| `cuts-live` | `cuts_cloud/run_cloud.py VIDEO --local` | Everything, for any video. Only the cuts; all shots arrive together at the end |
| `live` | `live/run.py VIDEO --out explorer/runs/ID` | Everything. Shows "live/run.py is not there yet" until that file exists |

- `--speed 2` plays replays twice as fast. `--live-python PATH` picks the Python that runs `live/run.py` (default: the one running the server).
- Replay works only on the video it was made from (matched by frame count and frame rate). An empty field plays the stored one.
- Every non-replay run is saved as `runs/ID/recorded.jsonl`. Copy it into `replays/` as `NAME.events.jsonl` to replay it with its true times (shown as "REPLAY"). If two replays match a video, the first by name plays.
- `python3 explorer/make_replay.py` rebuilds the 7fq5 replay from `fresh/7fq5/run/result.json`.

Video in: a dropped file (copied to `video/_dropped/`), a path, or a YouTube link (saved to `video/ID/`; a video already there is used again, shown as "saved copy"). mp4, m4v, mov, webm, mkv. There is no conversion: the browser must be able to play the file.

Keys: left/right = previous/next kick shot, space = play or pause, Esc = let the page drive again, N = new video. Clicking a shot or a thumbnail holds it; clicking again lets go. Reloading the page picks the run up again.

## Event format

One JSON object per line. `t` is seconds since the run started. Shots count from 0 (the page shows them from 1). Frames count from 0. Unknown steps are ignored.

```
{"t", "step": "cuts", "shots": [[start, end, kind], ...], "partial": true|false}   partial is optional; without it the cuts count as finished when the last shot reaches the end of the video
{"t", "step": "pick", "shot", "picked", "kind", "description"}                     one per shot
{"t", "step": "contact", "shot", "frame": N|null, "confidence", "method"}          one per picked shot
{"t", "step": "camera", "shot", "frame": N|null, "accepted", "camera": {...}|null, "score"}   one per picked shot; frame null = not tried
{"t", "step": "joints", "shot", "frame": N, "xy": [[x, y], ...]|null, "crop": [x0, y0, x1, y1], "seconds"}   one per accepted camera; or "frames": {"N": [[x, y], ...], ...}
{"t", "step": "body3d", "verdict": "good"|"rough"|"refused", "why": [...], "names", "joints": [[x, y, z]|null x 17]|null, "doubtful": [names], "views": [{"shot", "frame", "used", "xy", "miss_px"}], "seconds"}   one per run
{"t", "step": "body3d", "shot", "frames": [N, ...], "xyz": [[[x, y, z] x 16], ...], "ball": [[x, y, z], ...]}   ball is optional
{"t", "step": "body3d_seq", "verdict", "why", "times": [s from contact], "joints": [[[x, y, z]|null x 17], ...]|null, "kicking_foot", "reference_shot", "views": [{"shot", "used", "frames": [N|null, ...], "cameras": [[14 numbers]|null, ...]}]}   optional, after body3d; "body3d_seq_started" before it
{"t", "step": "done", "seconds", "cost_usd", "usable_shots": [...]}
```

`camera` is `{position, rotation (or R), focal, k1, size}`. Joints are pixels of the full picture: 17 (COCO), 12 (COCO without the face) or 16 (this project's order). `live/run.py` sends `joints` with `xy` and the `body3d` with a `verdict` (all fields: `live/README.md`). The forms with `frames`, for many moments, are a proposal and were tested with made-up events only.

With these events the page draws the joints (green) and the 3D body put back into the picture (pink) on each solved camera's frame, with the kicker enlarged in a corner. The right panel shows the 3D body, the verdict and the number of views; dashed limbs are doubtful. A run without them looks as before.

With `body3d_seq` the right panel plays the kick six times slower than life, in a loop, with pause and a scrub bar; the kicking foot leaves a yellow trail. The big picture shows the same moment with the 3D body on it; a click on a kick shot shows that view. A refused sequence only adds its reason.

The address after `#` opens a run only while the server that ran it is still up: runs are kept in memory. To see a stored one later, copy its `recorded.jsonl` into `replays/`.

 To add a step, add a handler to `HANDLE` in `live.js`.

The server adds its own events: `upload`/`download` (percent), `video`, `started`, `error`, `end`.

## Read the replay with care

- The cameras passed the pipeline's own checks. Nobody checked them against a hand-solved camera.
- Contact frames are run 1's answer, or the first of 3 runs that gave one (shots 7 and 10 on screen).
- Shot 10's camera is 30 frames after its contact, so it is not counted as usable for 3D. "Usable" in this replay means a contact plus an accepted camera within 2 frames of it.
- "No contact" means no camera was tried there.
