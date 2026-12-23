# Shot-cut detector as a Roboflow Workflow

## 1. What this is, and how to run it

It finds where a video changes shot: a cut (sudden jump) or a dissolve (one picture fading into the next).
A Workflow (Roboflow's chain of processing steps, here `cut_chunk.json`) judges runs of frames; a run is a block of consecutive frames.
`run_cloud.py` reads the video, shrinks frames to 64x36, sends overlapping runs, and merges the answers. Run from the project folder:

    workflow/.venv/bin/python -B cuts_cloud/run_cloud.py VIDEO --local     # open-source engine on your machine, no key
    workflow/.venv/bin/python -B cuts_cloud/run_cloud.py VIDEO --sandbox   # local, with an imitation of hosted image handling
    KICK3D_KEYHELPER=http://127.0.0.1:8799 workflow/.venv/bin/python -B cuts_cloud/run_cloud.py VIDEO   # hosted, costs credits
    workflow/.venv/bin/python -B cuts_cloud/eval.py                        # score all nine labelled videos

## 2. How well it does

A transition is a change of shot. A false alarm is one reported where there is none. Local engine, from `eval.md`.

| videos | transitions found | missed | false alarms |
| --- | --- | --- | --- |
| eight development videos, total | 114 of 122 | 8 | 10 |
| one unseen video (7fq5) | 14 of 14 | 0 | 0 |

The detector's settings were developed with the eight, so their score is not a fair test.
The standalone (non-Workflow) detector gives exactly the same transitions on all nine.

Where it fails, on the eight:
- Dissolves: 25 of 29 found. All four missed are in `6VGnwUTpIVg`.
- That video also has one other miss (the first 34 frames) and 7 false cuts.
- `PfofPAS4M2I`: 2 missed cuts, 1 false dissolve. `nQh0yHggxbQ`: 1 missed cut.
- `Y1YgnpYyQfc` and `pulisic-bicycle-kick`: 1 false cut each.

Frame numbers are in `eval.md`.

## 3. What works where

"Stateless" means the block remembers nothing between calls. Hosted means run on Roboflow's servers.

| | what | status and evidence |
| --- | --- | --- |
| a | The stateless design (this folder), as a Workflow on the hosted service today | Expected to work: hosted custom Python is supported (from Roboflow's public docs). We have NOT run it there. |
| b | A block that judges one frame at a time and remembers earlier frames on `self` (the Python object) | Works only on the engine run locally. From reading the source: hosted gives each call a new, empty `self` (`sandbox_like_hosted.py`). |
| c | A video file as a Workflow input | Needs a change to the engine. Prototype: `video_file_input.patch`, used by `run_video_file.py`. |

## 4. Suggestions for Roboflow

Source inspection indicates that hosted custom Python gets a new block object on every call. A block that keeps state on
`self` would then give different results hosted than locally, silently. We have not reproduced this on the hosted service. The ask:
- a documented block-lifecycle rule (when a block object is created and thrown away);
- a way to run locally in the same stateless mode as hosted;
- a supported way to give a block temporal context (a limited window of previous frames), rather than a promise of lasting objects.

The video-file patch is a prototype to start a design discussion, not ready to merge. A reviewer's objections:
- Memory: it holds every decoded frame at once, so long videos do not fit.
- A decode failure looks like the end of the file, so a video can be cut short silently.
- File paths are safe only for local use; a hosted service should take uploads or checked links.
- Tests are missing for broken files, unknown or variable frame rate, several inputs, and a full Workflow run.

Image handling, simulated (NOT a hosted run): hosted sends images to custom Python as JPEG, a lossy format (from reading the source).
Imitating that, on the eight development videos:

| frames sent as | found (of 122) | false alarms | unseen video |
| --- | --- | --- | --- |
| 64x36 | 112 | 9 | 14 of 14, none false |
| 160 pixels wide | 114 | 10 | 14 of 14, none false |
| 320 pixels wide | 113 | 9 | 14 of 14, none false |

Some frame numbers also shift; see `eval_sandbox*.md`.

## 5. Limits

- Only one unseen video. This is an early result, not proof it works on other footage.
- Labels (the answer key) for the eight videos were made by an AI model by eye; about a quarter were double-checked.
- Run on Roboflow's hosted service on 2026-12-23 (`hosted.md`): the unseen video gave the same 14 of 14 on the same frames; Pulisic gave the same 12 of 12 and 1 false alarm, with three transitions shifted by 1 to 4 frames, inside the scoring tolerance. The shifts come from the hosted path re-encoding pictures as JPEG; the local `--sandbox` mode reproduces them exactly. About 41 to 47 s per video (11 to 13 requests of 1.7 to 4.1 MB). Statements elsewhere in this file that it was not run hosted were written before that run.
- Run boundaries: identical results on all nine videos however the runs were cut (local engine; see `boundaries.md`).
