# Run log: 7fq5-PfVlCg, 2026-12-23, project commit bdffcee

No answer key was read, so nothing here says whether an output is right. Commands run from `run/` with `PYTHONDONTWRITEBYTECODE=1 KICK3D_KEYHELPER=http://127.0.0.1:8799`. V = the video path, PF = the project folder.

## Step 1, cuts: ran
- `uv run --offline code/step1/bench/run_detectors.py V --detectors ours transnetv2`. Own 8.5 s, TransNetV2 44.0 s on CPU, 65 s in all. Free.
- Own: 14 transitions (13 cut, 1 dissolve), so 15 shots. TransNetV2: 14 transitions. 13 are on the same frame. The dissolve is 5403 (own) against 5405.
- The shots passed on came from `contact_sheets.py` (step 2). Its cuts equal the benchmark's cuts here, though it fingerprints full-size frames and the benchmark 320 px ones.

## Step 2, picker: ran
- `PF/workflow/.venv/bin/python code/step1/pick/contact_sheets.py V` (12.7 s), `/usr/bin/python3 code/step1/pick/label_shots.py V` (48 s, after a free `--dry-run`), `PF/workflow/.venv/bin/python code/step1/pick/rank.py V` (0.2 s).
- 16 calls, no retries, $0.1668 (estimate $0.23).
- 10 of 15 shots picked: 1, 3, 4, 5, 6, 7, 8, 9, 10, 11. Dropped: 0, 2, 12, 13, 14.
- `rank.py` wrote `shortlist.jpg` (footage) beside its output; moved to `work/`.

## Step 3, contact frame: ran, no frame in run 1 for 6 of 10 shots
- `PF/.venv/bin/python code/contact/method_a.py --version v2 --runs 3 --cap 2.50` (after a free `--dry-run`). 4 min 4 s. 90 calls, no failed calls, $1.1686 (estimate about $1.20).
- 16 of 30 runs gave a frame, 14 said "no contact". 6 of 10 shots got at least one frame. 4 got a chosen frame (run 1).

| shot | run 1 (chosen) | run 2 | run 3 |
|---|---|---|---|
| 1, 4, 5, 8 | none | none | none |
| 3 | 1832 | 1833 | 1832 |
| 6 | none | 3067 | 3068 |
| 7 | 3253 | 3253 | 3253 |
| 9 | none | 4005 | 4007 |
| 10 | 4276 | 4275 | 4275 |
| 11 | 4739 | 4739 | 4739 |

- The box call ("a player performs an overhead (bicycle) kick") answered null in 24 of 30 runs; the script then uses the whole picture instead of a crop. With 3 large boxes, 27 of 30 fine steps saw the whole picture. On the development clips 0 of 31 stored box answers were null.
- Shot 1 (12 s): the coarse step gave 877, 515 and 777 in its three runs, at temperature 0.
- The picker's own rough contact guesses are in `result.json`; no step used them.

## Step 4, camera: ran, no camera at any chosen contact frame
- `code/autocam/make_frames.py` (34 frames; sequential decode and the project's seek gave identical pictures), `uv run --offline --no-project --python 3.12 --with torch ... python code/autocam/learned.py` (14.6 s, MPS), `PF/.venv/bin/python code/autocam/run_all.py all.json all` (4 min 47 s), `code/autocam/collect.py`. Free, no Roboflow calls.
- 34 frames tried in 6 shots: 4 accepted, 30 refused. No exceptions recorded.
- Around chosen contacts (shots 3, 7, 10, 11): 0 of 20 accepted, contact frames included. The learned method gave no camera on any of them. The classical one gave a camera with 0 markings confirmed.
- Shot 6 (contacts from runs 2 and 3, not chosen): accepted 3067 (classical, S 0.775), 3077 (learned, 0.894), 3097 (classical, 0.873). Refused 3037, 3057, 3068.
- Shot 9 (not chosen): accepted 4035 (classical, 0.687). Refused 3975, 3995, 4005, 4007, 4015; there the learned camera had 9 to 14 markings but failed the goal-frame limit (52 to 68%, limit 70%).
- 3067 was accepted and the next frame, 3068, refused.
- "0 markings confirmed" is also what the code prints when the best camera came from the line stage and not the paint search (`autocam/judge.py:33`). It does not mean no line was visible.

## Totals
$1.3354 of outside models, 106 calls. 0 Roboflow calls. About 11 minutes of run time.

## Assumptions that broke on a new clip
Broke, seen in this run:
1. The kick is an overhead (bicycle) kick: written into all three contact prompts, `contact/method_a.py:31, 39, 44`. The picker describes this kick as a curled left-foot shot. Prompts were not edited. The null boxes fit this, but no other wording was tried, so the cause is not proven.
2. Shots and hand contact frames are a fixed list of 11, `contact/common.py:13, 17-29, 35-41` (plumbing).
3. Every frame has a hand camera: `autocam/run_all.py:22-33`, `frames_list.py:7-9`, `post.py` throughout; clips fixed in `autocam/shots.py:10-12` (plumbing). No script goes from picker to contact to camera; each hand-over had to be written.
4. There is no rule for choosing one of three contact answers, `contact/summary.md` ("That rule was thought of after seeing the results").

Present in the code; effect on this clip not measured:
5. A "UEFA logo" box (x > 1640, y < 150) is ignored in the paint search, `ronaldo/cam2/paint.py:56, 125`. This clip is a FOX broadcast.
6. The rightmost picture columns are ignored: `autocam/lines.py:90`, `paint.py:55, 145` (1905), `autocam/assign.py:81, 91, 163` (1900).
7. Grass hue is fixed at 26 to 62 in the paint search, `ronaldo/cam2/paint.py:65`, while `autocam/lines.py` takes it from the picture.
8. The pitch is 105 x 68 m, `ronaldo/pitch.json:3-4` (Juventus Stadium).
9. The picture is 1920x1080, `autocam/assign.py:21` (C0) and others. True here.

## Plumbing or tuning? Left as is
- The fine window is 12 frames each side, `contact/common.py:32`: 0.2 s at 59.94 fps, 0.48 s at 25 fps.
- 36 coarse frames whatever the shot length, `method_a.py:35`: 20 frames apart in shot 1.
- A TransNetV2 run of 2 or fewer frames is a hard cut whatever the fps, `step1/bench/run_detectors.py:32`.
- My own choices, fixed in `plan.md` first: camera offsets of -30, -10, +10, +30 frames, and trying frames from runs 2 and 3.
