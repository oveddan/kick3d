# Frozen plan: 7fq5-PfVlCg through the clip-selection chain

Written before anything was run on this video. PF commit: `bdffcee`. All scripts are copies in `run/code/` (same folder layout; `workflow`, `tools`, `ronaldo`, `pitchcam`, `video` and `autocam/downloads` are links to the project). Edits to copies are in `changes.md`.
Video: `video/7fq5-PfVlCg/source.f299.mp4`. Frames 0-based, decode order.

## 1. Cuts
- Scripts: `step1/bench/run_detectors.py --detectors ours transnetv2` (its own `uv run` environment, offline, CPU) and `step1/pick/contact_sheets.py --shots cuts`.
- Own detector: `workflow/cuts/cut_clip.py:find_shots`, default settings (hist 0.25, grey 0.07, min shot 0.2 s, span 0.1 s, span hist 0.45, span grey 0.10, flash 0.1 s, blend 0.45).
- TransNetV2 (`transnetv2-pytorch==1.0.5`): threshold 0.5; a run of 2 or fewer frames is a hard cut at the frame after it (`run_detectors.py`, `results.md`). Comparison only.
- Output: transitions from both. The shots passed on are those `contact_sheets.py` writes to `shots.json`. It calls the same `find_shots`, but fingerprints full-size frames where the benchmark shrinks to 320 px first. Any difference is recorded.

## 2. Picker
- Scripts: `step1/pick/contact_sheets.py`, `label_shots.py`, `rank.py`. Model `google/gemini-4-argon`, temperature 0, prompts as in the file, cap $1.00 (default), no `--refine-contact` (the scored runs have none).
- Output: `shortlist.json`. A picked shot is every one with `in_shortlist` true (README: "candidate").

## 3. Contact frame
- Script: `contact/method_a.py --version v2 --runs 3 --cap 2.50` (defaults). Model `google/gemini-4-argon`, temperature 0, 36 coarse frames, fine window 12 frames each side, prompts as in the file.
- Output: up to 3 frames per picked shot.
- Choosing one: `contact/summary.md` fixed no rule in advance (it says the "any run" rule was thought of after seeing results). So: run 1's frame. If run 1 gives none, the shot has no chosen frame.

## 4. Camera
- Scripts: `autocam/learned.py` (PnLCalib, SV and MV weights), `autocam/run_all.py OUT all` (classical, learned). Limits in `autocam/judge.py`: P .75, goal .7, 5 markings, leave-one-out 6 px, position 8%.
- Combined rule from `autocam/post.py`: among accepted `learned_MV` and `classical`, higher score S (3 decimals), tie to learned; none accepted = refused. SV is run by the script on contact frames but is not in the rule.
- Frames: the chosen frame and offsets -30, -10, +10, +30, dropped if outside the shot. (The project's offsets came from where hand cameras existed, so they cannot be reused; these are mine.) Every other distinct frame found by any run is also tried, alone, marked "not chosen". If run 1 gave none, the first found frame gets the offsets, marked "not chosen".
- Frames are read by sequential decode, and compared with the project's seek.
- Output: accepted or refused per frame, method, score. A picture per accepted camera, drawn with `autocam/draw.py`.

## Cost estimate
Step 2: $0.012 a shot + $0.05. Step 3: about $0.12 a shot for 3 runs ($0.039 per run). Steps 1 and 4: nothing. No Roboflow calls. Total limit $4; step 3 is not started if the estimate would pass it.
