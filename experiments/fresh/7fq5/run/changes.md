# Changes to copied scripts (nothing in the project's own files was edited)

Layout: `run/code/` mirrors the project so scripts find their neighbours. `workflow`, `tools`, `ronaldo`, `pitchcam`, `video`, `autocam/downloads` are links to the project; the scripts' output folders (`pred`, `out`, `sheets`, `work`) are links into `run/`.

Edited copies:
- `contact/common.py`: this video added to `VIDEOS`; `shots()` reads the picker's shortlist instead of the hard-coded 11 shots with hand frames. Reason: clip list; there are no hand frames.
- `contact/method_a.py`: "(hand N)" dropped from one print line. Reason: no hand frame.
- `autocam/shots.py`: this video added to `VID`. Reason: clip list.
- `autocam/run_all.py`: the comparisons with the hand camera removed (`vs_hand`, `hand_score`, `hand_on_same_paint_px`, and the `hand()` lookup). Reason: no hand camera. The search, refinement and `judge` are untouched.

New files:
- `autocam/make_frames.py`: replaces `frames_list.py`, which needs hand cameras. Lists the frames named in `plan.md` and saves them by sequential decode.
- `autocam/collect.py`: replaces `post.py`, which needs hand cameras, the SAM 3 run and player marks. Copies post.py's one-line combined rule, writes `result.json`, draws accepted cameras with the unchanged `draw.py`.

Copied unchanged: `step1/bench/{common,run_detectors}.py`, `step1/pick/{common,contact_sheets,label_shots,rank}.py`, `autocam/{assign,lines,judge,learned,learned_solve,evaluate,draw}.py`.
