# Live: video in; shots, kick shots, contact frames and cameras out

```sh
KICK3D_KEYHELPER=http://127.0.0.1:8799 workflow/.venv/bin/python live/run.py VIDEO [--out DIR] [--contact direct|hybrid|decision|v2] [--cap 1.5]
python3 live/score.py live/out/<name>/events.jsonl fresh/<name>/truth/<name>.json     # scoring only; run.py never reads an answer key
```
Output: `DIR/events.jsonl` (default `live/out/<name>/`), contact frames `contact_<shot>.jpg`, accepted cameras drawn on the picture `camera_<shot>_<frame>_<method>.jpg`. `live/out/` holds footage: not in git.
## Events
One JSON object per line, on stdout and in the file. `t` = seconds since start. Frames count from 0 in decode order; a shot's end is inclusive; shots are numbered in time order and never renumbered.
- `cuts`: `partial` (true while scanning, one last false), `shots` [[start, end, start|cut|dissolve], ...], `frames_read`, `fps` (last one only)
- `pick`: `shot, picked, kind, description, why`. Kick shots come first; the others wait for one whole-video question.
- `contact`: `shot, frame` (null = not trusted), `confidence, method, why`
- `camera`: `shot, frame, accepted, camera` {position (m), rotation, focal (px), k1, size} for a 1920x1080 picture, or null; `score, method, choice, from_contact` (0, or -8 for the retry frame), `why`, `tried`
- `done`: `seconds, cost_usd, calls, usable_shots` (contact frame and accepted camera), `last_event_of_step`; `error` if it broke
## Time on 7fq5 (104 s, 10 kick shots)
| step | before | now: takes | now: last result at |
|---|---|---|---|
| cuts | 65 s (two detectors; ours 8.5) | 4 s | 4 s |
| picker | 61 s | 2 to 11 s a shot, all at once | 15 s (kick shots), 30 s (the rest) |
| contact | 244 s (3 runs a shot) | 10 to 20 s a shot, all at once | 33 s |
| camera | 302 s (34 frames) | 3 to 10 s if the first try is accepted, else 15 to 25 s | 55 s |
| **all** | about 11 min, $1.34 | | **55 s, $0.48** |

## Results
**7fq5 is a development clip from here on**: its answer key was used to choose settings. 4ow3 was run once, after everything was frozen, and nothing was changed afterwards.

| | 7fq5 before | 7fq5, last full run | 7fq5, final code (see note) | **4ow3, the one check** |
|---|---|---|---|---|
| cuts found / false | 14 of 14 / 0 | 14 of 14 / 0 | same | **15 of 15 / 0** |
| kick shots picked / false | 10 of 10 / 0 | 10 of 10 / 0 | same | **13 of 13 / 0** |
| contact on target / frames given | 4 of 10 / 4 | 8 of 10 / 10 | 9 of 10 / 9 | **11 of 13 / 11** |
| cameras accepted at the contact frame | 0 | 3 | 5 | **6 of 13** |
| usable shots | 0 | 3 | 5 | **6** |
| time, cost | 11 min, $1.34 | 55.3 s, $0.48 | 56 s replayed | **54.4 s, $0.73** (150 s video) |

Note: the final code has not had a full paid run on 7fq5 (the budget was spent). Its contact step was run three times on its own (9 of 10 on target each time; the wrong one, shot 5, is silenced by the confidence limit added afterwards). The rest is a replay with stored model answers and typical waiting times (`out/7fq5_replay_no_models`).
No hand-solved cameras exist for these two clips. All 6 accepted on 4ow3, and the 5 on 7fq5, lie on the painted lines by eye.

## Contact frame: methods compared (same 10 shots of 7fq5, all shots at once)
| method | on target / given | seconds | cost |
|---|---|---|---|
| frozen v2, bicycle-kick wording, run 1 of 3 | 4 / 4 | 244 (3 runs) | $1.17 (3 runs) |
| `v2`, wording changed to "the kick" | 6 / 8 | 36 | $0.40 |
| `decision`: Gemini Decision 2 coarse, then every frame | 7 / 9 | 29 | $0.27 |
| `hybrid`: decision coarse and fine, then Argon on 25 tiles | 9 / 10 | 40 | $0.41 |
| **`direct` (default)**: decision coarse, then Argon on about 48 tiles | 9 / 9 | 27 to 35 | $0.35 to $0.48 |

The decision model never missed the kick in the coarse pass (its jump came 0 to 45 frames late, never early), for under half a cent a shot. On single frames it is 1 to 4 frames off on small kickers, so Argon names the frame.

## Changed from the frozen settings
- Cuts: ours only, one pass; picking starts on a shot 1 s of video after it ends. Picker: same prompts and rule, short thinking; a shot with a visible kick is picked without waiting for the whole-video question (the old rule always kept those).
- Contact: one run, prompts say "the kick" instead of an overhead (bicycle) kick, the kicker is boxed in three frames and the crop follows him, answers under 0.85 confidence are not given.
- Camera: learned start first; classical and a retry 8 frames earlier only if refused. Same maths, about 7 times less computing (batched solver, two-stage scoring, caps on net lines).
- Camera acceptance, same limits: if the best camera came from detected lines, look for paint under it instead of refusing it unread; then try the next best (score 0.5 or more). On 104 old frames x 2 methods: 102 accepted, was 85. Where a hand camera exists, 2 of 85 accepted were clearly wrong (33 and 38 px, both classical on one Pulisic view; the learned method, tried first, is right there).

## Still slow or failing
- Cameras on close and low views (all 5 refused on 4ow3): too few lines in one picture. They also take the last 15 to 20 s.
- Contact: silent on 2 low, close shots of 4ow3; the 60 px kicker behind the goal on 7fq5. Model answers take 3 to 10 s each and vary.
- Building this cost $6.33 of outside models, over the $6 budget. Assumes a 105 x 68 m pitch, a 16:9 picture, and one main kick per shot.
