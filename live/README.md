# Live: video in; shots, kick shots, contact frames, cameras, joints and one 3D body out

```sh
KICK3D_KEYHELPER=http://127.0.0.1:8798 workflow/.venv/bin/python live/run.py VIDEO [--out DIR] [--contact direct|hybrid|decision|v2] [--cap 1.5]
KICK3D_KEYHELPER=http://127.0.0.1:8798 workflow/.venv/bin/python -B live/run.py --from-run DIR --out NEWDIR     # only joints and 3D, from a stored run: 3 s, no outside models
python3 live/score.py live/out/<name>/events.jsonl fresh/<name>/truth/<name>.json     # scoring only; run.py never reads an answer key
```
Output: `DIR/events.jsonl` (default `live/out/<name>/`), contact frames `contact_<shot>.jpg`, accepted cameras drawn on the picture `camera_<shot>_<frame>_<method>.jpg`. `live/out/` holds footage: not in git.
## Events
One JSON object per line, on stdout and in the file. `t` = seconds since start. Frames count from 0 in decode order; a shot's end is inclusive; shots are numbered in time order and never renumbered.
- `cuts`: `partial` (true while scanning, one last false), `shots` [[start, end, start|cut|dissolve], ...], `frames_read`, `fps` (last one only)
- `pick`: `shot, picked, kind, description, why`. Kick shots come first; the others wait for one whole-video question.
- `contact`: `shot, frame` (null = not trusted), `confidence, method, why`
- `camera`: `shot, frame, accepted, camera` {position (m), rotation, focal (px), k1, size} for a 1920x1080 picture, or null; `score, method, choice, from_contact` (0, or -8 for the retry frame), `why`, `tried`
- `joints`: `shot, frame, xy` (17 COCO joints, pixels of the video, or null), `conf, score, turn` (how the crop was turned), `crop, people` (how many could be him), `why, seconds`
- `body3d`: one per run. `verdict` good, rough or refused, `why, joints` (17 x metres, or null), `names, doubtful` (joints not to trust), `joint_views, joint_shots, spread_cm, n_views, views` (per view: used or why not, miss in px, cm and % of his height, names swapped, the joints used), `checks` (each with ok, value, limit)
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

## Joints and 3D (steps 5 and 6: `joints.py`, `body3d.py`, `finish.py`)
- **Joints.** As soon as a shot's camera is accepted, a square around the kicker's box goes to Roboflow's hosted stock RF-DETR keypoint model, upright and in three quarter turns, all at once. About 1 s a shot, free.
- **3D.** The views are compared to settle who the kicker is and which side is left. Then each joint is the point where the lines of sight meet. A view more than 15 cm off is dropped for that joint. The model's side names are checked against the face and the knees.
- **Verdict.** Good: every check passes. Rough: a check fails, and `why` says which. Refused: fewer than 2 views, or a body that cannot be right. No body model is fitted.
- "% of his height" takes him as 1.8 m tall at his distance from that camera.

| | Yamal (7fq5), stored run | Pulisic, hand-solved cameras |
|---|---|---|
| views with joints, used in 3D | 5 of 5, 5 | 5 of 5, 5 |
| verdict | rough: forearms 18 and 27 cm | rough: right leg drawn on the left leg, right wrist unsure |
| middle miss per view | 2.1 to 5.9 px, 1.8 to 4.7% of his height | 2.1 to 32 px, 1.5 to 5.5% |
| time added | 2.7 to 3.2 s | |
| against the hand-marked body, 12 joints | no 3D truth exists | median 8 cm, worst 80; left ankle 9, right (kicking) ankle 80 |

- **Yamal** has no 3D truth. The evidence: the misses above; the five cameras, each alone, put his hips within 28 cm of the body's; height from the limbs 1.66 m; ankles 13 and 18 cm above the grass.
- **Pulisic is upside down and the model fails on part of him.** Trunk, left arm and left leg are 3 to 9 cm off. The right arm (51, 44 cm) and the raised kicking leg (knee 61, ankle 80 cm) are wrong: most views draw that leg on the other leg, so the views agree on a mistake. The wrist, knee and ankle are marked doubtful. **The elbow, 51 cm off, is not.**
- **These numbers are optimistic.** The rules for people, sides and doubled limbs were developed on these same two kicks. No fresh clip has been tried.
- **Pulisic end to end** (one run, 52 s, $0.39): refused. Only the front view got both a contact frame and a camera. Three kick shots got no contact frame, two cameras were refused. Steps 5 and 6 added no time.
- With only 2 of the 5 Yamal views the body moved by 5 to 28 cm (median joint); with 3, by 2 to 9 cm, single joints up to 60. So with fewer than 3 views the verdict is never good.

Score it again: `workflow/.venv/bin/python -B live/score3d.py --hand`, or give it a run's `events.jsonl`.

To revisit: a camera accepted only on the retry frame (8 frames early) is not used for 3D; the kicking leg needs a better pose model or neighbouring frames; joints in the event are the best guess from one view, and the 3D step may choose another person or swap sides.

## Next: a 3D sequence through the kick (not built)
**A camera for every frame.** The simplest way: keep the solved camera at contact, and follow the background from frame to frame. These cameras stand still and only turn and zoom, so matching grass, lines and stands between neighbouring frames (players masked out) gives each frame's turn and zoom; position and lens stay fixed. Check every tenth frame against the painted lines, and stop the sequence where the lines no longer fit. This also gives the contact-frame camera when only the retry frame was solved.

**A time map between replays.** Contact is the shared zero. The simplest map has one unknown per replay, its speed, taken as constant for half a second around contact. Try speeds from 1/8 to 1 and keep the one at which the joints of all views meet best in 3D over that stretch. The live shot has speed 1 and sets the scale. Repeated or blended frames, common in slow motion, must be found first and left out. If the speed changes inside a replay, one number is not enough: cut the stretch shorter. The pose model must then run on every frame used (about 30 frames x 5 views x 4 turns = 600 calls); following left and right over time should also fix some of the side mistakes above.
