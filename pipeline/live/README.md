# Live: video in; shots, kick shots, contact frames, cameras, joints and one 3D body out

```sh
KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python pipeline/live/run.py VIDEO [--out DIR] [--contact direct|hybrid|decision|v2] [--cap 1.5]
KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/run.py --from-run DIR --out NEWDIR     # only joints and 3D, from a stored run: 2 to 5 s, no paid models
pipeline/workflow/.venv/bin/python -B pipeline/live/vitpose_server.py      # only for --pose vitpose (or KICK3D_POSE=vitpose): start it before the demo, stop it with Ctrl-C
python3 pipeline/live/score.py pipeline/live/out/<name>/events.jsonl experiments/fresh/<name>/truth/<name>.json     # scoring only; run.py never reads an answer key
```
Output: `DIR/events.jsonl` (default `pipeline/live/out/<name>/`), contact frames `contact_<shot>.jpg`, accepted cameras drawn on the picture `camera_<shot>_<frame>_<method>.jpg`. `pipeline/live/out/` holds footage: not in git.
## Events
One JSON object per line, on stdout and in the file. `t` = seconds since start. Frames count from 0 in decode order; a shot's end is inclusive; shots are numbered in time order and never renumbered.
- `cuts`: `partial` (true while scanning, one last false), `shots` [[start, end, start|cut|dissolve], ...], `frames_read`, `fps` (last one only)
- `pick`: `shot, picked, kind, description, why`. Kick shots come first; the others wait for one whole-video question.
- `contact`: `shot, frame` (null = not trusted), `confidence, method, why`
- `camera`: `shot, frame, accepted, camera` {position (m), rotation, focal (px), k1, size} for a 1920x1080 picture, or null; `score, method` (learned, classical, or carried: found on another frame of the shot, `solved_at` frames from contact), `choice, from_contact` (always 0 now), `why`, `tried`
- `joints`: `pose, pose_name` (the model that answered), `pose_note` (why it is not the one asked for, or null), `shot, frame, xy` (17 COCO joints, pixels of the video, or null), `conf, score, turn` (how the crop was turned), `crop, people` (how many could be him), `why, seconds`
  - toes: `left_toe`, `right_toe` (pixels, or null), `toe_conf`, `toe_note` (why there are none), `toe_seconds`
- `body3d`: one per run. `verdict` good, rough or refused, `why, joints` (17 x metres, or null), `names, doubtful` (joints not to trust), `joint_views, joint_shots, spread_cm, n_views, views` (per view: used or why not, miss in px, cm and % of his height, `naming`: as named, whole body, arms or legs swapped, the joints used), `pose, pose_name, naming` (how sure left and right are: for arms and for legs the `margin`, the `runner_up` views, the joints that are `unsure`), `checks` (each with ok, value, limit)
  - toes: `left_toe`, `right_toe` (metres, or null; in `views` pixels), `toes` (left, right: views used, spread, metres from the ankle, `doubtful` if its ankle is, why there is none), `foot_direction` (left, right: unit `vector` from ankle to toe, `heading_deg`, `up_deg`)
- `body3d_seq`: see step 7. Toes: `left_toe`, `right_toe` (one per time), `toe_views`, `toe_note`, `kicking_foot_at_contact` (direction as above, `speed`, `leading_part`)
- `ball`: after the sequence. `verdict, why, radius` (m), `contact` {position, from_ankle_cm, from_toe_cm (kicking foot), nearer, toe_from (`sequence`, or `body at contact` if the sequence has no toe at that instant), n_views, miss_cm} or null, `launch` {use (false: do not show it), speed_ms, speed_kmh, give_ms, start, velocity} or null, `track`, `views` (`xy` and `flight` in pixels of a 1920x1080 picture, whatever the video's size), `calls, seconds`, `finder` (sam3, detector or both), `detector_calls`, `sam3_calls`, and for `both` `backup` {fired, views, everything, failed, detector_failed}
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
- Camera: learned start first; if refused, the classical search and, at the same time, other frames of the same shot (`cam/elsewhere.py`, since 2026-12-24; measured in `cameras.md`). Before that: a retry 8 frames earlier, which never gave a camera in the seven stored runs. Same maths, about 7 times less computing (batched solver, two-stage scoring, caps on net lines).
- Camera acceptance, same limits: if the best camera came from detected lines, look for paint under it instead of refusing it unread; then try the next best (score 0.5 or more). On 104 old frames x 2 methods: 102 accepted, was 85. Where a hand camera exists, 2 of 85 accepted were clearly wrong (33 and 38 px, both classical on one Pulisic view; the learned method, tried first, is right there).

## Still slow or failing
- Cameras on close and low views: too few lines in one picture. Other frames of the shot now rescue some (4 of 28 refused on seven clips, `cameras.md`); most stay refused. They also take the last 15 to 20 s.
- Contact: silent on 2 low, close shots of 4ow3; the 60 px kicker behind the goal on 7fq5. Model answers take 3 to 10 s each and vary.
- Building this cost $6.33 of outside models, over the $6 budget. Assumes a 105 x 68 m pitch, a 16:9 picture, and one main kick per shot.

## Which pose model, and left and right (2026-12-23)
`--pose rfdetr` (default, hosted), `--pose vitpose` (ViTPose+ huge, on this machine) or `--pose ours` (RF-DETR Pose fine-tuned on our pictures, hosted; its events say `ours`, "RF-DETR Pose, fine-tuned"). If the ViTPose service or our model does not answer, the `joints` event says so and stock RF-DETR is used. The toes, and every joint of step 7, come from the ViTPose service whichever is chosen. `--motion-pose ours` takes step 7's joints from our model instead (not the toes): slower, and on Lamine Yamal its legs cross, so it is off (`motion_pose.md`). `ours-c` is a later training; its legs cross too. `--sides window` settles left and right from all views over the whole window and mends most of this; off by default (`motion_sides.md`). All three on every stored run: `pose_models.md`.

On the page, a live run has a small select for this; the server starts it at `KICK3D_POSE`. The measurements below are from before `ours`.

**Left and right.** For each view step 6 tries the names as given, all swapped, arms swapped and legs swapped, in every combination (1024 for 5 views). The smallest miss wins. Near ties (within 1 joint in 1 view) go to the more human body. If a near tie would move a joint by over 10 cm, that joint is doubtful and the verdict is rough. A body mirrored in every view fits just as well, so face, knees and the model's names decide that; if they do not agree, `why` says "left and right may be mirrored".

| Pulisic, 12 joints against the hand-marked body, cm | median | worst | left ankle | right (kicking) ankle |
|---|---|---|---|---|
| RF-DETR, step 6 before | 8 | 80 | 9 | 80 |
| RF-DETR, new search | 6 | 86 | 2 | 86 |
| ViTPose, names as given | 5 | 11 | 5 | **2** |
| ViTPose, new search | 5 | 11 | 5 | **2** |

| Yamal, no 3D truth | verdict | forearms, cm | middle miss per view, % of height |
|---|---|---|---|
| RF-DETR, step 6 before, stored run | rough: forearms | 18, 31 | 2.3, 2.7, 3.1, 4.3, 3.4 |
| the same, model asked again | good | 21, 21 | 1.7, 2.2, 3.0, 3.4, 4.9 |
| RF-DETR, new search | rough: left wrist, left ankle | 28, 29 | 2.6, 2.4, 3.6, 2.9, 3.7 |
| ViTPose, names as given | good | 22, 25 | 1.7, 2.8, 2.4, 4.5, 6.4 |
| ViTPose, new search | rough: right knee and ankle unsure | 24, 26 | 1.6, 2.6, 2.9, 4.0, 3.5 |

- **The gain comes from the model, not from the search.** The search cannot repair RF-DETR's kicking leg: the leg is drawn in the wrong place, not only misnamed. With ViTPose the search and the old step 6 give the same Pulisic body.
- **The search itself works** on made-up joints (the hand-marked body with random swaps and noise): right in 30 of 30 with 1.5 cm noise, 29 of 30 with 4 cm.
- **The margin is often small**: in 5 of 8 cases (arms and legs, 2 clips, 2 models); in 3 of those a joint would move by over 10 cm. For ViTPose: Pulisic arms (harmless) and Yamal legs.
- On Yamal, ViTPose is rough only because of the new left and right check. Views 6 and 8 cannot tell the legs apart; the other naming moves the right ankle 15 cm.
- **The box matters.** On Pulisic the box comes from the hand marks. With its edges moved at random by 8% (19 tries) the median stays 3 to 6 cm and the kicking ankle 2 to 6 cm. The worst joint reached 43 cm; in the 11 tries where we looked at which, it was the right wrist, up to 37 cm and marked doubtful. In a 20th try a joint was lost. On Yamal, 3% changes the verdict back and forth.
- **Time for 5 crops:** ViTPose 0.6 to 1.0 s, about 0.12 s a crop, each looked at twice (upright and turned 180 degrees). RF-DETR took 1.3 to 3.0 s. The service loads in 5.5 s with the weights in the disk cache.

**Why ViTPose runs locally, and what a Roboflow Workflow would need.** No Workflow block that runs ViTPose is used or known here. It needs torch, a 3.6 GB set of weights and a player box, and its Python packages do not fit in the pipeline's environment, so it is a small http service beside it. In a Workflow it would need a model block that takes a picture and boxes and returns keypoints with confidence, on a machine with a GPU; the weights loaded once and kept; and a turned second look. A custom Python block that calls a service like this one would be the short way there.

Score again: `pipeline/workflow/.venv/bin/python -B pipeline/live/compare_pose.py` (with the service running). It keeps the models' answers in `out/pose_answers/`; delete them to ask again.

To revisit: near ties could lean towards ViTPose's own names; quarter turns; the model's second answer only when he is tipped over; whether elbows bend the right way is not checked, only that they do not fold shut.

## The ball (step 8: `ball.py`, method and accuracy in `ball.md`)
On with `--sequence`; `--no-ball` or `KICK3D_BALL=0` turns it off, `--ball` or `KICK3D_BALL=1` on. It asks SAM 3 at Roboflow through the key helper (about 66 calls). It starts after `body3d_seq` is out. If it fails, or takes over 30 s, the event says refused and the run ends as usual. `--ball-finder detector` asks our own quicker detector instead, `--ball-finder both` the detector first and SAM 3 where it fails; the default stays `sam3` (seven clips compared in `ball_finder.md`). `--ball-centre circle` fits a circle to the mask's edge for the ball's place; it changed no verdict, so the default stays `centroid` (`ball_centre.md`). Without the sequence it gives the contact position only.
Yamal, stored run: good, 4 of 5 views, 25.1 m/s, ball centre 16 cm from the kicking toe and 32 cm from the ankle. It added 5.0 s; joints, toes, sequence and ball together took 22.9 s.

## Toes (2026-12-23)
One point per foot, the tip of the boot: the big toe of ViTPose++ huge's 133-point head (`pipeline/vitpose_wholebody/`), served by `vitpose_server.py` at `/toes`. It uses the backbone already in memory, so only a small head is added; start-up takes 8 s instead of 6. The 17 body joints are unchanged, to the last digit. A service started before this change, or no service, gives no toes and a `toe_note`.
- **At contact** each crop is looked at upright and turned, and the surer look is kept. **In the sequence** the way ViTPose+ huge settled on is used, once, 16 crops at a time. On the 36 hand-marked pictures: 2.4% of his height and 8 clear misses of 60, against 2.5% and 8.
- **A toe has the side of the ankle it hangs on**, in the picture and in 3D, whatever the model calls it.
- **Dropped** if two views do not agree, if it is not 0.12 to 0.30 m from the ankle, or if it is over 0.10 m below the grass.
- **`leading_part`** says which side of the kicking foot goes first at contact (toe, heel end, laces, sole, inside, outside), from the foot's own movement. It does not know where the ball is. Null if the foot is in line with the shin, or was not seen just before.

| Pulisic | toes | ankles |
|---|---|---|
| one body at contact, cm from the hand-marked body: left, right (kicking) | 3, 11 | 5, 2 |
| sequence, our cameras, middle cm: left, right | 4.7, 6.4 (worst 16, 30) | 1.7, 2.5 (worst 4, 5) |
| sequence at contact, cm: left, right | 1.5, 14.7 | 1.3, 3.3 |
| 3D drawn back on the hand marks, middle % of his height | 3.7 (6 of 48 over 10%) | 2.2 (none of 55) |

- **Yamal**, no truth: at contact both toes in 5 of 5 views; in 3D left (kicking) at 41 of 46 instants, right at 46 of 46.
- **The kicking foot is the weak one near contact**: blurred, with few views. On Pulisic it is missing at 3 instants just before contact, and its compass direction there is wrong (the foot points almost straight up; the upward angle is right).
- The limits (confidence 0.20, 0.15 m between views) were chosen on Pulisic, the clip they are scored on.
- **Time**: about 1 s more on the stored run (three pairs of runs: +1.0, -0.2, +2.7). The 120 sequence crops take 4 to 5 s, but while the speeds and the 3D are worked out.

## Joints and 3D (steps 5 and 6: `joints.py`, `body3d.py`, `finish.py`)
This section was measured with RF-DETR and the step 6 before the new search.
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

Score it again: `pipeline/workflow/.venv/bin/python -B pipeline/live/score3d.py --hand`, or give it a run's `events.jsonl`.

To revisit: the kicking leg needs a better pose model or neighbouring frames; joints in the event are the best guess from one view, and the 3D step may choose another person or swap sides.

## A 3D sequence through the kick (step 7: `sequence.py`, `cam/ptz_track.py`; 2026-12-23)
Off by default, because it adds 17 to 29 s on this shared machine (the limit set was 20 s). Turn it on with `--sequence` or `KICK3D_SEQUENCE=1`. It needs `vitpose_server.py`, whatever model step 5 uses. On a stored run: `pipeline/live/run.py --from-run DIR --out NEWDIR --pose vitpose --sequence`.

It covers 0.5 s before to 0.25 s after contact. From the contact camera it follows the background from picture to picture; position and lens stay fixed. The last picture on each side is checked against the painted lines with the chain's accept rule; an accepted check pulls the cameras onto the lines, a check that does not pass changes nothing. Joints: every picture within 6 of contact, one in three further out. Each view gets one speed and a small shift of its contact, those at which the views meet best in 3D; full speed is kept unless another speed fits 5% better. Two shots from the same camera position count as one view. An instant seen by one view only is not computed. The verdict is good, rough or refused, with reasons.

The event: `body3d_seq` with `verdict, why, times` (s from contact), `joints` (17 per time, metres or null), `n_views` per time, `kicking_foot, foot_speed, peak_foot_speed, reference_shot, checks, seconds`, and `views`: `shot, used, why, speed, speed_range, shift, miss_cm, camera`, and per time `frames` and `cameras` (position 3, rotation 9, focal, k1). `body3d_seq_started` comes before it.

**Pulisic, 5 views, against the hand-marked body** (`score_seq.py`; that body is itself an estimate). Started from the hand-checked cameras at contact and the chain's own contact body.

| | true cameras and times | our cameras and times |
|---|---|---|
| 12 joints: middle / 9 in 10 / worst | 4.5 / 10 / 27 cm | 4.4 / 10 / 33 cm |
| kicking ankle: middle / worst | 2.4 / 13 cm | 2.4 / 5 cm |
| fastest kicking ankle (truth 10.2 m/s) | 10.6 | 10.7 |

Our cameras against the hand-checked ones, middle error on pitch points: front 0.4 px, goal 0.1, live 0.1, side 0.5, low 2.4 (worst 5.2). The low and goal views never passed the line check, so there the camera is followed but not confirmed. Real time per picture: right for four views; goal 0.78 against 0.74. The worst joints are wrists.

**Yamal and Serie A: no 3D truth.** Both come out rough. Yamal: 4 views at every instant (shot 9 left out, 17 cm off), middle miss 3 to 5 cm, fastest foot 12.6 m/s. Serie A: 4 views at every instant (two more shots are the same cameras again), miss 2 to 6 cm, fastest foot 13.3 m/s, and 13 cm away from the one 3D body of step 6. In both, limb lengths drift by more than the limit.

**To revisit**
- One speed per view fails for a speed ramp: a made-up ramp in one view was not noticed. Slow motion was only tested by dropping pictures on Pulisic (2, 3 and 4 times slower: found within 1%, 8 to 10% off in the low view).
- The constants for following ankles and limbs, and the 5% rule for full speed, were chosen on Pulisic, the clip they are scored on.
- The speed of the goal view is not certain (0.75 to 1.5 fit nearly as well). Limb speed in the picture is too rough to settle it (it says 0.5 for two views that play at 1.0).
- Limb lengths are only a soft wish in the fit. Fitting one body with fixed limbs would remove the drift.
- Most of the time is ViTPose, one crop after another. Real batches in the server should bring it under 20 s.
- Step 7 has only been run on stored runs, not inside a full live run.

## Open a stored run

The fallback if the network or a hosted service fails. Start the live page's server as usual and open:

`http://localhost:8781/live.html?run=cam-check-yamal`

- `run` (or `replay`, the older name) is the name of a stored run: a folder with an `events.jsonl` under `pipeline/live/out/`, then `pipeline/live/out/all-clips/` (full runs, with the ball and true step times), then `pipeline/live/out/cam-diagnosis/body-after/`. Best to show: `cam-check-yamal`, `ronaldo`, `seriea-clean`. Borderline: `pulisic`, `debruyne-clean`.
- It opens at the finished state, in about a second. Nothing is played back as if it were being worked out. The page says "Stored run", when it was recorded and how long it took.
- Click a step in the graph to see what it gave; click again for the next shot.
- `&view=3d` shows only the 3D view (or press "3D only"; Esc goes back): drag to orbit, scroll to zoom. The ball's dots are the measured 3D points; the lines only join them. Grey means the run does not trust its ball.
- Nothing is computed: no network, no keys, no pose service. The video must be on this machine under `video/`.

What to know:
- The step times are the recorded ones. Steps overlap (a shot's contact is looked for while other shots are still being picked), so they add up to more than the whole run.
- The runs under `cam-diagnosis/body-after/` have no ball, and their cameras were solved again later: no camera time is shown, and the label says "some steps redone later".
- `vinicius` was refused: it ends with no 3D body.
- The tag on each step says whether it also exists as a Roboflow Workflow (from the table in `pipeline/workflows_hosted/README.md`), not where this run was made. If a run's events carry `where` ("workflow" or "laptop") and `workflow` (its name), the tags show that instead.

## Live, with every step a Workflow

The run mode "Live, Workflows" on the page starts `pipeline/workflows_run/run.py` on the video in place of `pipeline/live/run.py`. It needs a key helper that holds the Roboflow key; "Live" needs one that holds the OpenRouter key. If those are two helpers, give the server both addresses:

```
KICK3D_KEYHELPER=http://127.0.0.1:8798 KICK3D_KEYHELPER_ROBOFLOW=http://127.0.0.1:8796 KICK3D_POSE=vitpose KICK3D_SEQUENCE=1 pipeline/workflow/.venv/bin/python -B app/explorer/serve_live.py
```

Without the second name the mode uses `KICK3D_KEYHELPER`. With no address, or a helper without a Roboflow key, the page says so before anything starts.

- The tags say "Workflow, hosted", "Workflow, local" or "Workflow, hosted + local"; point at a step to read the definitions it used. `kick3d-combine` has no box and is listed under the ball.
- Stored Workflow runs: `?replay=wf-yamal`, and `wf-` with `seriea`, `ronaldo`, `pulisic`, `bellingham`, `debruyne`, `vinicius` (from `pipeline/workflows_run/out/run4/`). A run made on this page opens by its id, the part after `#` in the address: `?replay=20261227-234339-39d16b`.
- If a run fails, the page names the step and the reason; what came before it stays on show.
- Measured 2026-12-27 from the page: Lamine Yamal 143.7 s, Serie A 141.2 s.

## Open a stored scene

`http://localhost:8781/live.html?scene=seriea-pass` (always the 3D view alone; `&view=3d` changes nothing)

- A scene is several players and the ball on one clock, in seconds from the shot. It is read from `pipeline/live/out/scenes/NAME.json` (letters, digits and dashes; not in git). This one is a copy of `pipeline/passer/out/scene.json`: copy it again after making it anew. `pipeline/passer/README.md` has the format.
- Space plays or stops; Pass, Trap and Shot jump there; three buttons choose where to look from; drag to orbit, scroll to zoom.
- Bars under the slider show when each player and the ball were measured. Outside them nothing is drawn. Between neighbouring instants (at most 0.05 s apart) things move in a straight line.
- Hollow yellow points of the ball are fitted, not measured. Far off, the ball and its points are drawn larger than life so that they can be seen.
- The title and the note on what was done by hand are in `ABOUT` in `app/explorer/live.js`; the rest of "How good is this?" comes from the scene's `quality`.
- For checking: `drawnScene` in the browser's console holds what is on the canvas now, in metres.

## Faster cameras: `--cam-parallel` (off by default)

**The same cameras in 23 to 56% less time. Tested on all seven clips: 53 shots, no shot with a different answer.**

`pipeline/live/run.py ... --cam-parallel` splits each camera's independent tries into small jobs for the 14 camera workers that are running anyway (`cam/parallel_run.py`; the hosted block uses the same file). No process is added: 14 workers, the networks' process and the runner make 16 on this 18-core laptop. A picture's paint search uses extra threads only for workers that are idle when it starts.

Shots start when their contact frame came in the stored run. Seconds in which at least one camera was being worked on, middle of two runs; other jobs were using the laptop too.

| Clip | shots | same answer | cameras, both ways | step, s: before / with | one shot, middle | one shot, worst |
|---|---|---|---|---|---|---|
| Yamal | 10 | 10 | 5 / 5 | 36.6 / 23.8 | 13.5 / 6.0 | 26.9 / 14.5 |
| Serie A | 13 | 13 | 6 / 6 | 26.9 / 20.7 | 9.7 / 7.4 | 18.7 / 11.8 |
| Bellingham | 9 | 9 | 2 / 2 | 28.1 / 16.4 | 12.0 / 6.0 | 22.5 / 12.9 |
| Vinícius | 5 | 5 | 1 / 1 | 20.1 / 10.9 | 11.2 / 4.7 | 19.2 / 10.0 |
| De Bruyne | 6 | 6 | 4 / 4 | 39.5 / 22.3 | 11.8 / 4.0 | 20.2 / 9.1 |
| Pulisic | 4 | 4 | 2 / 2 | 20.5 / 9.1 | 8.8 / 2.7 | 9.7 / 3.7 |
| Ronaldo | 6 | 6 | 4 / 4 | 36.1 / 17.6 | 13.3 / 4.4 | 16.6 / 7.2 |

- "Same" means the same accept or refuse, method, score and camera, digit for digit. Refused solves were compared too: 138 different ones (106 learned, 32 classical), all the same.
- The gain is smallest where many shots come at once (Serie A): the workers are already busy.
- What is left is mostly the classical search's list of starting cameras, one core for about 2 to 8 s.
- Not tested: a full paid run from video to the end with the option on.
- If the runner is killed from outside, a folder `kick3d_cams_*` stays in the temporary folder.

**`--other-frames` (off by default) repairs the camera search in other frames of a refused shot (`cameras.md`).** In a full run it has always failed: `pipeline/step1/pick/common.py` is loaded first, and the solver then finds that `common` instead of `pipeline/ronaldo/common.py`. The error only shows in the shot's `why`. The option runs the two functions that need the solver (`best` and `place` in `cam/elsewhere.py`) in a camera worker.
It adds 4 cameras and changes none: Bellingham shots 7 and 10 (2 → 4), Pulisic 9 (2 → 3), Ronaldo 9 (4 → 5). With `--cam-parallel` the answers are the same again; the step then takes 10 to 32 s.

Check: `pipeline/workflow/.venv/bin/python -B pipeline/live/cam_parallel_check.py [CLIP ...] [--rounds 2]`, or `table`. No keys needed; it writes to `out/cam-parallel-check/`.

## More markings for the camera check: `--cam-markings` (off by default)

**Adding the halfway line and the centre circle gives no new camera on any of the seven clips. Leave it off.** Full tables: `cam_midfield.md`.

The last step of the camera check looks for real paint under each marking. It only knew the markings near the goal and the touchlines. `--cam-markings midfield` adds the halfway line and the centre circle, `all` also the corner arcs and the far half, with the same limits. Left out, every answer is the same as before (53 shots, digit for digit).

- **Cameras accepted:** 24 of 53 with or without it; 28 with `--other-frames`, with or without it.
- **Risk:** four guesses that put the player 4 to 46 m from where he is now find 4 or more "confirmed" markings, where they found none. Other limits still refuse them.
- **Cameras already accepted:** three move, one by 9 m. Nearly all of it is along the viewing direction, where distance and lens trade off and the picture hardly changes. No verdict of the 3D body or the motion changes; the fastest foot changes by 2 to 3 m/s on three clips, and which value is right is not known.
- **The shift of 0.5 to 3.1 m in `pipeline/passer/README.md`** is mostly this same weak direction: it moves the player at contact by 1 to 3 px. The refit is the better one at midfield, and not shown to be better at the shot on goal.
- **For the demo:** `--cam-parallel` and `--other-frames` on, this off. Neither of the two has been in a full paid run yet.

Check: `pipeline/workflow/.venv/bin/python -B pipeline/live/cam_midfield_check.py cams changes refit refit_bodies shift passer bodies motion` (about 45 minutes; needs the pose service, no keys).
