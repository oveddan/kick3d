# The whole kick chain as Workflows

Measured in the night of 2026-12-27. `run.py` takes a video and returns the kicker's 3D motion, the ball and one scene. Every step is a call to a Workflow definition: hosted by Roboflow, or run by the same engine on this laptop. No step is plain script code; `run.py` only decides what is called next and hands the answers on.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/run.py VIDEO --out DIR [--cuts hosted]
    zsh pipeline/workflows_run/all.sh NAME                                                    # the seven clips into out/NAME
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/score.py run1 run2 run3 run4          # the table below, results.json
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/build.py                              # writes local/*.json and hosted/*.json
    ... sheets_check.py | cuts_check.py | camera_check.py                            # the three checks below

"Workflow, local" does not mean the code became smaller. The blocks of the local Workflows import `pipeline/live/` and keep the open video and the camera workers in memory between calls (`kit.py`).

## What passes between them

```
video file
  |  LOCAL   video-to-shots ............ shots, pictures per second          (or --cuts hosted, see below)
  |  LOCAL   sheet-frames .............. 47 small pictures a shot
  v  HOSTED  kick3d-sheets ............. two sheets a shot, grass and paint
     HOSTED  kick3d-pick ............... which shots show the kick (Gemini)
     HOSTED  kick3d-contact ............ rough contact frame (Gemini)
  |  LOCAL   contact-frames ............ every picture from 2.2 s before to 0.6 s after
  v  HOSTED  kick3d-contact-exact ...... contact frame, kicker's box (Gemini)
  |  LOCAL   contact-to-camera ......... networks -> solver -> fallbacks -> camera, contact picture
  |  LOCAL   contact-joints ............ joints and toes in the contact picture (ViTPose)
  v  HOSTED  kick3d-body ............... one 3D body at contact
  |  LOCAL   follow-camera ............. camera of every picture round contact
  |  LOCAL   kicker-joints ............. joints and toes in those pictures, outwards from contact (ViTPose)
  |  LOCAL   view-to-numbers ........... cameras, clock, joints, toes: numbers only
  v  HOSTED  kick3d-motion-further ..... 3D motion; which views to look at further out; where to look for the ball
     LOCAL   body-solver ............... only with KICK3D_BODY_SOLVER=1: one body of fixed limb lengths fitted to the motion
  |  LOCAL   ball-crops
  v  HOSTED  kick3d-ball-looks, kick3d-ball, kick3d-ball-streaks ... ball in 3D and its speed
     HOSTED  kick3d-combine ............ the scene: players, ball, events, cameras, quality

with KICK3D_POSE=rfdetr, in place of contact-joints and kicker-joints:
  HOSTED kick3d-picture (joints, and the ball in the contact picture), LOCAL contact-toes
  LOCAL kicker-crops <-> HOSTED kick3d-motion-joints, ring by ring outwards from contact
```

9 hosted and 11 local definitions in a full run of the Serie A clip, with 47 hosted and 90 local calls.

`body-solver` is built from the files of `pipeline/body_solver/` and `pipeline/live/` (`blocks_body_solver.py`, `build.py`). `KICK3D_BODY_SOLVER=hosted` asks the same definition of Roboflow, as `kick3d-body-solver`. Measured on 29 December on eight clips, three hosted calls each: identical answers, 2.3 to 7.6 s hosted against 0.5 to 1.0 s on the laptop, 4 to 13 times slower. The slowest hosted call seen took 9.1 s, against the run's own limit of 10 s.

**Who draws the joints.** ViTPose, on this laptop: `contact-joints` for the contact picture and `kicker-joints` for the pictures round it, joints and toes in one look each. The run starts a ViTPose of its own (`pose_server.py`), not the service on port 8782. If it does not answer for a shot, our RF-DETR Pose at Roboflow draws that shot, and the event says so. `KICK3D_POSE=rfdetr` has RF-DETR draw all shots.

New here: the others in `local/`, and in `hosted/` `kick3d-sheets`, `kick3d-combine`, `kick3d-piece-cuts`, `kick3d-join-cuts`, and two copies with one block added so that no step is left to the script: `kick3d-motion-further` (from `kick3d-motion`: says which views play slower and need pictures further out) and `kick3d-ball-looks` (from `kick3d-ball-pictures`: moves the finds to pixels of the whole picture). The other definitions are used unchanged from `workflows_hosted/` and `workflows_local/`.

**When something is refused.** The run still ends with `done` and exit 0. `refused` in the `done` event and in `timing.json` names what did not come out: `[]`, `["motion"]`, `["motion", "ball"]`, or null if the run broke off before.
The motion event says why: `views[].pictures` = how many pictures of the view were `asked`, `had_people`, `had_camera` and were `accepted` as the kicker (null: nobody was looked for, for example the same camera twice).

**Views and camera positions.** Two shots can come from one camera. `camera_positions` in the `body3d` event is the number of places the used views look from, counted as the motion does (nearer than 3 m is one place). The checks of the body at contact still count views.

**Joints that cannot be his.** The kicker is first looked for in the box round the 3D body at contact. A joint more than 1.5 m from the middle of the hips (`REACH` in `pipeline/live/body3d.py`) does not count for that box, nor an ankle for the ball's crops.
`joints_left_out` and `joints_left_out_names` in both events say how many and which. The body itself is not changed. With fewer than 4 joints left the motion is refused. The laptop chain has the same rule, from the same function.

## Times

`t` of every event, and `start` in `requests.jsonl`, `timing.json` and the `call` events, are seconds since `run.py` started; with `KICK3D_WARM=1`, since the page server began the run. The page server starts it within 0.1 s of its own `started` event, from which the page counts; the upload and the look at the video file come before that. The whole move counts from its own start; the server adds the difference (`run_t`).

Each call to a Workflow gives two `call` events with the same `id`: when it starts (`workflow`, `where`, `start`), and when it ends (also `seconds` and `error`). The wait for a turn is not in `seconds`.

## The contact step by itself

`run.find_contacts(video, shots, pictures_per_second, out, settings, picked, workflows)` gives the contact of each picked shot, or why it has none, and the judge's corrections. It runs the chain's own steps. A version is a `ContactSettings`: `goal_words`, `judge`, and `rough_prompt` and `judge_prompt`, other values for the input `prompt` of the two definitions. Their defaults are `workflows_hosted/prompts/scoring_contact.txt` and `judge.txt`; `scoring_contact_net_first.txt` is a second wording of the first, to be compared.

## How a contact is settled

`KickChain.settle_contacts`, in this order:

1. The model names the event in each shot: a rough frame over the whole shot, then the exact one round it. With the judge: up to three such moments.
2. With `KICK3D_CONTACT_JUDGE=1` all views are compared, and the right moment of each is taken. A view that has none is searched again over the whole shot, and the exact step looks round the new rough frame. No camera and no joints of a view are made before that. A shot that is late is judged in a pass of its own, beside the right ones.
3. With `KICK3D_CONTACT_BY_VIEWS=1` a view that shows another moment of the same kick is moved to where it fits the others. This takes cameras and joints, so the ones of step 2 are used to find the move.
4. The body, the motion, the ball and the scene are made from what is settled.

One rule: **a contact that changes ends everything that came of the old one.** `write_contact` is the only place that writes a contact, and it throws away the camera, joints, box and numbers of that view (`forget_view`). The view then goes through `work_from_contact` like a new one. If a moved view has no camera or no player at the new frame, or something fails, the move is taken back: the contact counts as it was found, with its camera and joints, and its event says why in `move_undone`. The page and the whole move drop what they had from the old frame too.

## Switches

Every `KICK3D_...` variable of the live programs. "Demo" is what the page server on port 8781 is started with; what it is started with, the programs it starts get too. The first event of a run, `settings`, says what was on.

| Switch | What it does | Read by | Without it | Demo |
|---|---|---|---|---|
| `KICK3D_POSE` | who draws the joints: `vitpose`, `rfdetr`, `ours`. Here `ours` and `rfdetr` are both our fine-tuned model; in `live/run.py` `rfdetr` is the stock one. Another value ends the run at once | `workflows_run/run.py`, `live/run.py`, `serve_live.py` | `vitpose` here; `rfdetr` in the other two | `vitpose` |
| `KICK3D_EARLY=1` | work on every shot starts before the pick is in (`--early`) | `workflows_run/run.py` | off | 1 |
| `KICK3D_PER_SHOT=1` | one pipeline a shot (`--per-shot`); wins over early | `workflows_run/run.py` | off | - |
| `KICK3D_EARLY_CUTOFF=SECONDS` | a shot whose exact contact takes longer is left out once enough views are ready | `workflows_run/run.py` | waits for all | - |
| `KICK3D_BODY_SOLVER` | `1`: one jointed body fitted to the motion, on this laptop; `hosted`: at Roboflow | `workflows_run/run.py` | off | 1 |
| `KICK3D_POSE_SECOND=1` | with ViTPose: a view that the others do not agree with, or that has no toes, is drawn by our fine-tuned model too, and the body and motion take it only if they come out better. The events say which model drew each view | `workflows_run/run.py` | off | - |
| `KICK3D_CONTACT_ASKS=3` | the exact contact is asked for so many times at once, the last time in a stretch 0.8 s later, each time told that the touch towards the goal is meant; the earliest answer counts (answers up to 2 pictures apart are the same one: the middle of them) | `workflows_run/run.py` | 1 | - |
| `KICK3D_CONTACT_LOOKS_BACK=0` | off: the first answer about the exact contact counts. On: where that answer says the ball has already left the boot, the contact is asked for again with only the pictures before, at most so many times a shot. The Contact step ends with its slowest shot, so this costs time: for 8 to 11 shots about 50 s when no shot looks back and about 70 s when one does (at worst 88 s), which happens in about two runs of three (drawn from one pass over 103 shots) | `workflows_run/run.py` | 2 | - |
| `KICK3D_CONTACT_GOAL_WORDS=1` | the rough contact is asked of `kick3d-contact-goal`, whose question says which contact is meant (the touch that produces the goal, not a pass or a cross before it) and which may answer that the shot has none: such a shot gets no contact, and its event says why. The exact step is told the same. Every shot gets the same words | `workflows_run/run.py` | off: the requests are what they were, byte for byte | - |
| `KICK3D_CONTACT_JUDGE=1` | the rough step names up to three moments a shot, and the exact step looks at each. The question is `prompts/scoring_contact_candidates.txt`, whatever the switch above says. When every picked shot has its contacts, the judge sees them side by side (`kick3d-contact-judge`), at most 8 rows a sheet, and takes the one that shows the scoring contact. With more sheets, one or two contacts that the first is sure of stand on all others; `same_contact_in_all_rows` is null if there is no such contact. Where none does, the shot is searched once more, with what was wrong behind the question, and judged again; else it is left out. A request that fails is made once more; if it fails again, the first contact stays and the outcome is `request_failed`. If fewer than two views remain, nothing in 3D is made, and `body3d`, `body3d_seq` and `ball` say that the views do not show the same contact. No camera of a view starts before that. Once three contacts are in and no other has come for 20 seconds, the judge starts without the late ones (`judged_in_pass`). What was said and done is in `contact_judged` events and in `contact_corrections.json`; `contact_corrections.py FOLDER...` adds those files up over runs | `workflows_run/run.py`, `contact_judge.py` | off | - |
| `KICK3D_CONTACT_BY_VIEWS=1` | a view whose contact frame shows another moment than the other views is moved to the picture that fits them (`contact_in_step.py`); its `contact` event comes again with `moved_by`, in pictures, and then its `camera` and `joints`, all made anew. A move that gives no view is taken back (`move_undone`) | `workflows_run/run.py` | off | - |
| `KICK3D_BALL_AT_BOTH_FEET=1` | with no ball at the foot that the motion says kicks, it is looked for at both ankles of the body, in what the models have already seen. The event then has the nearer foot as `kicking_foot` and the other answer as `foot_of_motion` | `workflows_run/run.py` | off | - |
| `KICK3D_BALL_IN_STEP=1` | a view without the ball at contact is tried one picture earlier and one later, and is taken so only if the ball then passes every check. The event says which in `moved_view` | `workflows_run/run.py` | off | - |
| `KICK3D_PICK_EACH=1` | with `KICK3D_EARLY=1`: `kick3d-pick` is asked about each shot by itself, as soon as its sheet is ready, so the labels come one at a time. It then compares no shots: a shot with a kick is kept as before, but `kind` (live, replay of the main action) and the drop of a shot without a kick rest on that shot alone. A shot whose request fails is kept | `workflows_run/run.py` | one request for all shots | - |
| `KICK3D_WARM=1` | the page server keeps one run waiting with everything loaded (`run.py --wait`) for the next video | `serve_live.py` | off | - |
| `KICK3D_MOST_CALLS` | the helper's count of Roboflow calls above which no run starts | `workflows_run/run.py` | 10600 | 29000 |
| `KICK3D_WHOLE_MOVE=1` | the whole move is made beside the live run. `workflows_run/run.py` only reports it | `serve_live.py` | off | 1 |
| `KICK3D_GOALKEEPER=0` | the whole move goes without the goalkeeper. `workflows_run/run.py` only reports it | `whole_move/goalkeeper_side.py` | he is made | - |
| `KICK3D_WHOLE_STRICT=1` | one refused part refuses the whole move | `whole_move/verdict_rules.py` | what there is, is shown | - |
| `KICK3D_WHOLE_SPARE_BALL=0` | a second ball lying about is not taken out of the ball's path | `whole_move/ball_track.py` | it is taken out | - |
| `KICK3D_WHOLE_KICK_IN_HOLE=0` | a clear kick while the ball is hidden is not looked for | `whole_move/ball_track.py` | it is | - |
| `KICK3D_WHOLE_BALL_FLIGHT=0` | after the shot, points the ball cannot have come to are not left out, and its flight is not carried on to the goal | `whole_move/ball_flight.py` | they are, and it is | - |
| `KICK3D_WHOLE_SOLVER=1` | one body of fixed limb lengths fitted to each man of the whole move, on this laptop | `whole_move/solver_server.py` | off | - |
| `KICK3D_KEYHELPER` | address of the key helper | every program with paid calls | they stop; `serve_live.py` hands on port 8798 | - |
| `KICK3D_KEYHELPER_ROBOFLOW` | address of the helper for Workflow runs and the whole move, put before the one above | `serve_live.py` | `KICK3D_KEYHELPER` | port 8797 |
| `KICK3D_VITPOSE` | address of the ViTPose service. Not used here for joints; `whole_move/run.py` sets it to its own | `live/joints.py`, `whole_move/` | port 8782 | - |
| `KICK3D_SEQUENCE=1` | step 7, the motion (`--sequence`), of the older chain only | `live/run.py` | off | 1 |
| `KICK3D_BALL` | step 8, the ball, of the older chain only: `1` or `0` | `live/run.py` | as `KICK3D_SEQUENCE` | - |
| `KICK3D_CAM_MARKINGS` | which pitch markings the camera check looks for: `goal`, `midfield`, `all` | `live/run.py`, `live/cam/paint.py` | `goal` | - |

Fields of events that the page may show: `ball` has `looks`, what the detector and SAM 3 saw in each
picture and which of them the 3D used; `camera` has `markings`, the pitch lines as the solved camera
puts them in `markings_frame`, and `markings_on_paint`, which of them lie on paint.

Not switches: a program sets these for the steps it starts, and typing them does nothing useful: `KICK3D_WHOLE_MOVE` (a folder there), `KICK3D_WHOLE_STATE`, `KICK3D_WHOLE_CLOCKS`, `KICK3D_WHOLE_STARTED`, `KICK3D_WHOLE_STEP_STARTED`, `KICK3D_WHOLE_QUICK` (use `--quick`), `KICK3D_WHOLE_SOLVER_AT`. Not live: `KICK3D_CLIP` and `KICK3D_CORRECTED` (`passer/`), `KICK3D_GOLDEN_...` (tests).

## The seven clips

Runs 1 and 2 were made first. Then one thing was changed (next section) and runs 3 and 4 were made. "Last night" is one run of `pipeline/workflows_hosted/e2e/`; "laptop" is `pipeline/live/` (its seconds: `pipeline/live/all_clips.md`, made on another evening). "(n)" after a ball speed: the chain itself says not to show it.

| Clip | | contacts within 2 frames | cameras | motion | ball, m/s | seconds |
|---|---|---|---|---|---|---|
| Pulisic | laptop / last night | 4 / 6 of 6 | 3 / 4 | rough / rough | 18.6 (n) / 19.3 | 56 / 172 |
| | runs 1, 2 | 4, 4 | 3, 2 | rough, rough | 18.7 (n), 22.5 (n) | 183, 109 |
| | **runs 3, 4** | 6, 6 | 4, 4 | rough, rough | 19.8 (n), 19.5 | 186, 128 |
| Ronaldo | laptop / last night | 5 / 6 of 6 | 5 / 6 | rough, 6 instants / refused | none / none | 77 / 148 |
| | runs 1, 2 | 6, 6 | 6, 6 | refused, refused | none, none | 157, 148 |
| | **runs 3, 4** | 6, 5 | 6, 6 | rough (17 instants), refused | 17.5, none | 146, 150 |
| Lamine Yamal | laptop / last night | 9 / 9 of 10 | 5 / 5 | rough / rough | 24.5 / 23.2 (n) | 74 / 150 |
| | runs 1, 2 | 8, 6 | 5, 4 | rough, rough | 23.3 (n), 27.7 (n) | 143, 128 |
| | **runs 3, 4** | 9, 9 | 5, 5 | rough, rough | 26.9, 28.4 (n) | 207, 156 |
| Serie A | laptop / last night | 11 / 9 of 13 | 6 / 6 | rough / rough | 17.9 (n) / 17.3 | 71 / 176 |
| | runs 1, 2 | 8, 7 | 6, 6 | rough, rough | 17.9, 17.8 | 164, 162 |
| | **runs 3, 4** | 7, 7 | 5, 5 | rough, rough | 17.8, 17.8 (n) | 143, 137 |
| Bellingham | laptop / last night | 3 / 4 of 10, weak labels | 4 / 6 | rough / rough | 16.4 / 16.9 | 61 / 187 |
| | runs 1, 2 | 4, 4 | 6, 6 | rough, rough | 16.9 (n), 16.9 | 161, 172 |
| | **runs 3, 4** | 4, 4 | 6, 6 | rough, rough | 16.9 (n), 17.4 | 262, 152 |
| Vinícius | laptop / last night | 0 / 0 of 3, weak labels | 1 / 2 | refused / rough | none / 31.7 (n) | 50 / 136 |
| | runs 1, 2 | 0, 1 | 0, 1 | refused, refused | none, none | 83, 82 |
| | **runs 3, 4** | 0, 0 | 1, 0 | refused, refused | none, none | 131, 98 |
| De Bruyne | laptop / last night | no labels | 4 / 4 | rough / rough | 32.3 (n) / 32.8 (n) | 112 / 135 |
| | runs 1, 2 | | 4, 4 | rough, rough | 37.5 (n), 33.3 (n) | 107, 100 |
| | **runs 3, 4** | | 4, 4 | rough, rough | 33.0, 32.6 | 137, 121 |
| **All seven** | laptop / last night | 32 / 34 of 48 | 28 / 33 | | | 501 / 1104 |
| | runs 1, 2 | 30, 28 | 30, 29 | | | 996, 901 |
| | **runs 3, 4** | 32, 31 | 31, 30 | | | 1212, 942 |

- Steps run as plain script: 0 in all 28 runs. Hosted / local definitions used: 12 / 9; Ronaldo 11 / 9 when the ball is not seen as a streak; Vinícius 8 / 4 to 10 / 8, because it stops early.
- All four runs were a little below last night's single run on contacts and cameras. With one run to compare against, this does not show whether that is chance.
- Vinícius: last night's motion did not come back in any of four runs. It needs two cameras, from shots 0 and 1, and the exact contact step found no contact in shot 1 in all four runs, nor in shot 0 in runs 1 and 4. The camera step itself is not the cause (check below).
- Lamine Yamal's ball speed went from 23.3 to 28.4 m/s over four runs. Run 3 says 26.9 may be shown. "Good" means the views agree, not that the number is right; no true speed is known.
- It is still about twice as slow as the laptop chain: the time is in the Gemini steps and in sending pictures.

Seconds per step, middle of runs 3 and 4 over the seven clips (longest single call; many calls run side by side):

| Hosted | s | Local | s |
|---|---|---|---|
| kick3d-pick | 38 | contact-to-camera | 13.5 |
| kick3d-contact-exact | 33 | view-to-numbers (with toes) | 7.1 |
| kick3d-motion-further | 13 | contact-frames | 2.7 |
| kick3d-contact | 10 | video-to-shots | 2.3 |
| kick3d-sheets | 9 | sheet-frames | 1.8 |
| kick3d-ball-looks | 6 | follow-camera | 1.0 |
| kick3d-body | 4.5 | ball-crops | 0.3 |
| kick3d-motion-joints | 2.6 | contact-toes | 0.2 |
| kick3d-picture, -ball, -streaks, -combine | 0.6 to 1.8 | kicker-crops | 0.1 |

Per clip and run, with every call: `results.json`.

## What was changed after seeing results

Runs 1 and 2 sent the small pictures for the sheets as JPEG, so the finished sheet had been through JPEG twice. The rough contact step then gave another tile than last night on 18 to 19 of 65 shots. With the very same sheet it gives another answer on 4 to 9 of 65 by itself. So the double JPEG moved the answers; whether it made them worse is not shown. The pictures now go as PNG, as text (a picture input is made a JPEG on its way in). `sheets_check.py`: the hosted sheets are the same as last night's in every pixel, both sheets, 94 of 94 shots. No rule or threshold was changed.

## Checks of the moved steps

- **Camera** (`camera_check.py`): on the 61 contact frames of last night's run, 61 of 61 the same answer, method and position. 33 accepted, 7 of them carried over from other pictures of the shot.
- **Sheets hosted?** Yes. Up to 16.5 MB of text a shot; the limit is about 20. With the six larger pictures at 960 wide it was refused (HTTP 413), so they go at the 480 they are drawn in.
- **Cuts hosted?** (`cuts_check.py`, `--cuts hosted`) None of the seven files fits one request: they are 28.6 to 63.8 MB, about 14 MB fits. In 3 to 8 pieces it works for all seven:

| Clip | file, MB | pieces | same shots as the laptop | hosted s | laptop s |
|---|---|---|---|---|---|
| Pulisic | 63.8 | 8 | one cut 1 frame earlier (3356, 3357) | 13.0 | 2.9 |
| Ronaldo | 51.9 | 5 | yes | 11.5 | 3.6 |
| Lamine Yamal | 52.0 | 6 | yes | 13.0 | 4.2 |
| Serie A | 55.1 | 5 | yes | 15.7 | 5.0 |
| Bellingham | 47.8 | 6 | yes | 13.9 | 1.8 |
| Vinícius | 28.6 | 3 | one cut more (1432) | 10.6 | 5.3 |
| De Bruyne | 30.1 | 4 | yes | 9.0 | 0.9 |

  Cutting the file into pieces is itself a local Workflow (`video-to-pieces`). The whole chain was run once this way, on De Bruyne: 136 s, 4 cameras, motion rough. Local stays the default, because the later steps need the file here anyway.

## The long ball track (`kick3d-ball-track`)

Not part of `run.py`. The maths of `pipeline/passer/ball3d.py`, `goal_ball.py`, `back_ball.py` and `touches.py` as one hosted definition: lines of sight to the ball in; 3D track, flights, touches and quality out. Two Python blocks (`blocks_track.py`), no model, no picture. Written by `build_track.py`; checked by `track_check.py` (`input`, `local`, `hosted`).

- **In:** `sightings`, a row a picture looked at: `{shot, t, pos, finds: [{ray, conf, by}]}`. `t` is seconds on the shared clock, `pos` the camera centre, `ray` the direction to the ball. `shot` names the camera place: two recordings of one camera need one name. `instants`: when to give the ball. The limits are parameters with the scripts' values.
- **Difference in method:** the scripts had the touch times set by hand and three stretches. Here the touches are found on the way, and one flight is fitted between each two.

Serie A goal, the 237 instants of `seriea-pass-long.json`:

| | |
|---|---|
| Points given | 236: 233 measured, 3 fitted (scripts: 235 and 2) |
| Within 1 cm / 5 cm of the scripts | 220 / 231 of 236 |
| Furthest | 76 cm, at -3.33 s, the first instant after the pass |
| Touches | the six known ones (the keeper at 0.24 s, not 0.22), and a false one at -3.21 s |
| Hosted | 3.1 s; track and touches equal to the laptop's, one flight number differs by 0.01 |

**Known fault:** one flight does not describe the 2.7 s pass: it is 77 cm off just after the kick. It is still used to judge and fill points, so the measured point at -3.33 s is thrown out for a wrong fitted one, and that makes the false touch. Tried outside the definition: moving the flight onto the measured points either side gives exactly six touches and 224 points within 1 cm. Not put in, because it was found by comparing with the answer on this one clip.

**Changed after the first comparison:** `carry` from 0.015 to 0.02 s (two views at the pass are 0.8 and 0.95 pictures off), and pictures without a find stay in the input.

Outside it: finding the ball in the pictures, the cameras, and the views' clocks, which `goal_ball.py` still fits on the laptop.

## Tests

    pipeline/workflow/.venv/bin/python -B -m pytest tests -q -W ignore

Free, offline, under a minute. The tests cut the engine off from the network, the key helper and the ViTPose service, so a model step fails instead of asking.

- **Definitions** (`tests/test_workflow_definitions.py`): the local engine compiles every definition the chain uses, and refuses broken ones. Building again gives the same bytes as the files. `run.py` gives each definition the inputs it asks for.
- **Blocks without pictures** (`tests/test_workflow_blocks.py`): each block runs in the local engine out of its definition. Motion, ball, body, combine and join cuts are checked against stored answers, most of them Roboflow's own (`from` in each fixture). The small ones, and the glue behind the pose model and the ball detector, are checked against cases worked out by hand.
- **Blocks with pictures** (`tests/test_workflow_film.py`): the local steps and the hosted sheets, piece cuts and streaks, on the De Bruyne video. Skipped if the video is not here; the camera also needs the PnLCalib weights.

Fixtures are in `tests/workflow_fixtures/`, numbers and words only. `record.py` there writes them again from the stored runs; use it only after a change that was meant.

Not covered:

- What the models say: Gemini, SAM 3, our RF-DETR pose models and ball detector.
- The blocks that draw the pictures and questions for Gemini (`WholeVideo`, `KickerFrames`, `SearchSheet`, `LastSheet`) are only compiled.
- The camera fallbacks and the toes themselves: only the first way of the camera, and what happens without the toes service.
- The order of steps in `run.py`, and Roboflow's sandbox. A definition that passes here can still be refused there.

## Why the local pieces are not hosted today

| Local Workflow | What stops it |
|---|---|
| video-to-shots | Nothing hard: see `--cuts hosted`. Slower, and the file must still be read here |
| sheet-frames, contact-frames, ball-crops, kicker-crops, video-to-pieces | They read the video file. A hosted Workflow has no video-file input, a request holds about 20 MB, and nothing is kept between requests, so the file would have to be sent again for every step |
| contact-to-camera: networks | The two PnLCalib networks weigh 2 x 265 MB: too large for a request, and Roboflow hosts weights of its own model types only |
| contact-to-camera: solver | Runs hosted (`pipeline/workflows_hosted/camera/`), but sits between the networks and the fallbacks, which need the networks and the file |
| follow-camera, view-to-numbers | Up to about 45 full pictures a view of a 60-a-second clip, needed by both; not kept between requests. Not tried hosted |
| toes | ViTPose is a service on this laptop (port 8782). Our hosted model has no toes. If the service is down, the chain goes on without toes and the event says so |

The Gemini steps are the other way round: they need Roboflow's own key and run hosted only.

What Roboflow would need: a video file, or a store that lasts between requests; and hosting for other architectures.

## To revisit

- Send the pictures and draw the sheets inside the pick and contact requests, to save a round trip.
- Contact answers vary from run to run and everything after depends on them. Ask twice, or try a second rough tile when the exact step finds no contact.
- One rough and one exact Gemini call took over a minute in some runs; a second call after 30 s might be cheaper than waiting.
- Toes go to the man nearest to where the kicker should be; `kick3d-motion` follows him by its own rule. They could differ. Whether toes make the 3D better was not measured.
- 8 local Workflows run at once in one process. No error in 30 runs, but nobody promises that the engine allows it.
- The page shows a step as "Workflow" only if `where` is exactly `workflow`. These events say `workflow, hosted` and `workflow, local`, so it will say "on the laptop" for both. It also does not know the new `scene` event. The runs have not been opened in the page.
- `kick3d-combine` handles one kick by one player. A pass before it is in `pipeline/passer/`.
