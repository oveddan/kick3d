# Video in, 3D motion and ball speed out, with the hosted Workflows one after another

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/e2e/run.py VIDEO --out DIR
    pipeline/workflows_hosted/e2e/all.sh NAME                                                  # all seven clips, into out/NAME/
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/e2e/score.py NAME                   # writes results.json, prints the table

Nothing is read from a stored run. `run.py` stops itself if its process opens one, or an answer key (this guard was added after the seven runs; a second De Bruyne run passed it).

## What runs where

| Step | Where | What |
|---|---|---|
| Read the video, cuts, sheets of small pictures | laptop | no saved Workflow finds cuts |
| Pick the kick shots | Workflow | `kick3d-pick` |
| Rough contact frame | Workflow | `kick3d-contact`, on every shot, while the pick is still running |
| Exact contact frame, the kicker's box | Workflow | `kick3d-contact-exact` |
| Camera of each view, and following it from picture to picture | laptop | `pipeline/live/cam`, imported as it is |
| Joints and ball in the contact picture | Workflow | `kick3d-picture` |
| One 3D body at contact | Workflow | `kick3d-body` |
| Joints in the pictures round contact | Workflow | `kick3d-motion-joints` (training c, no toes) |
| The motion | Workflow | `kick3d-motion` |
| The ball and its speed | Workflows | `kick3d-ball-pictures`, `kick3d-ball`, `kick3d-ball-streaks` |

`kick3d-views-to-body` is not called: it is `kick3d-picture` and `kick3d-body` in one request, and the first can start before all cameras are known.
Each shot goes on by itself; only the pick, the motion and the ball wait for all.

**Run by saved name: untested.** The key helper refuses `POST https://serverless.roboflow.com/3d-sports/workflows/<name>` ("path not in the allowlist for this host"; tried once, with `kick3d-motion`). Every Workflow is sent as its JSON file from this repository through `POST https://serverless.roboflow.com/workflows/run`, unchanged. So this does not show that the copies saved in the workspace run.

## Seven clips, one run each (2026-12-27)

Laptop = the stored runs (`pipeline/live/out`, ViTPose joints). Full detail: `results.json`.

| Clip | shots / picked | contacts given | within 2 frames of known (laptop) | cameras (laptop) | motion | from the laptop's motion, cm (if moved in time) | ball m/s, hosted / laptop | seconds |
|---|---|---|---|---|---|---|---|---|
| Lamine Yamal | 15 / 10 | 9 | 9 of 10 (9) | 5 (5) | rough, 46 instants, 5 views | 3.4 (3.4) | 23.2, marked not to show / 24.5 | 150 |
| Pulisic | 14 / 6 | 6 | 6 of 6 (4) | 4 (3) | rough, 46 instants, 4 views | 7.4 (3.4) | 19.3 / 18.6, marked not to show | 172 |
| Ronaldo | 14 / 8 | 8 | 6 of 6 (5) | 6 (5) | refused: kicking foot not followed near contact | - | none / none | 148 |
| Serie A | 16 / 13 | 13 | 9 of 13 (11) | 6 (6) | rough, 38 instants, 3 views | 11.7 (5.2) | 17.3 / 17.9, marked not to show | 176 |
| Bellingham | 13 / 11 | 11 | 4 of 10 (3), weak labels | 6 (4) | rough, 44 instants, 5 views | 4.5 (4.5) | 16.9 / 16.4 | 187 |
| Vinícius | 11 / 8 | 7 | 0 of 3 (0), weak labels | 2 (1) | rough, 34 instants, 2 views | no laptop motion | 31.7, marked not to show / none | 136 |
| De Bruyne | 11 / 9 | 7 | no labels | 4 (4) | rough, 18 instants, 3 views | 3.2 (3.2) | 32.8, marked not to show / 32.3, marked not to show | 135 |

- Centimetres: the middle distance over 12 joints. It is agreement with another estimate, not accuracy. "If moved in time": the best after sliding one motion by up to 3 pictures. On Pulisic and Serie A one picture explains about half: the two contact frames differ.
- **Pulisic's 19.3 m/s is marked good but should not be shown**: the ball goes 15 degrees downward and 56 degrees off the goal, the fault `pipeline/live/all_clips.md` already describes. The checks do not look at direction.
- **Vinícius has a second camera now**, so for the first time a motion. It was found in other frames of the shot; its lines lie on the paint by eye, and both pictures show the same kick. Two views give no check of the result.
- **Ronaldo** is also refused on the laptop with this pose model.
- **Serie A shot 9** names an earlier kick, 169 frames off, as before (`contact_exact/README.md`). That view was left out of the motion.
- De Bruyne run twice: the motions are 1.1 cm apart and the speed is 32.8 both times, but the verdict on the ball changed from rough to good. Contact frames moved by up to 2.
- Another job was using the laptop and the key helper during these runs. The seconds may be too high.

## Time

346 requests for the seven clips, none failed (a repeat inside `hosted.py` would not show here). The longest waits: the pick (29 to 64 s), then the exact contact frame (24 to 70 s for the slowest shot), then the cameras. The steps after the last camera take 19 to 63 s.

## The result folder

As `pipeline/live/run.py` writes it: `events.jsonl`, `contact_N.jpg`, `camera_*.jpg`, `trace_N.json`, `sheets/`. Also `requests.jsonl`, `timing.json` and `motion.json`. What differs:

- Every step event has `where` (`workflow` with its name, or `laptop`) and, for a split step, `parts` (`where.py`).
- No toes. No partial `cuts` events. `cost_usd` is null. `calls` in `done` counts everything the key helper sent meanwhile, other jobs included; `requests.jsonl` is this run's own.
- `trace_N.json` holds one box, at contact, three times; the laptop's has three boxes and the model's answers.
- `contact` has `coarse`; `joints` has `ball_in_picture`; `joints` and `body3d` come from an earlier training of our pose model than the motion.
- The page itself was not opened with these folders.

## Decided before the first run

- The laptop knows the kicker's box in three pictures of a shot, the hosted step gives one. So the pictures round contact are asked in rings, and the joints of one ring place the crops of the next.
- A view that plays slower than the others is looked at further out once, as in `pipeline/live/sequence.py`. No clip needed it.

## Changed after seeing a result

One thing, a bug and not a threshold: after a first Pulisic run, how the modules are imported. `pipeline/live/cam` and `pipeline/step1/pick` both have a `common.py`; the wrong one was loaded and every search for a camera in other frames failed. `pipeline/live/run.py` has the same fault. All seven rows were run after the change.
