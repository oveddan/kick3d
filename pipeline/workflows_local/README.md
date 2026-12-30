# How much of the chain runs as a Workflow on this laptop? (2026-12-27)

**Nine of the twelve hosted definitions run here unchanged and give the same result, apart from small differences listed below. The other three ask Gemini through Roboflow, and the key helper refuses that call, so they are untested here. Reading a video file, our camera solver with its two networks, and joints with toes also work as local Workflow steps, tried on two clips.**

    export KICK3D_KEYHELPER=http://127.0.0.1:8796
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_local/compare.py yamal pulisic     # every definition, here and hosted, same inputs
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_local/gaps.py video|frame|streaks  # the steps no hosted Workflow has
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_local/local_steps.py               # writes the two small local definitions

Numbers: `results.json`. Answers: `out/` (not in git).

## How the engine is set up (`engine.py`)

| Question | Answer |
|---|---|
| Do custom Python blocks run? | Yes. `ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=True` and `WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=local`; both are already the default in 1.10.2 |
| Do model steps download weights? | Not with `WORKFLOWS_STEP_EXECUTION_MODE=remote`: the Workflow runs here and each model step asks Roboflow's hosted model. All direct connections were blocked during the runs, and none was tried. The `local` mode was not run, because it would need the weights |
| Can it use the key helper? | Yes, for our two RF-DETR models and SAM 3. `engine.py` redirects the engine's requests to the helper; the engine only holds a placeholder instead of a key |
| Does Gemini with `rf_key:account` work? | Unknown. The engine sends `POST https://api.roboflow.com/apiproxy/gemini`; the helper answers "host not in the allowlist". **Needs a helper change to test locally** |

## The definitions, unchanged JSON

Seconds are added up over the requests, one run each, Lamine Yamal / Pulisic. Local leaves out about 8 s to start the engine, once a process. Another job was using the laptop.

| Workflow | Runs here | local s | hosted s | Same output? |
|---|---|---|---|---|
| cuts (`cut_chunk`) | yes | 0.5 / 0.5 | 76 / 11 (Yamal: 65 s was one slow request; 22 s in an earlier run) | Yamal: same 14 changes. Pulisic: same 13, three of them 1 to 4 frames apart |
| `kick3d-pick` | needs a helper change | - | 45 / 64 | - |
| `kick3d-contact` | needs a helper change | - | 6 / 5 | - |
| `kick3d-contact-exact` | needs a helper change; its first Python block ran | - | 25 / 25 | - |
| `kick3d-picture` | yes, models hosted | 5.5 / 3.8 | 9.7 / 5.1 | within 0.4 px |
| `kick3d-body` | yes | 1.4 / 1.1 | 6.2 / 4.8 | identical |
| `kick3d-views-to-body` | yes, models hosted | 3.5 / 2.7 | 10.3 / 6.5 | within 0.4 px |
| `kick3d-motion-joints` | yes, models hosted | 2.2 / 1.8 | 1.9 / 1.9 | within 0.5 px, except one elbow of a low-scoring person (0.11) on Pulisic, 71 px apart |
| `kick3d-motion` | yes | 4.5 / 3.6 | 13.3 / 13.5 | identical |
| `kick3d-ball-pictures` | yes, models hosted | 2.1 / 1.2 | 5.0 / 3.9 | identical |
| `kick3d-ball` | yes | 0.6 / 0.2 | 4.3 / 3.4 | same to 6 decimals |
| `kick3d-ball-streaks` | yes | 0.1 / 0.4 | 1.2 / 2.4 | Yamal within 0.7. Pulisic: 13 streaks here, 12 hosted, one place 4.3 px apart |

- Hosted seconds of the three Gemini rows are from the stored run (the middle of its requests), not from this test.
- The streaks change the ball's speed by 0.1 m/s on Yamal (23.4 here, 23.3 hosted) and not on Pulisic (19.3), after one round of streaks. Imitating the hosted service's JPEG step here brings Pulisic to 12 streaks too, but the 4.3 px stays. That cause was not found.
- Inputs: a finished run of the hosted chain. `kick3d-motion-joints` got 12 pictures and `kick3d-ball-pictures` 19 and 16, not all.

## The steps no hosted Workflow has

**a. A video file in.** The engine's `InferencePipeline` takes the file and feeds a Workflow one frame at a time. With the existing `pipeline/workflow/cuts/cut_accumulate.json` it finds the live chain's shots exactly.

| Clip | frames | shots | video pipeline | one block that opens the file itself (`video-to-shots.json`) |
|---|---|---|---|---|
| Lamine Yamal | 6,244 | 15, same as live | 11.1 s | 2.9 s, same shots |
| Pulisic | 5,310 | 14, same as live | 9.3 s | 2.3 s, same shots |

A block **does keep state between frames here**: it was called once a frame and still held every frame at the last one. Hosted it forgets.

**b. The camera** and **c. joints with toes**: one local Workflow (`frame-to-camera-and-toes.json`). In: file, frame number, the kicker's box. Its blocks import `pipeline/live/` and `pipeline/live/cam` as they are.

| Clip, frame | camera | from the live chain's camera | networks, solver | joints from live's (middle, worst) | toes from live's |
|---|---|---|---|---|---|
| Lamine Yamal 3066 | accepted, 0.797 | 0.0 px, 0.0 m | 0.1 s, 7.2 s | 0.04, 0.06 px | 0.01, 0.04 px |
| Pulisic 2664 | accepted, 0.825 | 0.0 px, 0.0 m | 0.2 s, 7.1 s | 0.04, 0.07 px | 0.04, 0.04 px |

Loading the networks takes 2.5 s more, once a process. This is the live chain's first way of finding a camera, on frames where it succeeds. Not in a block yet: the classical fallback, the search in other frames, following the camera.

## Every step of the chain

| Step | Hosted Workflow today | Local Workflow today (shown here) | Only outside a Workflow |
|---|---|---|---|
| Read the video file | in pieces of about 14 MB, one clip | **yes** | |
| Find the cuts | yes | **yes** | |
| Draw the sheets, fetch frames by number | no | one frame by number | **the sheets** |
| Pick the kick shots | **yes** | refused by the helper | |
| Contact frame, rough and exact, kicker's box | **yes** | refused by the helper | |
| Camera at contact: networks and solver | solver only | **yes** | |
| Camera: classical fallback, search in other frames | no | no | **yes** |
| Following the camera from picture to picture | no | no | **yes** |
| Joints, our RF-DETR Pose, no toes | yes | yes, model hosted | |
| Joints with toes, ViTPose | no | **yes**, needs the service on port 8782 | |
| Ball in the picture | yes | yes, models hosted | |
| 3D body at contact | yes | yes | |
| The motion | yes | yes | |
| Ball in 3D, speed, streaks | yes | yes | |
| The scene and the page | no | not tried | **yes** |

## Proposed split: three Workflows

```
 video file
    |
 1. VIDEO TO SHOTS        local     read the file, cuts, sheets of small pictures
    |   shots, fps, two sheets a shot (JPEG)
 2. SHOTS TO CONTACT      hosted    pick, rough contact, exact contact and the kicker's box
    |   for each picked shot: frame number, box
 3. CONTACT TO 3D         local     cameras, joints with toes, body, motion, ball
    |                               (our RF-DETR models and SAM 3 are asked at Roboflow, one picture at a time)
 motion, ball, cameras as JSON  ->  scene and page
```

| Boundary | Why there |
|---|---|
| 1 to 2 | Hosted has no video-file input and a limit of about 20 MB. After this step only small pictures have to leave the laptop. The exact contact step also needs about 70 frames a shot by number, which the runner fetches from the file |
| 2 to 3 | The cameras need the contact frame, and that comes from Gemini. So "video to pictures **and cameras**" cannot be one first Workflow. The cameras need our weights, which have no place hosted |
| none inside 3 | From the cameras on, every definition runs on either side. Here the maths is 3 to 17 times quicker and the video is at hand. To show more on Roboflow, everything after the cameras can go back to hosted without changing a definition |

**One runner.** `pipeline/workflows_hosted/e2e/run.py` already calls the definitions in turn. `engine.run(spec, inputs)` and `hosted.run(name, inputs)` both take the same inputs and give one row a picture, so the runner needs one table, definition to "here" or "hosted":

    where = {"video-to-shots": here, "kick3d-pick": hosted, "kick3d-contact": hosted, "kick3d-contact-exact": hosted, "cameras": here, "kick3d-motion": here, ...}

Each of the three is a group of definitions, not one JSON file: joints are asked in rings round contact, each placed by the one before, and the ball's streaks go round twice. The runner does those loops.

## Not proven

- The three Gemini Workflows on the local engine. If the helper allowed the call and Roboflow accepted it, 2 might run here as well, and the split would then be a choice and not a need.
- The split itself, from start to end, and any time saved by it. Only its pieces were run, on inputs of a finished run.
- Sheets, the camera's fallbacks and camera following as blocks. Until then 3 has steps outside a Workflow.
- Joints with toes fed into `kick3d-motion` in this set-up. `pipeline/workflows_hosted/motion/` did it hosted.
- Clips other than these two. The camera and toes: one frame a clip.
- Several local requests at once. The solver keeps things in modules, so two cameras in one process may disturb each other; the live chain uses separate processes.
- Another machine: the weights, ViTPose and the key helper are on this laptop.

## To revisit

1. Allow `POST https://api.roboflow.com/apiproxy/gemini` in the key helper, then run `compare.py --only kick3d-pick kick3d-contact kick3d-contact-exact`.
2. Camera fallbacks and following as blocks, in worker processes.
3. Swap `hosted.run` for `engine.run` in the runner for the maths steps and time a whole clip.
