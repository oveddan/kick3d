# 3D kicks from broadcast replay angles

Rebuilds a soccer player's kick in 3D, in meters on the pitch, from the replay angles of one broadcast highlight. The input is a video. The
output is the kicker's body over time, the ball and its speed, and the camera of each view, shown on a local web page.

![Four replay angles of a bicycle kick with the scorer's joints drawn on each, then the kick as a 3D figure on a pitch, with the ball's path](docs/media/bicycle-kick.gif)

*Four TV replay angles of Christian Pulisic's bicycle kick with the detected joints, then the same kick rebuilt in 3D, slowed to one-fifth speed.*

This is a research project. Most of it was measured on a handful of clips, and it refuses or gets wrong some of them.

## The steps

![Chart of the steps, from the video through cuts, shots picked, contact, camera, joints, 3D body, 3D motion, body solver and ball to the whole move, each marked as a laptop or a Roboflow Workflow](docs/media/pipeline-step-chart.png)

*The steps in one run of the bicycle kick. "Laptop" in the chart is "local" in the table.*

Most steps are Roboflow Workflow definitions. Some are called on Roboflow's hosted service, the others run on the local machine: those that
read the video file, the camera networks and their solver, and the joints. The table is what a run does by default,
unless a row says otherwise.

| | Step | Workflow definition | Where it runs | What does the work |
|---|---|---|---|---|
| 1 | Cut the video into shots | [`video-to-shots`](pipeline/workflows_local/video-to-shots.json) | local | custom Python block: reads the video, finds the cuts |
|  | The same with `--cuts hosted` | [`video-to-pieces`](pipeline/workflows_run/local/video-to-pieces.json), [`kick3d-piece-cuts`](pipeline/workflows_run/hosted/kick3d-piece-cuts.json), [`kick3d-join-cuts`](pipeline/workflows_run/hosted/kick3d-join-cuts.json) | the first local, the others Roboflow hosted | custom Python blocks: the file is sent in pieces |
| 2 | Draw sheets of small pictures of each shot | [`sheet-frames`](pipeline/workflows_run/local/sheet-frames.json), [`kick3d-sheets`](pipeline/workflows_run/hosted/kick3d-sheets.json) | local | custom Python blocks |
|  | Pick the shots that show the kick | [`kick3d-pick`](pipeline/workflows_hosted/kick3d-pick.json) | Roboflow hosted | Gemini blocks; custom Python blocks read the answers and apply the rule |
| 3 | Find roughly when the foot meets the ball | [`kick3d-contact`](pipeline/workflows_hosted/kick3d-contact.json) | Roboflow hosted | Gemini block |
|  | Cut out the pictures around that moment | [`contact-frames`](pipeline/workflows_run/local/contact-frames.json) | local | custom Python block |
|  | Find the exact picture, and the kicker's box | [`kick3d-contact-exact`](pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json) | Roboflow hosted | three Gemini blocks; custom Python blocks draw the sheets between them |
| 4 | Solve each view's camera from the pitch markings | [`contact-to-camera`](pipeline/workflows_run/local/contact-to-camera.json) | local | custom Python blocks: PnLCalib's two networks, then our solver |
|  | Follow the camera through the pictures around contact | [`follow-camera`](pipeline/workflows_run/local/follow-camera.json) | local | custom Python block |
| 5 | Find the kicker's joints and toes in each view | [`contact-joints`](pipeline/workflows_run/local/contact-joints.json), [`kicker-joints`](pipeline/workflows_run/local/kicker-joints.json) | local | custom Python blocks: ViTPose |
|  | The same with `KICK3D_POSE=rfdetr`, or if ViTPose does not answer | [`kick3d-picture`](pipeline/workflows_hosted/kick3d-picture.json), [`kick3d-motion-joints`](pipeline/workflows_hosted/motion/kick3d-motion-joints.json) | Roboflow hosted | our fine-tuned RF-DETR Pose, asked at four turns of the picture |
|  | The crops and toes that go with it | [`kicker-crops`](pipeline/workflows_run/local/kicker-crops.json), [`contact-toes`](pipeline/workflows_run/local/contact-toes.json) | local | custom Python blocks; ViTPose for the toes |
| 6 | Join the views into one 3D body at contact | [`kick3d-body`](pipeline/workflows_hosted/kick3d-body.json) | Roboflow hosted | custom Python block: triangulation |
|  | Turn cameras, clock and joints of a view into numbers | [`view-to-numbers`](pipeline/workflows_run/local/view-to-numbers.json) | local | custom Python blocks |
|  | Make the 3D motion around contact | [`kick3d-motion-further`](pipeline/workflows_run/hosted/kick3d-motion-further.json) | Roboflow hosted | custom Python blocks: triangulation over time |
|  | Fit one body with limbs of fixed length (off unless `KICK3D_BODY_SOLVER` is set) | [`body-solver`](pipeline/workflows_run/local/body-solver.json); the same for Roboflow: [`kick3d-body-solver`](pipeline/workflows_run/hosted/kick3d-body-solver.json) | local; hosted with `KICK3D_BODY_SOLVER=hosted` | custom Python block: body solver |
| 7 | Cut out the places where the ball may be | [`ball-crops`](pipeline/workflows_run/local/ball-crops.json) | local | custom Python block |
|  | Find the ball in them | [`kick3d-ball-looks`](pipeline/workflows_run/hosted/kick3d-ball-looks.json) | Roboflow hosted | our RF-DETR ball detector, with SAM 3 as fallback |
|  | Find the ball where it is only a streak | [`kick3d-ball-streaks`](pipeline/workflows_hosted/motion/kick3d-ball-streaks.json) | Roboflow hosted | custom Python block, no model |
|  | Work out its path and speed in 3D | [`kick3d-ball`](pipeline/workflows_hosted/motion/kick3d-ball.json) | Roboflow hosted | custom Python block |
| 8 | Combine all of it into one scene | [`kick3d-combine`](pipeline/workflows_run/hosted/kick3d-combine.json) | Roboflow hosted | custom Python block |
| After | The whole move: the ball in every picture, its path and touches | [`kick3d-ball-looks`](pipeline/workflows_run/hosted/kick3d-ball-looks.json), [`kick3d-ball-track`](pipeline/workflows_run/hosted/kick3d-ball-track.json) | Roboflow hosted | our RF-DETR ball detector, SAM 3; custom Python blocks: triangulation, touches |
|  | The whole move: who the goalkeeper is | [`kick3d-who-goalkeeper`](pipeline/workflows_hosted/who_goalkeeper/kick3d-who-goalkeeper.json) | Roboflow hosted | Gemini block |
|  | The whole move: cameras, clocks, players | no Workflow: local code in [`pipeline/whole_move/`](pipeline/whole_move/) | local, with calls to a model hosted by Roboflow | Python; RF-DETR's stock pose model finds people, ViTPose draws the joints |

The hosted Workflows are in a private workspace; their definitions are the JSON files here, and scripts such as
[`pipeline/workflows_hosted/save.py`](pipeline/workflows_hosted/save.py) create a Workflow from the file (our workspace's name is written in
them, so put in your own).

![A soccer pitch from above with four cameras around it, each with its distance from the ball](docs/media/cameras-around-the-pitch.png)

*Step 4: where the four solved cameras stood, and how far each was from the ball.*

![Four cards with the same picture of the bicycle kick, each with the joints one model found: RF-DETR keypoints, Gemini 4 Argon, SAM 3D Body and ViTPose](docs/media/joint-models-compared.png)

*Step 5: the joints from four models on one frame, the side angle at contact. The pipeline uses ViTPose (D).*

![A 3D figure in mid bicycle kick, with colored lines from four shots meeting at its joints](docs/media/views-meet-in-one-body.png)

*Step 6: lines of sight from four shots meet in one body.*

Afterwards, and only if asked for, `pipeline/whole_move/` adds the rest of the move: the pass, the shot, and the other players in the play.

![The scorer, the goalkeeper and the player who crossed the ball as 3D figures on the pitch, with the ball's path](docs/media/whole-move-at-contact.png)

*The whole move at contact: the scorer, the goalkeeper, and the player who crossed the ball.*

`pipeline/workflows_run/README.md` has the full chain, call by call, and every switch.

## What is where

| Folder | What is in it |
|---|---|
| `pipeline/` | everything a run executes, from the video to the 3D scene. `workflows_run/` runs the chain; it, `workflows_hosted/` and `workflows_local/` hold the Workflow definitions |
| `app/` | the pages that show a run (`explorer/`) and the file format of a 3D scene (`scene_format/`) |
| `training/` | labels, label tools, and the fine-tunes of the pose model (`pose_finetunes/`) and the ball detector |
| `experiments/` | studies done once, by topic, with their write-ups |
| `handmarks/` | joints marked by hand: the reference that other results are measured against |
| `tools/` | a local helper that holds API keys for a session (`keyhelper/`), scripts that start and check the live page (`demo/`) |
| `tests/` | the test suite |
| `docs/` | pages that draw how a run works, and the pictures on this page (`media/`) |
| `scene/`, `v2/` | one data file each, from earlier versions, still read by the code |

In `pipeline/`, code and some comments name folders from `pipeline/` itself: `live/ball.py` is `pipeline/live/ball.py`.

Apart from the pictures on this page, pictures, raw model answers, plans and working notes were taken out of this copy. Some write-ups still
name them, and some experiment scripts cannot run without them.

## Running it

**You cannot run the full chain from this repository alone.** It has only been run on the author's Mac. What you do not get:

- **The hosted models and Workflows.** The model ids and Workflow addresses point at a private Roboflow workspace. You would need your own
  workspace, your own trained models and your own ids. The ids are in `pipeline/` (`live/ball.py`, `live/joints.py`, `live/sequence.py`,
  `workflows_hosted/`, `workflows_run/`, `workflows_local/engine.py`), `training/` (`pose_finetunes/`, `ball_detector/`), some folders of
  `experiments/`, `app/explorer/src/live/workflow_link.ts` and `tools/keyhelper/keyhelper.py`.
- **The videos.** They are broadcast footage, so neither the clips nor pictures cut from them are included, except in the GIF and the step 5 picture above.
- **The model weights.** PnLCalib's code and weights are expected in `pipeline/autocam/downloads/`; ViTPose comes from Hugging Face.
- **A tested setup.** The live chain and the tests use a Python environment at `pipeline/workflow/.venv` that also holds Roboflow's `inference`
  package. No file here lists everything in it. `pyproject.toml` lists only `numpy`, `scipy` and `opencv-python-headless` (Python 3.10 or
  later), with `pytest` for development.

What the files do define:

    npm ci                  # the web page's packages, from package-lock.json
    npm run typecheck
    npm run build           # compiles the pages in app/explorer/

With that Python environment in place, these are the commands the author uses:

    pipeline/workflow/.venv/bin/python -B -m pytest tests -q
    pipeline/workflow/.venv/bin/python -B app/explorer/serve_live.py        # then open http://localhost:8781/live.html

Tests that need a video, weights or stored runs are skipped when those are missing. `app/explorer/README.md` describes the page and its
events. Scripts that call paid services read their keys from 1Password; `tools/keyhelper/README.md` lists the environment variables to set.

## License

MIT: see [LICENSE](LICENSE). It covers the code in this repository. The models and code it calls keep their own licenses, listed below.
The replay footage visible in the pictures belongs to its broadcaster and is not covered by the MIT license.

## Third-party models and code

Licenses are given only where a file in this repository states them.

| What | How it is used | License |
|---|---|---|
| three.js | npm package, and a copy in `pipeline/ronaldo/auto/viewer/vendor/` | MIT |
| PnLCalib | imported by the camera step; not included | code GPL, weights CC BY 4.0 |
| ViTPose+ and ViTPose++ | joints; not included | not stated for the versions used |
| RF-DETR, SAM 3, Gemini | through Roboflow Workflows | not stated here |
| `inference` (Roboflow) | runs the local Workflows; `pipeline/cuts_cloud/video_file_input.patch` is a patch for it | not stated here |
| TransNetV2, PySceneDetect | compared in the shot-cut benchmark | not stated here |
| SAM 3D Body | an experiment, hosted by fal | Meta's SAM License |
| MHR rig, Momentum | an experiment, `experiments/body/body_rig/`; not included | Apache-2.0, MIT |

The other packages are in `pyproject.toml`, `package.json` and `package-lock.json`.
