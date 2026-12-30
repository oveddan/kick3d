# 3D kicks from broadcast replay angles

Rebuilds a soccer player's kick in 3D, in meters on the pitch, from the replay angles of one broadcast highlight. The input is a video. The
output is the kicker's body over time, the ball and its speed, and the camera of each view, shown on a local web page.

This is a research project. Most of it was measured on a handful of clips, and it refuses or gets wrong some of them.

## The steps

Most steps are Roboflow Workflow definitions. Some are called on Roboflow's hosted service, the others run on the local machine: those that
read the video file, the camera networks and their solver, and the joints.

| | Step | Where it runs by default |
|---|---|---|
| 1 | Cut the video into shots | local |
| 2 | Pick the shots that show the kick, from sheets of small pictures | hosted (Gemini, inside a Workflow) |
| 3 | Find the picture in which the foot meets the ball, and the kicker's box | hosted (Gemini, inside a Workflow) |
| 4 | Solve each view's camera from the pitch markings | local (PnLCalib's networks, then our solver) |
| 5 | Find the kicker's joints in each view | local (ViTPose). With `KICK3D_POSE=rfdetr`: hosted, our fine-tuned RF-DETR Pose |
| 6 | Join the views into one 3D body at contact, then into a motion around it | hosted |
| 7 | Find the ball, and its path and speed in 3D | hosted (our RF-DETR ball detector, SAM 3) |
| 8 | Combine all of it into one scene | hosted |

Afterwards, and only if asked for, `pipeline/whole_move/` adds the rest of the move: the pass, the shot, and the other players in the play.
`pipeline/workflows_run/README.md` has the full chain, call by call, and every switch.

## What is where

| Folder | What is in it |
|---|---|
| `pipeline/` | everything a run executes, from the video to the 3D scene. `workflows_run/` runs the chain; `workflows_hosted/` and `workflows_local/` hold the Workflow definitions |
| `app/` | the pages that show a run (`explorer/`) and the file format of a 3D scene (`scene_format/`) |
| `training/` | labels, label tools, and the fine-tunes of the pose model (`pose_finetunes/`) and the ball detector |
| `experiments/` | studies done once, by topic, with their write-ups |
| `handmarks/` | joints marked by hand: the reference that other results are measured against |
| `tools/` | a local helper that holds API keys for a session (`keyhelper/`), scripts that start and check the live page (`demo/`) |
| `tests/` | the test suite |
| `docs/` | pages that draw how a run works |
| `scene/`, `v2/` | one data file each, from earlier versions, still read by the code |

In `pipeline/`, code and some comments name folders from `pipeline/` itself: `live/ball.py` is `pipeline/live/ball.py`.

Pictures, raw model answers, plans and working notes were taken out of this copy. Some write-ups still name them, and some experiment scripts
cannot run without them.

## Running it

**You cannot run the full chain from this repository alone.** It has only been run on the author's Mac. What you do not get:

- **The hosted models and Workflows.** The model ids and Workflow addresses point at a private Roboflow workspace. You would need your own
  workspace, your own trained models and your own ids. The ids are in `pipeline/` (`live/ball.py`, `live/joints.py`, `live/sequence.py`,
  `workflows_hosted/`, `workflows_run/`, `workflows_local/engine.py`), `training/` (`pose_finetunes/`, `ball_detector/`), some folders of
  `experiments/`, `app/explorer/src/live/workflow_link.ts` and `tools/keyhelper/keyhelper.py`.
- **The videos.** They are broadcast footage, so neither the clips nor pictures cut from them are included.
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
