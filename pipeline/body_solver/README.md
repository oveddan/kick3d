# Body solver: one jointed body fitted to every camera view

## What this is

The live run finds joints in each replay angle and triangulates them, one joint at a time. Nothing
there knows the joints belong to one body, so a shin can change length between two instants and a
left knee can be taken for a right one.

This folder fits a single jointed body to the joints of all views over the whole clip:

- limb lengths are fixed for the clip
- knees and elbows are hinges; feet and hips have limits
- left and right are chosen during the fit
- each view's clock may shift by up to 1.5 pictures
- the joint angles are smoothed a little, never the position of a foot

It runs after the live run's motion step, on its output, in about a second a clip.

## Where it came from

- Written in this project on 29 December 2026. All of the code here is our own, and it needs only
  numpy. No code or weights from anywhere else.
- The idea came from the body-model systems (SAM 3D Body and the like), which fit a body with fixed
  proportions after finding keypoints. We took the idea, not the code or the model.
- `experiments/body/body_rig/` is the same experiment done with Meta's published body rig in place of our own body.
  The two were measured on the same runs: `experiments/body/body_rig/table.py`.

## Status

In the live run since 29 December 2026, behind a switch that is off by default:
`KICK3D_BODY_SOLVER=1` makes `pipeline/workflows_run/run.py` fit the body after the motion step and send a
new event, `body3d_solved`, with the motion it started from as `before`. If the fit fails or takes
more than 10 seconds the run goes on without it and says so (`body_solver_failed`).

## Files

| file | what it is |
|---|---|
| `body.py` | the jointed body: what can turn, how far, and where its 19 points are |
| `evidence.py` | reads what each view saw: cameras, clocks, joints and toes in the pictures |
| `solver.py` | the fit over the whole clip |
| `ball_touch.py` | which foot played the ball (the one that swings, or passes nearest), and whether the ball has to place it because one view alone sees it |
| `fit.py` | fits one finished run, as a program |
| `runs.py`, `prepare_cases.py` | find stored runs and turn each into a test case |
| `measurements.py`, `measure.py` | score the fit against the live run's own 3D on every case |
| `table.py`, `look.py` | the tables below, and the bodies drawn over the pictures |
| `results/jointed.json` | the measured numbers, one stored run a line (39 runs) |
| `run_hook.patch` | the change that put it into the live run, as first written; applied by hand on 29 December |

## Running it

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/fit.py RUN_FOLDER_OR_EVENTS --out FILE   # one run
    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/measure.py                               # all stored runs
    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/table.py                                 # the tables
    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/test_body_solver.py

`table.py` prints, for every stored run, the error in each picture and with one view left out,
before and after the fit, and for each clip how far the kicking ankle at contact moves between
repeat runs.
