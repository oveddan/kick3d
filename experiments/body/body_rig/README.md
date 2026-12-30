# Meta's body rig on the kicker

## What this is and where it came from

`pipeline/body_solver/` fits a jointed body of our own making to the joints seen in every camera view. This
folder is the same experiment with a published body in its place: Meta's MHR rig, a standard human
skeleton with joint limits, heels and a mesh. It was built on 29 December 2026 to see whether a
standard rig does better than ours. On the same 39 stored runs the two came out level
(`table.py`), so the live run does not use it.

What is ours and what is not:

| | from | in this repository? |
|---|---|---|
| the rig (skeleton, limits, proportions) | Meta, facebookresearch/MHR release v1.2.2, Apache 2.0 | no, downloaded (see Installing) |
| the maths library that poses the rig | Meta's Momentum, `pymomentum-core`, MIT | no, installed into `experiments/body/body_rig/.venv` |
| the fit over a whole clip, the loaders, the tables | written here (`fit.py`, `banded.py`, `rig.py`, `calibrate.py`, `compare.py`, `table.py`, `look.py`) | yes |
| `results.json` | the measured numbers, one stored run a line | yes |

No network from SAM 3D Body or any other pose model is used here: the rig is only a skeleton, and
the joints it is fitted to are the live run's own.

## How it works

One MHR rig, one size, fitted over the clip to the joints of every view, so a limb cannot change
length. Meta's Momentum gives the rig, its start pose, and how every joint in a picture, joint limit
and foot on the grass changes with each parameter. The step over all instants at once is ours
(`banded.py`, numpy): Momentum's sequence solver has no term for a change of *speed* and none for
the clocks of the views, and both were needed.

    experiments/body/body_rig/.venv/bin/python experiments/body/body_rig/fit.py RUN_FOLDER_OR_EVENTS --out FILE    # one run
    experiments/body/body_rig/.venv/bin/python -B experiments/body/body_rig/compare.py [--points FOLDER]           # all stored runs
    pipeline/workflow/.venv/bin/python -B experiments/body/body_rig/table.py [--clips]   # chain / home-made solver / rig
    pipeline/workflow/.venv/bin/python -B experiments/body/body_rig/look.py POINTS RESULTS.json FOLDER     # over the pictures
    experiments/body/body_rig/.venv/bin/python -B experiments/body/body_rig/test_body_rig.py

`fit.py` reads `motion.json` of a finished run. The loader and yardsticks are `pipeline/body_solver/`'s.

## Installing

`python3.12 -m venv experiments/body/body_rig/.venv`, then `pip install -r experiments/body/body_rig/requirements.txt` (643 MB on
disk, most of it torch, which both packages ask for; the fit does not call it). The rig files are
`assets.zip` (199 MB) of release v1.2.2 of facebookresearch/MHR, sha256
`e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94`, unpacked to `assets/`. Only
`lod6.fbx` and `compact_v6_1.model` are read; the large mesh files were deleted after unpacking.

Licences, from the files that came with them:

| what | licence file says |
|---|---|
| pymomentum-core 0.1.117.post0 | "MIT License / Copyright (c) Meta Platforms, Inc. and affiliates." |
| mhr 1.2.2 (not called by the fit) | "Apache License / Version 2.0, January 2004" |
| rig files, `assets/LICENSE.txt` | "Apache License / Version 2.0, January 2004" |

SAM 3D Body's checkpoint and regressor are not used.

## The rig

127 joints, 204 parameters; centimetres, y up, x to its left, z forward, 172.6 cm tall in the neutral
pose. Our world: metres, x into the pitch, y along the goal line, z up. `rig.Frames` is the only place
where they meet. Every instant has its own frame on the pelvis, so the root's angles stay near zero
and never lock. Angles are radians; the root's place and the sizes are in units of 10 cm.

Free, 49: root 6, spine 6, neck 3, each arm 6, each leg 7, and 8 sizes shared by all instants
(mirrored left and right). One overall scale comes from thighs, shins and trunk before the fit.
Locked: fingers, wrists, jaw, eyes, toe joint, body shape, and the rig's "flexible" parameters.

Limits, from the rig's file (`_` = both sides):

| | |
|---|---|
| spine, each of 2 | twist ±0.9, lean ±0.7, bend -0.5..1.5 |
| neck | twist ±0.8, lean ±0.5, bend -0.6..0.5 |
| _clavicle | ry 0..0.5, rz ±0.3 |
| _uparm | twist -1.5..1.8, ry -1..1.2, rz -1.2..2 |
| _elbow_bend | -0.5..2 |
| _upleg | twist -1.5..0.8, ry -1.6..0.6, rz -2.5..1 |
| _knee_bend | 0..2.8 |
| _lowleg_twist, _foot_bend, _foot_lean0 | -1..1.2, ±1, -1..0.6 |

## Where our joints sit on it

- By hand: shoulder, elbow, wrist, hip, knee and ankle are the rig's own joints. The heel is from the
  rig's anatomy; no picture shows it. The big toe's height is 1 cm above the sole.
- Solved on stored runs with three or more views, one vote a clip (`calibrate.py`, kept in
  `attachments.json`): nose, eyes, ears, and how far the big toe is from the ankle. Offsets
  solved without a clip gave the same table on that clip.

## The fit

1. Left and right of arms and legs are settled per view and picture, before the fit, and asked
   again in every round.
2. Five starts: settled points; the same with legs or arms exchanged; the chain's body; the chain's
   body without limbs of a wrong length. The two cheapest are followed to the end.
3. Each step solves all poses, the sizes and a clock for every view (up to 1.5 pictures) together.
   Heavy-tailed misses, limits, feet above the grass, and a weak hold on changes of speed. Nothing
   holds places or speeds themselves.

`measured` in the output is true where two or more places saw the joint within 10 cm of the body near
that time. Everything else, and always the heels, is placed by the rig. `pose` has all that a mesh
needs.

## What it brings (39 stored runs, 34 fitted, 7 clips; `results.json`)

The live chain refused the other five before there was a body to start from: all three Vinicius runs,
one Ronaldo, one Serie A. Mean of clips, each the middle of its runs:

| | chain | home-made | rig |
|---|---|---|---|
| limb length variation, % | 24 | 0 | 0 |
| px to the pictures, middle / p90 | 2.4 / 9.0 | 2.9 / 8.6 | 2.9 / 8.7 |
| px to a view left out, middle / p90 | 6.4 / 17.3 | 6.4 / 17.5 | 6.3 / 17.7 |
| cm to our hand-steered scenes, middle / p90 | 10.7 / 24 | 11.4 / 21 | 11.6 / 21 |
| of that ankles / toes | 12.3 / 12.9 | 13.1 / 14.6 | 13.7 / 15.6 |

Level with the home-made solver, not better. Two-view runs keep a wrong depth (Serie A: 22 to 27 cm
from the scene). The scenes are our own earlier work, not ground truth.

Without smoothing, p90 to the scenes doubled (24 to 47 cm; tried on an earlier version of the step),
so the hold on changes of speed stays. Settings were chosen on all clips together, except that the
free clocks and the extra starts came from looking into Serie A; all clips were then run again.
