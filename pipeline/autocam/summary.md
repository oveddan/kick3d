# Solving each shot's camera from the pitch markings, with no hand marks (issue #36)

**Result: on the six shots not used in development, 3 get an automatic camera at the contact frame and 3 are refused; on their other frames 19 of 36 are accepted.** The accepted contact cameras are on average 1.8 to 2.3 px from the hand cameras (worst single point 7.6 px). The other 19 are at most 8.3 px off on a per-frame mean, but up to 24.8 px at the worst single point. The four development shots do better (4 of 4 contact, 19 of 24 other frames), and are not a test.

| | frames | accepted | median of per-frame mean px | worst per-frame mean px | worst single point px |
|---|---|---|---|---|---|
| contact, development shots | 4 | 4 | 3.1 | 8.4 | 23.1 |
| contact, other shots | 6 | 3 | 1.8 | 2.3 | 7.6 |
| other frames, development shots | 24 | 19 | 1.7 | 5.1 | 23.6 |
| other frames, other shots | 36 | 19 | 2.0 | 8.3 | 24.8 |

Method: the learned model (PnLCalib MV) first; the classical search where the learned one gives nothing or scores worse on the picture; refuse the rest. Its accepted count is by construction the union of the two methods, so 38 of 60 against 36 and 29 is not evidence that combining is better. Scores are compared at 3 decimals, and 28 of the 33 frames both accept are exact ties, which go to the learned one. It cannot be shown that this rule was chosen before the results were seen.

The hand cameras are **not ground truth**. "Px from hand" is disagreement between two solves.

## Contact frames

Mean / max px between known pitch points (every 1 m along the markings and goal, inside the picture), camera position difference, focal difference.

| clip, shot | a. classical | b. learned (PnLCalib MV) + paint | c. SAM 3 outlines + classical |
|---|---|---|---|
| Pulisic live | 2.3 / 6.5, 0.7 m, +1.1% | 2.1 / 6.6, 0.9 m, +1.2% | 2.1 / 6.6, 0.9 m, +1.2% |
| Pulisic front (dev) | 4.8 / 17.5, 6.7 m, +6.1% | 4.9 / 17.3, 6.4 m, +5.8% | 4.9 / 17.5, 6.5 m, +6.0% |
| Pulisic side (dev) | 1.3 / 7.5, 0.4 m, +0.2% | 1.3 / 7.0, 0.4 m, +0.2% | 1.3 / 7.0, 0.4 m, +0.2% |
| Pulisic low | refused (camera was wrong) | no camera | no camera |
| Pulisic in-goal | refused (wrong) | no camera | refused (wrong) |
| Ronaldo live (dev) | 0.9 / 2.4, 0.1 m, -0.1% | 0.9 / 2.4, 0.1 m, -0.1% | 0.9 / 2.4, 0.1 m, -0.1% |
| Ronaldo high_wide | 1.8 / 7.6, 0.6 m, -0.9% | 1.8 / 7.6, 0.6 m, -0.9% | 1.8 / 7.7, 0.6 m, -0.9% |
| Ronaldo behind | 1.9 / 6.2, 0.8 m, +1.8% | 1.8 / 5.5, 0.8 m, +1.7% | 5.2 / 18.2, 1.1 m, -3.4% |
| Ronaldo side_slow (dev) | 8.4 / 23.1, 1.8 m, -3.5% | no camera | 8.3 / 22.9, 1.7 m, -3.4% |
| Ronaldo pitch_level | refused, though it was 1.4 / 3.7 px, 0.1 m, +0.4% | no camera | refused (wrong) |

- **dev** = these four contact frames were used while writing the code and setting the limits, so they are not a test; other frames of the same four shots are not independent of them either. The limits are meant to have been set on development frames only and the other six first scored in the final run, but there is no run history to verify either. All ten pictures had been looked at before any code was written.
- The Pulisic close-up (4361) has no hand camera and was not tried.
- PnLCalib (MV), mean px from hand on Pulisic live and side, Ronaldo live, high_wide and behind:
  - **network alone** (PnP on its points, no least-squares solver): 3.6 to 10.8 px; 37.5 px on Pulisic front.
  - **network plus solver**, before the paint step: 2.8 to 7.7 px; 44.4 px on Pulisic front.
  - "Alone" still uses the solver for one thing: which of several PnP starts is kept.
- Its single-view weights (SV) gave an accepted camera, after the paint step, in only 3 of 10 shots.

## Leave one marking out

One marking removed, camera solved again, the removed one predicted. Median / worst px, combined choice per shot. The refusal rule looks only at the median, so an accepted shot can miss one marking badly: 35.3 px on Ronaldo side_slow. The removed marking's pixels had been found with all markings in, so this is a little flattering.

| Pulisic live | front | side | Ronaldo live | high_wide | behind | side_slow |
|---|---|---|---|---|---|---|
| 1.3 / 2.2 (classical) | 1.3 / 5.0 | 1.0 / 4.3 | 1.9 / 2.9 | 1.5 / 13.2 | 4.0 / 8.4 | 5.6 / 35.3 (classical) |

## Six other frames per shot

Accepted, out of 6. "Combined" is the rule above. * = development shot.

| shot | classical | learned | combined | median px from hand, combined |
|---|---|---|---|---|
| Pulisic live | 6 | 6 | 6 | 2.0 |
| Pulisic front * | 1 | 4 | 4 | 4.5 |
| Pulisic side * | 6 | 6 | 6 | 1.5 |
| Pulisic low | 0 | 3 | 3 | 5.4 |
| Pulisic in-goal | 0 | 0 | 0 | - |
| Ronaldo live * | 6 | 6 | 6 | 1.1 |
| Ronaldo high_wide | 5 | 4 | 5 | 1.1 |
| Ronaldo behind | 2 | 5 | 5 | 2.6 |
| Ronaldo side_slow * | 3 | 2 | 3 | 2.0 |
| Ronaldo pitch_level | 0 | 0 | 0 | - |
| **all** | **29** | **36** | **38** | |

The worst accepted camera was classical, Pulisic front, offset -80: 21.7 px on the mean and 71 px at its worst point. The combined choice used the learned one there (4.2 px mean). All 38 combined cameras are within 10 px on the per-frame mean, but 9 have a point more than 10 px off (worst 24.8 px).

## When it refuses

It refuses if fewer than 5 markings are confirmed on real paint, under 75% of the visible template lies on paint, under 70% of the goal frame matches, the median over left-out markings of the miss is more than 6 px (so single markings can be missed by far more), or the markings fix the position to worse than 8% of the distance. The goal test is skipped when too little of the goal is visible (2 of the 45 accepted combined cameras; `goal_checked` in `results.json`).

- Every accepted camera from either method was within 22 px of the hand one on the per-frame mean (71 px at the worst single point; 24.8 px for the combined choice); every camera that was hundreds of px wrong on the mean was refused.
- 14 of the 45 accepted combined cameras miss at least one left-out marking by more than 6 px (worst 35.3 px).
- It is too strict for low cameras. Ronaldo pitch_level was solved at contact but refused, because far lines are too thin to see there: the hand camera itself only gets 59% of the template on paint. The limits were not changed after seeing this.
- Two long-lens warnings: Ronaldo side_slow passes narrowly (position known to about 4.6% of the distance, one left-out marking missed by 35 px). In Pulisic front the camera sits 6 to 7 m further back than the hand one, more than its own error estimate (0.6 m) allows, so that estimate is too optimistic or one of the cameras is off.

## One camera position for the whole shot

Accepted frames of a shot solved together with one position and one lens bend. Mean px from hand, separate -> shared:

Pulisic live 2.1 -> 2.1, front 4.5 -> 4.2, side 1.6 -> 1.6, low 6.2 -> 4.7 (3 frames, not the contact frame); Ronaldo live 1.1 -> 0.6, high_wide 1.3 -> 1.6, behind 2.4 -> 1.6, side_slow 3.8 -> 2.1.

Closer in 5 of 8, about the same in 2, further in 1. The side_slow contact frame goes from 8.4 to 4.7 px. The hand cameras also use one position in most shots, which favours this comparison.

## Does the player move?

Automatic cameras swapped in for the hand ones, same pixels, joints triangulated again at contact:

- **Ronaldo:** hip 1.0 cm (height +0.6), kicking ankle 1.6 cm (+1.1). Real by-eye pixel marks, five shots; pitch_level keeps its hand camera.
- **Pulisic:** hip 1.8 cm (height +0.2), kicking ankle 2.0 cm (+0.2). Pixels made from the stored 3D body and the hand cameras, so this shows only the camera effect; low keeps its hand camera.

Where a shot is refused, its hand camera stays, so these numbers understate the effect of going fully automatic, and are not the accuracy of an automatic pipeline.

## What could run in Roboflow and what could not

- **Could:** SAM 3 line outlines (tested, 10 calls through the key helper). They did not beat the free classical line finder, and made Ronaldo behind worse.
- **Probably could, not tested:** Roboflow's hosted field keypoint model. It is not needed for this result. From memory, not checked: host `serverless.roboflow.com`, path `/football-field-detection-f07vi/<version>`; the helper would have to allow it.
- **Not as a stock block, as far as I know (not checked):** PnLCalib's networks, the line assignment search, the paint search and the solver. They would need custom Python or our own machine.

## Not tested

- Any other match, stadium or pitch size. Both use a 105 x 68 m template.
- A strict hold-out where the removed marking is searched for again from scratch.
- Carrying an accepted camera to refused frames in the same shot. This is the obvious next step for Pulisic low.
- The full body fit with automatic cameras; only four joints (Ronaldo) and three (Pulisic) were re-triangulated.
- Finding the shots or the contact frame automatically.

## Practical

- PnLCalib: github.com/mguti97/PnLCalib, commit in `downloads/pnlcalib_code/COMMIT`; code GPL, weights CC BY 4.0 per its README. Check the licence before shipping it. Weights were loaded as plain tensors only.
- About 0.3 s per frame for the networks, then minutes per frame for the search and refinement on a busy machine.
- Cost: 10 SAM 3 calls. No price per call is documented here, so the dollar figure is unknown.

## Files

`lines.py` (line finder), `assign.py` (search, refinement), `learned.py` + `learned_solve.py` (PnLCalib), `sam_lines.py` + `run_sam.py`, `judge.py` (refusal), `evaluate.py`, `run_all.py`, `post.py`, `results.json` (`split`, `combined_choice`, `errors`), `figs/`. `work/` and `downloads/` are ignored by git, and so are the pictures (footage).

Exceptions: the stored run recorded none at whole-method level. Ones caught inside the solver or paint search were dropped silently then; they are counted per frame from the next full run on, and cannot be recovered without re-solving. `post.py` was re-run for this write-up; the camera searches were not. The network-alone numbers come from redoing PnP on the cached network answers.

    uv run python pipeline/autocam/frames_list.py
    uv run --no-project --python 3.12 --with torch --with numpy --with pyyaml --with opencv-python-headless --with scipy python pipeline/autocam/learned.py
    uv run python pipeline/autocam/run_all.py all.json all && uv run python pipeline/autocam/run_sam.py && uv run python pipeline/autocam/post.py
