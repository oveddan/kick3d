# kick-pose-v10: run C again, on labels a person checked

**The checked labels made no difference we can measure.** Two identical trainings score like run C on every test. Few labels changed: 25 pictures left out and 39 of 5,032 joints different.

**ViTPose+ huge is still the most accurate where the test is fair to it.** On ankles marked from nothing it misses by 1.5% of his height (n=69), run C by 2.3%, stock by 22.4%.

Models: `3d-sports/kick-pose-v10-1-rfdetr-keypoint-two-stage-t1` (a) and `-t2` (b). No reason to replace run C.

## A. Models on the 25 checked Lamine Yamal pictures

Never trained on. Median miss, % of his height. "Over 10" counts misses over 10%.
**He corrected ViTPose's own proposals, so a joint he left alone agrees with ViTPose by construction. The first four rows are not a fair win for ViTPose.**

| Joints seen, his labels as he left them | n | ViTPose | stock | run C | a | b |
|---|---|---|---|---|---|---|
| Ankles | 48 | 0.0 | 1.2 | 0.8 | 1.1 | 1.0 |
| Knees and hips | 99 | 0.0 | 1.8 | 1.2 | 1.4 | 1.2 |
| Shoulders, elbows, wrists | 138 | 0.0 | 1.1 | 0.9 | 1.0 | 0.9 |
| Shoulders to ankles, over 10 | 285 | 1 | 24 | 12 | 12 | 13 |
| **Only joints he moved**, shoulders to ankles | 4 | 2.7 | 3.0 | 3.3 | 3.3 | 3.3 |
| **Only joints he moved**, toes | 14 | 2.0 | none | none | none | none |
| Hidden joints (elbows, wrists) | 10 | 0.1 | 8.6 | 7.1 | 4.0 | 4.4 |
| Pictures with left and right exchanged | 25 | 0 | 1 | 2 | 2 | 2 |

- Four moved joints are too few to rank anything. Toes, all 48 seen: ViTPose 0.1.
- Run C against stock, paired: better by 0.3 (90% interval 0.1 to 0.4).
- Run C's two swaps are `yamal_6_03083` and `yamal_8_03741`. Legs only; drawn and looked at, his labels look right.
- **After a model's fixes to his labels** 12 of these 17-joint labels differ, all only in the mark (seen, hidden, not there), none in place. 7 toes differ, 5 of them moved. Medians change by at most 0.1 for seen joints: ankles (n=46) 0.0, 1.2, 0.7, 1.0, 1.0. Shoulders to ankles over 10 (n=278): 0, 22, 11, 10, 11. Swaps are the same.

**How big is the bias?** The 36 Pulisic pictures were marked with no proposal shown. There ViTPose misses ankles by 1.5, not 0.0.

| Pulisic ankles, marked from nothing | n | ViTPose | stock | run C | a | b |
|---|---|---|---|---|---|---|
| All 36 pictures, median | 69 | 1.5 | 22.4 | 2.3 | 2.3 | 1.9 |
| All 36 pictures, over 10 | 69 | 8 | 39 | 16 | 14 | 11 |
| Toes, median | 60 | 2.8 | none | none | none | none |

24 of the 36 are views that run C, a and b trained on, at other frames. ViTPose was given his box; the others find him.

## Other checked pictures, shoulders to ankles, seen

**Run C, a and b trained on these.** Only ViTPose (by construction) and stock are untrained here.

| Clip | Pictures | n (moved) | ViTPose | stock | run C | a | b |
|---|---|---|---|---|---|---|---|
| Serie A | 11 | 127 (2) | 0.0 | 1.8 | 1.2 | 1.2 | 1.2 |
| Bellingham | 4 | 42 (4) | 1.2 | 21.5 | 2.1 | 2.8 | 2.0 |
| Pulisic low | 1 | 11 (1) | 0.0 | 22.6 | 1.4 | 3.5 | 3.6 |

## B. Scored as run C was

| | n | stock | run C | a | b |
|---|---|---|---|---|---|
| Pulisic front, ankles, by hand | 24 | 4.0 | 1.6 | 1.7 | 1.7 |
| the same, over 10 | 24 | 10 | 2 | 4 | 4 |
| Pulisic front, shoulders to ankles, our labels | 324 | 6.6 | 3.5 | 3.3 | 3.4 |
| Yamal, exchanged, of 44 | 44 | 0 | 1 | 1 | 1 |
| Yamal, shoulders to ankles, against ViTPose | 502 | 1.2 | 0.9 | 1.1 | 1.0 |

Every paired comparison of a or b with run C: cannot tell. The plan's rule for "better" is not met.

## What differs from run C's training set

- Training 257 pictures (was 281), validation 39 (was 40). Left out: 19 "cannot tell", 1 dropped, 5 with a known misplaced joint.
- He swapped the legs in 6 pictures. Two match run C's own 3D fixes, one also needed the hips, three are new: 18 joints in 4 pictures.
- 16 pictures corrected joint by joint: 7 joints moved, 6 now hidden, 8 now not labelled.
- `yfb_8_02562` was "cannot tell", then corrected by him; it is in.

## Built before his later answers

The set was built at 20:01 UTC. `drift.json` lists what changed after: 13 pictures. **Five went in with the legs the other way round from his answer now**: `ronaldo_low_02919`, `yfb_1_00649`, `yfb_2_00953`, `yfb_4_01385`, `yfb_6_02104`. Four more he has since dropped. So this is not a test of the final labels.

## Limits

- Not checked by a person: most training pictures. The four new Bellingham swaps show that more wrong sides are left.
- One unseen kick, one player. Two trainings give a rough idea of chance, not a measured spread.
- Held-out check: by name, split and source frame (0 of 145 shared). By picture content, run C's check of the same pictures is relied on.
- `training/labels/export.py` handles "hard to tell" as it should (17 of 17 became not labelled). It draws the box round the labelled joints only, so the box can shrink. Run C's boxes were kept here.

Files: `plan.md`, `manifest.json`, `results.json`, `checked_his.json`, `checked_fixed.json`, `epochs_a.json`, `epochs_b.json`. Code: `build.py`, `rf.py`, `evaluate.py`, `checked.py`, `drift.py`.

# Training c: the same recipe on his final labels

**By the rule set before the run, c is not better than run C, a or b. It is the best hint so far that the labels help: fewer big misses, and no left and right swaps on Yamal. One training cannot settle it.**

Model `3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1`, training `3b03cf639c7762dbb9ae`, 21 minutes. Version 2 of the project. Plan: `plan_c.md`.

| | n | ViTPose | stock | run C | a | b | c | c beside the spread |
|---|---|---|---|---|---|---|---|---|
| Pulisic front ankles, by hand, median | 24 | not in this test | 4.0 | 1.6 | 1.7 | 1.7 | 2.0 | outside, worse |
| the same, over 10 | 24 | not in this test | 10 | 2 | 4 | 4 | 2 | inside |
| Pulisic front, shoulders to ankles, our labels, median | 324 | not in this test | 6.6 | 3.5 | 3.3 | 3.4 | 3.2 | inside |
| the same, over 10 | 324 | not in this test | 131 | 46 | 40 | 45 | 26 | outside, better |
| All 36 hand-marked, ankles, median | 69 | 1.5 | 22.4 | 2.3 | 2.3 | 1.9 | 1.8 | inside |
| the same, over 10 | 69 | 8 | 39 | 16 | 14 | 11 | 8 | inside |
| 25 Yamal, his labels, ankles, median | 48 | 0.0 | 1.2 | 0.8 | 1.1 | 1.0 | 0.8 | inside |
| 25 Yamal, his labels, shoulders to ankles, median | 285 | 0.0 | 1.3 | 1.0 | 1.1 | 1.0 | 1.1 | inside |
| the same, over 10 | 285 | 1 | 24 | 12 | 12 | 13 | 5 | outside, better |
| 25 Yamal, fixed labels, shoulders to ankles, median | 278 | 0.0 | 1.2 | 1.0 | 1.0 | 1.0 | 1.1 | outside by 0.1 |
| the same, over 10 | 278 | 0 | 22 | 11 | 10 | 11 | 3 | outside, better |
| 25 Yamal, swapped (both label versions) | 25 | 0 | 1 | 2 | 2 | 2 | 0 | outside, better |
| 44 Yamal, swapped, against ViTPose | 44 | - | 0 | 1 | 1 | 1 | 0 | outside, better |
| Kicker over 0.5, of 30 Yamal | 30 | - | 25 | 29 | 29 | 29 | 27 | outside, worse |

ViTPose's Yamal numbers favour it by construction (part A). "Outside" means past the lowest or highest of run C, a and b by more than the distance between them. Where those three are equal, any difference is "outside", so it says little there.
Paired, c against each of the three on ankles and on shoulders to ankles, Pulisic and Yamal: cannot tell, every time. That test looks at medians, so it cannot see a change in the few big misses.

**Where the big misses went** (`big_misses.py`, made after seeing the scores):
- Yamal: all of it is two pictures, `yamal_6_03083` and `yamal_8_03741`, which c names the right way round. Without them: 4, 4, 5 and 4.
- Pulisic, 36 hand-marked: c has fewer in 7 pictures than run C, 5 than a, 3 than b, and more in none. One kick, frames close together, and two of the three views were in training.

## What differs in c's training set

Pictures: 253 training and 40 validation, and the two copies Roboflow asks for.

| c against | Out | In | Joints renamed by leg swaps | Moved | Mark changed | Joints that differ |
|---|---|---|---|---|---|---|
| a and b (257 + 39) | `pulisic_low_03646`, `ronaldo_pitch_level_03157`, `seriea_8_03586`, `yfb_6_02092` | `pfof_5_02600` (validation) | 26 in 5 pictures | 6 in 3 | 11 in 5 | 40 of 4,964 |
| run C (281 + 40) | 28: 19 "cannot tell", 5 dropped, 4 misplaced | none | 32 in 7 pictures | 16 in 12 | 22 in 14 | 65 of 4,981 |

- Four of the "moved" joints are the hips of `yfb_2_00953` and `yfb_4_01385`, changed by 2 to 4% along with their legs. One joint can be in two columns.
- The four misplaced ones are still open. A model fixed joints in them, he has not accepted them: `pulisic_closeup_04367`, `pulisic_low_03642`, `yfb_2_00927`, `yfb_6_02100`.
- Labels: a copy of `training/labels/corrections/` at 20:34 UTC. It was still identical after scoring. Every list: `sets_c.json`.
- Not only the labels differ: Roboflow stopped the joint stage after 22 epochs for c, 18 for the other three, and the pictures were saved at another JPEG quality.

## How it was uploaded

A new project was refused: the plan allows 20 and there are 20. So c's 295 pictures were added to `kick-pose-v10` under the tag `kick-pose-v10c`, and version 2 was limited to that tag (`filter-tags`). It came out as 253, 40 and 2, and all labels came back as sent. The project now holds each picture twice with two sets of labels, so **any later version must also filter by tag**. Version 1 is unchanged.

c's files: `plan_c.md`, `manifest_c.json`, `sets_c.json`, `results_c.json`, `checked_his_c.json`, `checked_fixed_c.json`, `epochs_c.json`, `big_misses.json`. The files of a and b are as they were.

# Training d: c's set plus pictures labelled from the multi-view 3D

**The 129 extra pictures made no difference we can measure. All five deciding measures are inside the spread of run C, a, b and c, so by the plan (`plan_d.md`) the second training was not spent. Leaning poses are no better than with c.**

Model: `3d-sports/kick-pose-v10-3-rfdetr-keypoint-two-stage-t1`. Median miss, % of his height. "Over 10" counts misses over 10%.

| Never trained on (rows 3 to 6: two of the three views were in training) | n | stock | run C | a | b | c | d |
|---|---|---|---|---|---|---|---|
| Pulisic front, ankles by hand (decides) | 24 | 4.0 | 1.6 | 1.7 | 1.7 | 2.0 | 1.6 |
| same, over 10 | 24 | 10 | 2 | 4 | 4 | 2 | 3 |
| 36 hand-marked Pulisic, ankles (ViTPose 1.5) | 69 | 22.4 | 2.3 | 2.3 | 1.9 | 1.8 | 2.1 |
| same, over 10 (decides; ViTPose 8) | 69 | 39 | 16 | 14 | 11 | 8 | 9 |
| of these front / live / side, median | 24 / 22 / 23 | 8.4 / 19.2 / 45.8 | 1.9 / 2.8 / 2.5 | 1.9 / 2.7 / 1.6 | 1.5 / 2.4 / 1.9 | 2.1 / 1.3 / 1.5 | 2.1 / 1.8 / 2.3 |
| of these front / live / side, over 10 | 24 / 22 / 23 | 11 / 12 / 16 | 2 / 8 / 6 | 2 / 7 / 5 | 1 / 5 / 5 | 1 / 3 / 4 | 1 / 3 / 5 |
| Pulisic front, shoulders to ankles, our labels | 324 | 6.6 | 3.5 | 3.3 | 3.4 | 3.2 | 3.5 |
| same, over 10 (decides) | 324 | 131 | 46 | 40 | 45 | 26 | 29 |
| 25 Yamal, his labels, shoulders to ankles | 285 | 1.3 | 1.0 | 1.1 | 1.0 | 1.1 | 1.2 |
| same, over 10 (decides) | 285 | 24 | 12 | 12 | 13 | 5 | 13 |
| 25 Yamal, fixed labels, shoulders to ankles | 278 | 1.2 | 1.0 | 1.0 | 1.0 | 1.1 | 1.2 |
| same, over 10 | 278 | 22 | 11 | 10 | 11 | 3 | 11 |
| 25 Yamal, left and right exchanged (both labels) | 25 | 1 | 2 | 2 | 2 | 0 | 2 |
| 44 Yamal, left and right exchanged (decides) | 44 | 0 | 1 | 1 | 1 | 0 | 2 |
| 44 Yamal, shoulders to ankles, against ViTPose | 502 | 1.2 | 0.9 | 1.1 | 1.0 | 1.1 | 1.2 |

- d's 2 swaps of 44 are one more than any other training. That counts as inside only by the allowance of one spread.
- Outside on the worse side, not deciding: Yamal upper body 1.2 (others 0.9 to 1.0, n=138), Yamal against ViTPose at the 90th percentile 3.5 (others 2.7 to 2.8), the four joints he moved 4.9 (others 3.2 to 3.3).
- Paired against run C, d is slightly worse on 44 Yamal (0.2, 90% interval 0.1 to 0.3), 25 Yamal (0.2, 0.0 to 0.3) and the front ankles (0.3, 0.0 to 0.4). Against c: cannot tell, every time.
- d's swaps: `yamal_6_03083` and `yamal_8_03741` of the 25, the same two as run C, a and b; `yamal_6_03083` and `yamal_11_04713` of the 44. Big misses without the first two pictures: 4, 4, 5, 4 and 5.
- 36 Pulisic: d has fewer big misses than run C in 6 pictures and more in none; than c in 1, and more in 2.

**What this says about c (inferred).** d holds all of c's labels, yet c's gain on Yamal is gone. So that gain was probably chance, or easily lost. The drop in Pulisic big misses is there in both c and d. They share the checked labels and a joint stage of 22 epochs, so the cause cannot be told apart.

## By pose: leaning over 40 degrees against the rest

36 hand-marked Pulisic pictures, ankles. Lean is hips to head against straight up, from the fitted 3D body, either direction.

| | Pictures | n | ViTPose | stock | run C | a | b | c | d |
|---|---|---|---|---|---|---|---|---|---|
| Over 40, median | 19 | 35 | 1.7 | 39.5 | 2.8 | 2.8 | 2.5 | 2.2 | 2.3 |
| Over 40, over 10 | 19 | 35 | 4 | 31 | 11 | 9 | 7 | 4 | 4 |
| Rest, median | 17 | 34 | 1.3 | 1.4 | 2.0 | 1.9 | 1.5 | 1.3 | 1.5 |
| Rest, over 10 | 17 | 34 | 4 | 8 | 5 | 5 | 4 | 4 | 5 |

d beats run C, a and b on leaning, but c does as well without the extra pictures. Paired, d against each: cannot tell. One kick.

## What is in d's set

382 training pictures (c's 253 and 129 new), c's 40 for validation, and the two copies Roboflow asks for. All labels came back as sent.

- New: Bellingham 66, Serie A 45, De Bruyne 17, Pulisic 1. They are 34% of the training split. 30 Serie A pictures (instants 25 to 36) are left out.
- 43 new pictures lean over 40 degrees, all Bellingham. The `lean` field has a sign: 19 lean over 40 one way and 24 the other. Counting `lean > 40` finds only the 19.
- New joints: 1,488 labelled and 705 left unlabelled. Eyes and ears are all unlabelled, unlike run C's rule, which fills them from the stock model. The head did not suffer: 1.2 on 25 Yamal (others 1.0 to 1.3).
- Never-train check on the joined set: 145 held-out frames, none shared, no Yamal and no Pulisic front picture. The nearest new picture is 3 frames from a hand-marked one (`mv_pulisic_v8_03183`). One picture of c, `ronaldo_high_wide_01169`, is 1 frame from a test picture of `training/labels/`; it was already in run C.
- The joint stage stopped after 22 epochs, as for c (18 for run C, a and b). The detector: 66, c 58.

**Leg names that do not agree** (c's labels are unchanged):
- `seriea_6_02803` is in c with its legs as they were. They are opposite to the new pictures of about that moment, which are among the 30 left out, and to c's own `seriea_3_01797`, 4 frames earlier. c contradicts itself there.
- `seriea_8_03586` is not in c. The pictures near it agree with each other in general.
- New pictures against c's within 4 frames, a rough check: 105 agree, 4 are opposite, 9 are too close to tell, 13 cannot be compared. The 4 are 3 to 4 frames apart, where the legs cross.

## Limits of d

- One training. Yamal is the only kick no training saw from any view.
- The new pictures are near copies of a few kicks, so they add little variety.
- On the project, version 3 leaves out the tag `kick-pose-v10` (a and b). The new pictures have the tag `kick-pose-v10d`. Any later version must filter by tag.

d's files: `plan_d.md`, `build_d.py`, `manifest_d.json`, `results_d.json`, `checked_his_d.json`, `checked_fixed_d.json`, `epochs_d.json`, `big_misses_d.json`, `fresh_clip_d.jpg`.

# Recipe: what the hosted training does

**No augmentation is set for any of our trainings, and a probe agrees: c was not shown mirrored pictures. So mirrored and turned copies are worth adding ourselves. The pose head learns for only 3 to 7 epochs, and our version setting stretches every body.**

Where it was read, 2026-12-24: the recipe endpoint (`recipe.json`), version 2's settings, the records of our trainings, Roboflow's documentation, its RF-Keypoint paper (arXiv 2612.15952), the open-source `rfdetr` 1.13.2 (package cache of this machine) and Roboflow's serving code `inference_models` (same cache).

| Question | Answer | How sure |
|---|---|---|
| Augmentation | None: `online_augmentation.steps` and the version's `augmentation` are empty. Offered are nine steps, all on pixels only (brightness, exposure, blur, noise, saturation, hue, grey, motion blur, camera gain) | Read. A default that is hidden from the recipe cannot be excluded |
| Horizontal flip | Not offered: not in the recipe, and "not available for keypoint detection" in a version | Read |
| Would a flip exchange left and right? | In the open-source code yes: it exchanges the pairs, and drops the flip if no pairs are given. The code that trains our pose head (`rfpose`) is not in that package | Read, but for another model |
| Is training teaching swaps through a bad flip? | No. A flip without renaming would give wrong sides about half the time; c swaps in 0 of 44 | Inferred, near certain |
| Rotation | Not offered, neither in the recipe nor in a version | Read |
| Were the starting weights trained with them? | Yes: flips, scaling, rotation and half-body crops, on COCO | Read in the paper |
| Size of the picture | 576 x 576, stretched. We chose it in the version | Read |
| Size of the pose crop | Not stated. The paper's largest budget is 384 x 384 or 512 x 288 | Gap |
| Learning rate | Pose head 0.0005, detector 0.0001. Constant in the paper; not stated for the service | Read |
| Epochs | At most 100, patience 15, smallest gain 0.0005 | Read |
| Why 18 against 22 epochs | It stops 15 epochs after the best validation score. That was epoch 3 for run C, a and b, and epoch 7 for c and d. The scores wander between 94 and 97.5 on 40 near-alike pictures, so the choice is mostly noise | Fits all five runs exactly |
| Seed | Cannot be set. But the pose head is nearly the same each time: see "Spread" | Read, measured |
| What can be set by API | Size of each stage, starting checkpoint of each stage, epochs, learning rates, patience, loss weights, resize, pixel augmentation | Read; size of the head, epochs and early stopping tried, the rest not |
| What cannot | Flip, rotation, seed, pose crop size, which score stops the training | Not in the schema |

**The probe** (`probe.py mirror`): 60 of c's own training pictures and the 44 Yamal ones. Joints over 10% off, shoulders to ankles:

| | n | as they are | mirrored | turned 30 degrees | stretched to 576 x 576 |
|---|---|---|---|---|---|
| c, its training pictures | 714 | 17 | 77 | 44 | 20 |
| stock, the same pictures | 714 | 236 | 208 | 257 | 240 |
| c, Yamal (against ViTPose) | 502 | 12 | 18 | 7 | 5 |
| stock, Yamal | 502 | 32 | 51 | 66 | 47 |

- Had c been shown mirrored copies, it would know them as well as the originals. It does not; stock shows they are not harder in themselves.
- **Stretch:** the serving code cuts the body from the picture as sent, but training cuts it from the stretched one. Asking c with stretched pictures is no clear gain: over 10% on 25 Yamal 3 (was 5), but on Pulisic's front view 53 of 324 (was 26). The other three identical trainings say the same: see "Spread".
- The serving code also rounds each joint to a whole pixel.

**Useful for toes:** the documentation lists a pretrained "RF-DETR Pose (COCO WholeBody)" with 133 points, feet included. It is picked in a Workflow block. We could not try it: see the end of this file.

# Spread: c trained again, three times

**Verdict: four identical trainings agree closely on most measures, so a new set must beat c by more than one training's luck. No set or setting of this round beats c by the rule written beforehand.**

- **The pose head comes out nearly the same each time.** Validation loss in the first three epochs differs by at most 0.001 between c, c2, c3 and c4, and all four stop at epoch 22 with the best score at epoch 7. It looks like a fixed seed. The detector differs: 58, 62, 56 and 43 epochs.
- **Asked twice** (`twice.json`, c, same day): nothing moved on 25 Yamal pictures; on the 44, one picture by 1 px.
- Two ranges are read side by side: the four identical trainings, and the five that differ in data (run C, a, b, c, d; c is in both). "Better" means outside both, for both trainings.

The five deciding measures. "Over 10": joints more than 10% of his height off (Yamal: of his box).

| Measure | n | stock | identical (c, c2, c3, c4) | other data (run C, a, b, c, d) | R1, R2, R3 | RM1, RM2 | M1, M2 | L1, L2 | X1, X2 |
|---|---|---|---|---|---|---|---|---|---|
| Pulisic front, ankles by hand, middle error, % | 24 | 4.0 | 1.9 to 2.0 | 1.6 to 2.0 | 1.8, 1.9, 2.0 | 1.9, 1.6 | 1.9, 1.9 | 1.7, 1.6 | 1.7, 1.8 |
| 36 hand-marked pictures, ankles over 10 | 69 | 39 | 8 to 9 | 8 to 16 | 12, 8, 12 | 8, 8 | 12, 11 | 7, 8 | 10, 10 |
| Pulisic front, shoulders to ankles over 10 | 324 | 131 | 26 to 31 | 26 to 46 | 42, 36, 48 | 46, 42 | 65, 62 | 28, 39 | 30, 29 |
| 25 Yamal, his labels, over 10 | 285 | 24 | 4 to 7 | 5 to 13 | 6, 9, 7 | 6, 11 | 8, 12 | 9, 10 | 10, 10 |
| 44 Yamal, pictures with left and right swapped | 44 | 0 | 0 | 0 to 2 | 0, 0, 1 | 0, 0 | 0, 0 | 1, 1 | 0, 1 |

- M is worse than both ranges on Pulisic's front view, in both trainings. Nothing is better than both ranges in both trainings.
- The larger head (L) is nearest: 7 and 8 on the hand-marked ankles, middle error 1.7 and 1.6. But both trainings swap `yamal_6_03083`.
- ViTPose on the 36 pictures: 8 of 69 over 10. c equals it there.
- **Stretched pictures** (`stretch.py`), all four c models: Pulisic's front view gets worse (51 to 57 over 10, was 26 to 31). The 25 Yamal pictures do not change clearly (3, 8, 2, 4; was 5, 5, 7, 4). By the rule in `plan_spread.md`: do not stretch.

All measures: `r2_table.json`.

# Rotation and mirror

**Verdict: RM (turned, mirrored, and both) names the legs wrongly in fewer pictures of the unseen kick, but loses on Pulisic's front view, and one test on four other clips shows no gain. R alone does not repeat, and M is worse. c stays.**

| Set | Version | Training pictures | Trainings |
|---|---|---|---|
| R: c and three turned copies of each | 4 | 1,012 | R1, R2, R3 |
| M: c and a mirrored copy of each | 5 | 506 | M1, M2 |
| RM: c, turned, mirrored, and both | 6 | 2,024 | RM1, RM2 |
| L: c's plain set, head `rfpose-large` | 2 | 253 | L1, L2 |
| X: c's plain set, head exactly 12 epochs | 2 | 253 | X1, X2 |
| E: RM's set, head exactly 1 epoch | 6 | 2,024 | E1, E2 |

**Runs that were cut short (14:16 on 2026-12-24).** Roboflow calls all of them "finished". R1's pose head has 2 epochs, so it was cut short; R3 replaces it. R2's head ended by itself (21 epochs), but its detector ended with R1's at 25 epochs (R3's ran 49) and was probably cut too. L1 and L2 ended normally.

## The legs in the motion of the unseen kick

Single pictures of Lamine Yamal's motion in which the ankles are named the other way round from ViTPose's finished 3D motion, before any correction. Four views, 96 pictures, one kick. ViTPose's motion is a reference, not the truth.

**Our count** (`motion_names.py`, however unsure the model is). `pipeline/live/motion_sides.md` counts slightly differently, "of 93": run C 18, c 15, c4 15. The two counts must not be mixed.

| Model | ankles, of 96 | by view 1, 4, 6, 8 | knees, of 96 | exchanged instants, `view` / `window` (noisy) |
|---|---|---|---|---|
| ViTPose, picture by picture | 9 | 1, 0, 8, 0 | 6 | 0 / 0 |
| run C | 18 | 1, 0, 10, 7 | 20 | 14 / 0 |
| c | 16 | 3, 0, 11, 2 | 14 | 12 / 5 |
| c2 | 16 | 2, 0, 12, 2 | 14 | 0 / 0 |
| c3 | 14 | 2, 0, 10, 2 | 10 | 13 / 0 |
| c4 | 15 | 2, 0, 11, 2 | 10 | 0 / 0 |
| R2 | 10 of 91 | 1, 0, 5, 4 | 8 of 91 | 0 / 0 |
| R3 | 19 | 4, 0, 13, 2 | 19 | 4 / 0 |
| M1 | 15 | 2, 0, 8, 5 | 14 | 0 / 0 |
| M2 | 14 | 2, 0, 8, 4 | 10 | 0 / 0 |
| **RM1** | **10 of 93** | 4, 0, 5, 1 | 9 of 93 | 0 / 0 |
| **RM2** | **11** | 2, 0, 8, 1 | 11 | 0 / 0 |
| L1 | 20 | 5, 0, 8, 7 | 15 | 0 / 0 |
| L2 | 15 | 2, 0, 8, 5 | 12 | 30 / 0, wrong foot with `view` |
| X1 | 13 | 1, 0, 8, 4 | 13 | 0 / 0 |
| X2 | 12 | 1, 0, 7, 4 | 12 | 9 / 0 |

- Identical trainings give 14 to 16, so the count is steady. RM is below that twice.
- It is not a proof. The knees do not follow (RM 9 and 11, identical 10 to 14). X, with no copies at all, gives 13 and 12. R2 and R3 are 10 and 19. The 96 pictures are neighbours from one kick, and many recipes were compared.
- R1 was not asked: it was cut short. a, b and d were not asked either, so there is no full "other data" range here, only run C and c.

**Other clips, RM1 once.** The models trained on other frames of them. Ankles the other way:

| Clip | run C | c | RM1 | exchanged instants of RM1, `view` / `window` |
|---|---|---|---|---|
| Pulisic | 3 of 39 | 2 of 39 | 1 of 39 | 0 / 0 |
| Serie A | 10 of 87 | 10 of 87 | 10 of 88 | 0 / 0 |
| Bellingham | 12 of 43 | 7 of 45 | 6 of 44 | 1 / 1 |
| De Bruyne | 6 of 36 | 2 of 34 | **9 of 35** | 3 / 3 |
| Together | 31 of 205 | 21 of 205 | 26 of 206 | |
| Ronaldo | not counted: ViTPose's motion is refused | | | names the left foot; the right one kicks |

## RM: the trade-off on one table

"Worse, identical" means outside the first range only.

| Measure | n | identical | other data | RM1, RM2 | RM against identical | RM against other data |
|---|---|---|---|---|---|---|
| Yamal motion, ankles the other way | 96 | 14 to 16 | run C 18, c 16 | 10, 11 | **better** | better (two models only) |
| Yamal motion, knees the other way | 96 | 10 to 14 | run C 20, c 14 | 9, 11 | inside (RM1 better) | better (two models only) |
| Pulisic front, ankles by hand, middle | 24 | 1.9 to 2.0 | 1.6 to 2.0 | 1.9, 1.6 | inside (RM2 better) | inside |
| 36 hand-marked, ankles over 10 | 69 | 8 to 9 | 8 to 16 | 8, 8 | inside | inside |
| the same, leaning over 40 degrees | 35 | 4 | 4 to 11 | 4, 4 | inside | inside |
| the same, the rest, middle error | 34 | 1.3 | 1.3 to 2.0 | 1.8, 1.5 | **worse** | inside |
| Pulisic front, shoulders to ankles over 10 | 324 | 26 to 31 | 26 to 46 | 46, 42 | **worse** | inside |
| the same, middle error | 324 | 3.1 to 3.3 | 3.2 to 3.5 | 3.5, 3.5 | **worse** | inside |
| 25 Yamal, his labels, over 10 | 285 | 4 to 7 | 5 to 13 | 6, 11 | inside (RM2 worse) | inside |
| 44 Yamal against ViTPose, over 10 | 502 | 13 to 16 | 14 to 31 | 14, 19 | inside (RM2 worse) | inside |
| 44 Yamal, swapped | 44 | 0 | 0 to 2 | 0, 0 | inside | inside |

## Where RM loses on Pulisic's front view

`rm_where.py`, 31 pictures, 324 labelled joints. **In the upper body, in four pictures, mostly as wrong names. Not in the ankles.**

- **Four pictures:** -14, +12, +14 and +18 frames from contact. There RM has 23 and 19 joints over 10%; the identical trainings have 3 to 5. In the other 27 pictures RM has 23 and 23, the identical trainings 23 to 26.
- **Joints:** shoulders 10 and 6 (identical 1 to 2), elbows 12 and 9 (7 to 8), wrists 10 and 9 (7 to 8), hips 7 and 11 (5 to 10), knees 4 and 4 (2 to 6), ankles 3 and 3 (2).
- **Naming or placement:** 14 and 11 of the wrong joints would be right with left and right exchanged (identical 2 to 4). The rest are placement: 32 and 31 (identical 24 to 27).
- **Lean:** over 40 degrees 28 and 22 of 138 (identical 12 to 18); the rest 18 and 20 of 186 (12 to 15). At -14 he stands nearly upright (14 degrees), and both RM trainings exchange most of his upper body. At +12 to +18 he leans 95 to 103 degrees.
- M loses far more in the same way: 42 and 38 by name, 47 of 138 in the leaning pictures.

## Mirrored and turned pictures (`probe.py mirror`)

Joints over 10% off, shoulders to ankles, 44 unseen Yamal pictures against ViTPose, n = 502.

| Model | as they are | mirrored | turned 30 degrees |
|---|---|---|---|
| stock | 32 | 51 | 66 |
| c, c2 | 12, 13 | 18, 18 | 7, 12 |
| R1, R2, R3 | 10, 21, 12 | 14, 12, 3 | 11, 19, 11 |
| M1, M2 | 22, 16 | 19, 19 | 16, 14 |
| RM1, RM2 | 13, 15 | 11, 13 | 17, 14 |
| L1, L2 | 14, 13 | 9, 12 | 14, 13 |

- RM no longer loses on mirrored pictures (c: 12 to 18). But L, trained without copies, does not either. Turning was no difficulty for c here.
- On 60 of c's own training pictures (n = 714, as they are / mirrored / turned): c 17 / 77 / 44, c2 21 / 69 / 25, L1 31 / 65 / 57, L2 38 / 62 / 65, R1 37 / 77 / 54, R2 18 / 70 / 19. R trained on turned copies of these pictures, so its last number is no fair test. M, RM and R3 were not asked for that reason, and to save calls. c3 and c4 were not asked.
- By pose on Yamal: not possible, nobody leans there.

## A fixed number of epochs (X)

**No gain.** The head ran exactly 12 epochs without early stopping, as asked. The number was written down before the training (`plan_rm.md`). It changes two things at once: when training stops, and probably how the learning rate falls. The head's score rises until the last epoch (97.3), where the default runs fall after epoch 7.

- Worse than the identical trainings, inside the other range: hand-marked ankles over 10 (10 and 10), 25 Yamal pictures (10 and 10).
- Outside both, worse: ankles over 10 in the pictures that do not lean (6 and 6 of 34; both ranges 4 to 5).
- Fewer legs named wrongly in the motion: 13 and 12.

## Copies or length of training? RM with one epoch (E)

**The copies bring both, as far as two trainings can show: with RM's set and only one epoch, the better leg names stay and the loss on Pulisic's front view stays.** The reading was fixed before the training (`plan_rm.md`).

| Measure | n | identical | RM1, RM2 | X1, X2 | **E1, E2** |
|---|---|---|---|---|---|
| Yamal motion, ankles the other way (our count) | 96 | 14 to 16 | 10 of 93, 11 | 13, 12 | **9, 10** |
| Yamal motion, knees the other way | 96 | 10 to 14 | 9 of 93, 11 | 13, 12 | 9, 12 |
| Pulisic front, shoulders to ankles over 10 | 324 | 26 to 31 | 46, 42 | 30, 29 | **53, 42** |
| of these in pictures -14, +12, +14, +18 | 42 | 3 to 5 | 23, 19 | | 15, 10 |
| right if left and right were exchanged | | 2 to 4 | 14, 11 | 1, 4 | 14, 3 |
| placement | | 24 to 27 | 32, 31 | 29, 25 | 39, 39 |
| shoulders / elbows / wrists | | 1-2 / 7-8 / 7-8 | 10, 6 / 12, 9 / 10, 9 | 2, 2 / 6, 6 / 7, 6 | 11, 11 / 15, 10 / 17, 14 |
| leaning over 40 degrees | 138 | 12 to 18 | 28, 22 | 13, 13 | 41, 32 |
| the rest | 186 | 12 to 15 | 18, 20 | 17, 16 | 12, 10 |
| Pulisic front, ankles by hand, middle, % | 24 | 1.9 to 2.0 | 1.9, 1.6 | 1.7, 1.8 | 2.0, 2.0 |
| 36 hand-marked, ankles over 10 | 69 | 8 to 9 | 8, 8 | 10, 10 | 8, 12 |
| 25 Yamal, his labels, over 10 | 285 | 4 to 7 | 6, 11 | 10, 10 | 8, 9 |
| 44 Yamal, swapped | 44 | 0 | 0, 0 | 0, 1 | 0, 0 |

- Set as asked: version 6, head 1 epoch, early stopping off. Both heads ran 1 epoch. The detectors were trained again on the defaults (40 and 35 epochs; RM1 and RM2 55 and 34). What the learning rate did is not known.
- **The loss is not the same loss.** The upper body exchanged at -14 is gone (0 and 0 wrong joints, RM 7 and 9), so that part probably came with longer training. In its place come more misplaced arms and shoulders in the leaning pictures. One epoch may simply be too little for this set: too short a training would look like this too.
- **The leg gain is not from the copies alone:** X, without copies, also came below the identical trainings (13 and 12).
- **How sure:** not very. The two heads are nearly the same training (validation loss -6.189 and -6.187), so the pair says little about chance. It is one kick for the gain and one view for the loss.
- Exchanged instants (noisy), `view` / `window`: E1 5 / 0, E2 0 / 0.
- Neither E1 nor E2 is a better trade than c, so the other clips were not asked.

## Legs from RM, upper body from c (K, H)

**Not better than both ranges on any deciding measure. The first pair is inside the identical range on all five, the second is worse than it on two. It keeps most of RM's better leg names, for two hosted calls a picture instead of one.**

Put together from stored answers (`combine.py`), no new calls. K1 is c + RM1, K2 is c2 + RM2: hips, knees and ankles from RM. H1 and H2 take the hips from c. The same person: boxes that overlap by at least half. Without a partner, c's legs stay.

| Measure | n | identical | other data | c, c2 | RM1, RM2 | **K1, K2** | **H1, H2** |
|---|---|---|---|---|---|---|---|
| Pulisic front, ankles by hand, middle, % (deciding) | 24 | 1.9 to 2.0 | 1.6 to 2.0 | 2.0, 1.9 | 1.9, 1.6 | 1.9, 1.6 | 1.9, 1.6 |
| 36 hand-marked, ankles over 10 (deciding) | 69 | 8 to 9 | 8 to 16 | 8, 9 | 8, 8 | 8, 8 | 8, 8 |
| Pulisic front, shoulders to ankles over 10 (deciding) | 324 | 26 to 31 | 26 to 46 | 26, 31 | 46, 42 | 31, 34 | 29, 33 |
| 25 Yamal, his labels, over 10 (deciding) | 285 | 4 to 7 | 5 to 13 | 5, 5 | 6, 11 | 7, 11 | 7, 10 |
| 44 Yamal, swapped (deciding) | 44 | 0 | 0 to 2 | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| Yamal motion, ankles the other way (our count) | 96 | 14 to 16 | | 16, 16 | 10 of 93, 11 | 13, 11 | 13, 11 |
| Yamal motion, knees the other way | 96 | 10 to 14 | | 14, 14 | 9 of 93, 11 | 10, 11 | 10, 11 |
| exchanged instants, `view` / `window` | 46 | | | 12 / 5, 0 / 0 | 0 / 0, 0 / 0 | 0 / 0, 0 / 0 | 0 / 0, 0 / 0 |
| Pictures -14, +12, +14, +18, over 10 | 42 | 3 to 5 | | 3, 5 | 23, 19 | 6, 6 | 4, 6 |
| Pulisic front, leaning over 40 degrees, over 10 | 138 | 12 to 18 | | 12, 17 | 28, 22 | 13, 15 | 14, 17 |
| Pulisic front, the rest, over 10 | 186 | 12 to 15 | | 14, 14 | 18, 20 | 18, 19 | 15, 16 |
| 36 hand-marked, leaning over 40: ankles over 10 | 35 | 4 | 4 to 11 | 4, 4 | 4, 4 | 4, 4 | 4, 4 |
| 36 hand-marked, the rest: ankles, middle, % | 34 | 1.3 | 1.3 to 2.0 | 1.3, 1.3 | 1.8, 1.5 | 1.8, 1.5 | 1.8, 1.5 |

- **The leg count equals RM's for K2 (11). For K1 it is 13, not 10:** RM1 did not find him in three pictures of view 6 (+9, +12, +15) and had another box in one (+6). There c's legs stay, and three of those four are named the wrong way.
- Control: c put together with itself gives c's counts again (16, 12 / 5), RM1 with itself RM1's (10 of 93, 0 / 0).
- **Other people:** in the single pictures the two picked another person in 1 of 36 hand-marked pictures (first pair; the legs then come from the partner of c's person, not from RM's own pick), and in none of the others.
- **Hips named the opposite way**, so that a left leg hangs under a right side. "Plain": the hips lie more than 4% of his height apart in both.

| Set | pictures | first pair (plain) | second pair (plain) |
|---|---|---|---|
| Pulisic front | 31 | 6 (1) | 7 (2) |
| 36 hand-marked | 36 | 2 (0) | 1 (0) |
| 44 Yamal | 44 | 0 | 1 (0) |
| 25 Yamal, his labels | 25 | 0 | 1 (0) |
| 16 other checked | 16 | 0 | 0 |
| Yamal motion, four views | 96 | 1 (0), and 4 without a partner | 5 (1) |

- It happens in the pictures where RM fails, mostly where he leans far over (+12 to +20) and at -14, where RM turns the whole upper body and the hips. The hips of c (H) avoid the crossed pelvis there, but then a thigh can cross instead.
- Every pair here is one c with one RM. These are not new trainings, so nothing about chance is learned beyond the two pairs.
- Not possible without new calls: the other clips with the second pair (RM2 was never recorded there).

## Checks and open points

- Uploads: all labels came back as sent. Validation is c's 40. 145 held-out frames checked, none shared, no Yamal and no Pulisic front picture. Turned and mirrored pictures were drawn and looked at (`rm_look.jpg`, 6 pictures).
- Rules: `plan_rm.md`. Builder: `build_rm.py`, `manifest_rm.json`. The motion counts and `rm_where.py` were added after RM was scored, so they explain, they do not decide.
- Open: `seriea_6_02803` and `seriea_3_01797` name the legs of one moment in opposite ways. Both are left as they are in every set.
- **Whole body, 133 points:** not tried. The key helper refuses `POST /roboflow/rfdetr-pose-small-medium` on the serverless host (403, not in its list). That id is the 17-point body model; no public id for the 133-point one was found in Roboflow's documentation.
