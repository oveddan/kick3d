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
- `labels/export.py` handles "hard to tell" as it should (17 of 17 became not labelled). It draws the box round the labelled joints only, so the box can shrink. Run C's boxes were kept here.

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
- Labels: a copy of `labels/corrections/` at 20:34 UTC. It was still identical after scoring. Every list: `sets_c.json`.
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
- Never-train check on the joined set: 145 held-out frames, none shared, no Yamal and no Pulisic front picture. The nearest new picture is 3 frames from a hand-marked one (`mv_pulisic_v8_03183`). One picture of c, `ronaldo_high_wide_01169`, is 1 frame from a test picture of `labels/`; it was already in run C.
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
| What can be set by API | Size of each stage, starting checkpoint of each stage, epochs, learning rates, patience, loss weights, resize, pixel augmentation | Read; size of the head tried, the rest not |
| What cannot | Flip, rotation, seed, pose crop size, which score stops the training | Not in the schema |

**The probe** (`probe.py mirror`): 60 of c's own training pictures and the 44 Yamal ones. Joints over 10% off, shoulders to ankles:

| | n | as they are | mirrored | turned 30 degrees | stretched to 576 x 576 |
|---|---|---|---|---|---|
| c, its training pictures | 714 | 17 | 77 | 44 | 20 |
| stock, the same pictures | 714 | 236 | 208 | 257 | 240 |
| c, Yamal (against ViTPose) | 502 | 12 | 18 | 7 | 5 |
| stock, Yamal | 502 | 32 | 51 | 66 | 47 |

- Had c been shown mirrored copies, it would know them as well as the originals. It does not; stock shows they are not harder in themselves.
- **Stretch:** the serving code cuts the body from the picture as sent, but training cuts it from the stretched one. Asking c with stretched pictures is no clear gain: over 10% on 25 Yamal 3 (was 5), but on Pulisic's front view 53 of 324 (was 26). Only c was asked; the other three wait for credits (`stretch.py`, `plan_spread.md`).
- The serving code also rounds each joint to a whole pixel.

**Useful for toes:** the documentation lists a pretrained "RF-DETR Pose (COCO WholeBody)" with 133 points, feet included. It is picked in a Workflow block. We have not tried it.

# Spread: c trained again, three times

**Not finished. c2, c3 and c4 are trained but not scored: at 14:16 on 2026-12-24 Roboflow answered that the workspace is out of credits (402, `credit_cap_exceeded`). No range can be given yet.**

- The service ran at least five trainings side by side.
- **The pose head comes out nearly the same each time.** Validation loss at the first three epochs differs by at most 0.001 between c, c2, c3 and c4, and all four stop at epoch 22 with the best score at epoch 7. The same holds for a and b. It looks like a fixed seed. The detector does differ: it stopped after 58, 62, 56 and 43 epochs.
- So the range of four identical trainings will probably be too narrow to judge a new training set by: a new set also changes what the head sees, and in which order. The differences between run C, a, b, c and d remain the better guide for that (inferred).
- **Asked twice** (`twice.json`): the 25 checked Yamal pictures, c, twice on the same day. No joint moved, no swap or big miss changed. On the 44 Yamal pictures one of 44 moved, by 1 px. The earlier 7 of 24 did not come back today.

Files: `plan_spread.md`, `r2.py`, `r2_score.py`, `probe.py`, `stretch.py`, `twice.json`, `mirror_probe.json`, `epochs_c2.json` to `epochs_c4.json`. `r2_table.json` so far holds only the earlier models, so its "range" is c alone and means nothing yet.

# Rotation and mirror

**Not finished. The sets are built, uploaded and checked. R and the larger head were started twice each; M and RM were refused for lack of credits.**

| Set | Version | Training pictures | Trainings |
|---|---|---|---|
| R: c and three turned copies of each | 4 | 1,012 | R1, R2 started |
| M: c and a mirrored copy of each | 5 | 506 | refused |
| RM: c, turned, mirrored, and both | 6 | 2,024 | not asked |
| L: c's plain set, head `rfpose-large` | 2 | 253 | L1, L2 started |

- All labels came back as sent. Validation is c's 40. The sources were checked again: 145 held-out frames, none shared, no Yamal and no Pulisic front picture.
- Turned and mirrored pictures with their joints were drawn and looked at (`rm_look.jpg`, 6 pictures): body, box and side names are right.
- Rules: `plan_rm.md`, written before the upload. Builder: `build_rm.py`, `manifest_rm.json`.
- Open: `seriea_6_02803` and `seriea_3_01797` name the legs of one moment in opposite ways. Both are left as they are in every set.
- A second by-pose view on Yamal is not possible: no body leans there.
