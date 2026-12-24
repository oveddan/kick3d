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
