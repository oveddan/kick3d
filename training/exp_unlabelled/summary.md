# Does Roboflow training skip a joint marked "not labelled"? Result

## Answer: in this test v=0 did not act as skipped. The model trained with it was less sure of that joint

2026-12-22. Third set, C: A's labels without the 65 pictures whose head is v=0 in B. So C has as many head labels as B (63), but no v=0 heads. The rule was written in
the plan before C was trained.

| group | head confidence A / C / B | C minus B beyond control | A minus C beyond control | head error A / C / B, % height | B worse than C beyond control |
|---|---|---|---|---|---|
| Ronaldo, 65 | 0.99 / 0.99 / 0.78 | **0.19 [0.17, 0.21]** | -0.003 [-0.004, -0.001] | 2.6 / 5.8 / 6.1 | 4.9 [3.2, 10.2] |
| Pulisic, 93 | 0.99 / 0.98 / 0.73 | **0.24 [0.21, 0.27]** | -0.001 [-0.003, 0.001] | 10.0 / 10.9 / 21.7 | 11.4 [5.7, 17.8] |

*(Picture not included in this copy: head confidence.)*

- **Confidence: harm, in both groups.** The interval of C minus B lies wholly above 0.10. C, with as few head labels as B, is as sure of the head as A. So in these runs, having fewer head labels did not by itself lower head confidence.
- **This does not prove the cause.** C also differs from B in which pictures it saw, the number of labels on every joint, the JPEG quality and the number of training steps. There is one run of each. It is evidence against simple skipping, not a measurement of how training treats v=0.
- **Not "taught absent" in the plan's strong sense.** That needs a gap of 0.25, which the plan had noted would be out of reach. B still gives the head at least 0.58 everywhere.
- **Position: mixed.** Pulisic reads "worse". Ronaldo reads "unclear": the raw head errors of B and C are nearly the same (6.1 and 5.8), and B looks worse only because its other joints beat C's.
- **C is the less trained model,** as the plan warned: half the pictures and about half the steps, box mAP50-95 on `valid` 0.34 at the last epoch, against 0.58 (A) and 0.68 (B). Its other joints are placed worse than A's on Ronaldo.
  That should work against C, yet its head confidence did not drop.

**For the recipe:** in this test, leaving a joint out with v=0 was not neutral. What the test supports is narrow: unlabelled keypoints are not simply skipped in
training. It does **not** show what happens with blurred feet. Here the head was clearly visible and v=0 was set in a random half of each shot, so the flag did not
follow anything visible. B was less sure of the head on every picture scored; the 63 training pictures that kept their head label were not scored. With blurred feet the
flag would follow the blur, and the model could learn to be less sure only there. The effect could be larger or smaller, and was not tested. Decision (2026-12-22):
accept this as a limitation of the keypoint model and add a body fit after the keypoints to fill in joints it cannot place (issue #9).

# First comparison: A against B only

Second pair of trainings (`rfdetr-keypoint-preview`, 50 epochs, early stopping off). Rules fixed beforehand in the plan.

## Verdict by the first rules: inconclusive

B (head marked v=0 in 65 of its 128 training pictures) is **less sure of the head than A in every one of the 158 pictures**, but the drop is smaller than the limit set for "taught absent".

| group | head confidence A, B | gap beyond the control joints | rule outcome |
|---|---|---|---|
| Ronaldo, 65 training pictures (decides) | 0.99, 0.78 | 0.19 [0.17, 0.21] | **inconclusive**: "taught absent" needs 0.25, "skipped" needs the interval within 0.10 |
| Pulisic, 93 pictures, never trained on | 0.99, 0.73 | 0.24 [0.21, 0.27] | "taught a wrong place": error 11.9 % of height worse than the control, limit 10 |

`evaluate.py` prints "the two groups disagree". Ronaldo alone is already inconclusive.

## What the numbers do and do not show

- **By the plan's rule it is not "skipped" either.** Both intervals lie wholly above 0.10, and no control joint's gap strays more than 0.022 from the control average.
- **The head never went missing.** B's lowest head confidence is 0.58, so at a 0.5 threshold both models detect it in every picture. The plan expected about 0.5 if "absent" was taught.
- **"Wrong place" is a rule outcome, not a finding that `0,0` was learnt.** Checked afterwards: no B head is within 5 % of his height of the crop's corner; the nearest is 34 %.
- **B places the head worse:** median error 6.1 against 2.6 % of height (Ronaldo), 21.7 against 10.0 (Pulisic). B had half as many head labels, which could explain this without any "absent" lesson.
- The direction fits the open-source loss, which trains "findable" toward no at v=0. A against B alone cannot tell this from having fewer head labels; set C, above, does.

## Tables

Error is the median distance to the label in % of his height. Both models detect every joint below in every picture at 0.5, so detection differences are all 0. Feet are not control joints; they are in `results_pair2.json`.

**Ronaldo, B's unlabelled half: 65 pictures, 12 time blocks**

| joint | confidence A | B | A-B [95 %] | error A | B | B-A [95 %] |
|---|---|---|---|---|---|---|
| **head** | 0.99 | 0.78 | 0.211 [0.188, 0.230] | 2.6 | 6.1 | 3.5 [2.1, 8.5] |
| neck | 0.99 | 0.98 | 0.016 [0.013, 0.018] | 2.0 | 1.5 | -0.5 [-0.7, -0.2] |
| left shoulder | 0.99 | 0.97 | 0.018 [0.014, 0.023] | 2.1 | 2.1 | 0.0 [-0.5, 0.5] |
| right shoulder | 0.99 | 0.97 | 0.017 [0.013, 0.020] | 2.5 | 2.5 | 0.0 [-0.4, 0.5] |
| left elbow | 0.98 | 0.96 | 0.020 [0.009, 0.034] | 3.2 | 2.5 | -0.7 [-1.5, 0.2] |
| right elbow | 0.98 | 0.96 | 0.023 [0.016, 0.030] | 4.2 | 3.3 | -1.0 [-2.4, 0.6] |
| left wrist | 0.96 | 0.94 | 0.027 [0.006, 0.053] | 6.3 | 4.5 | -1.8 [-2.6, -0.4] |
| right wrist | 0.97 | 0.93 | 0.034 [0.020, 0.048] | 8.4 | 4.9 | -3.6 [-5.5, -1.5] |
| left hip | 0.99 | 0.98 | 0.007 [0.005, 0.008] | 3.3 | 2.3 | -0.9 [-1.7, 0.4] |
| right hip | 0.99 | 0.98 | 0.008 [0.007, 0.008] | 2.6 | 2.2 | -0.4 [-1.0, 0.2] |
| left knee | 0.97 | 0.96 | 0.013 [0.009, 0.017] | 6.4 | 3.0 | -3.4 [-4.4, -2.9] |
| right knee | 0.97 | 0.94 | 0.032 [0.025, 0.038] | 4.4 | 4.3 | -0.1 [-1.5, 1.6] |
| **head less control mean** | | | **0.192 [0.169, 0.211]** | | | **4.6 [3.0, 9.5]** |

**Pulisic: 93 pictures, 14 time blocks**

| joint | confidence A | B | A-B [95 %] | error A | B | B-A [95 %] |
|---|---|---|---|---|---|---|
| **head** | 0.99 | 0.73 | 0.260 [0.231, 0.288] | 10.0 | 21.7 | 11.7 [5.4, 18.2] |
| neck | 0.99 | 0.97 | 0.017 [0.014, 0.020] | 8.4 | 6.3 | -2.1 [-3.0, -0.0] |
| left shoulder | 0.99 | 0.97 | 0.020 [0.016, 0.025] | 10.6 | 9.5 | -1.1 [-3.9, 0.2] |
| right shoulder | 0.99 | 0.97 | 0.016 [0.013, 0.018] | 10.5 | 12.9 | 2.4 [0.1, 3.8] |
| left elbow | 0.97 | 0.95 | 0.018 [0.004, 0.033] | 15.1 | 15.1 | -0.0 [-2.7, 2.1] |
| right elbow | 0.98 | 0.96 | 0.022 [0.017, 0.028] | 27.0 | 26.9 | -0.1 [-2.4, 2.7] |
| left wrist | 0.93 | 0.92 | 0.017 [-0.006, 0.040] | 25.1 | 18.6 | -6.5 [-9.0, -1.1] |
| right wrist | 0.96 | 0.92 | 0.041 [0.028, 0.053] | 33.0 | 38.2 | 5.3 [-1.0, 8.7] |
| left hip | 0.99 | 0.98 | 0.007 [0.005, 0.008] | 5.8 | 6.0 | 0.2 [-1.0, 1.0] |
| right hip | 0.99 | 0.98 | 0.007 [0.006, 0.008] | 9.7 | 8.8 | -0.9 [-2.6, 0.1] |
| left knee | 0.97 | 0.95 | 0.013 [0.008, 0.018] | 18.2 | 19.3 | 1.1 [-2.1, 5.6] |
| right knee | 0.95 | 0.92 | 0.030 [0.023, 0.036] | 14.4 | 13.9 | -0.4 [-3.2, 1.0] |
| **head less control mean** | | | **0.241 [0.208, 0.273]** | | | **11.9 [6.3, 17.9]** |

## Examples

Chosen by rule: B's median head error in each group, and B's worst Ronaldo picture. Ring: the model's head. Yellow cross: the label.

*(Picture not included in this copy: Ronaldo, median.)*
*(Picture not included in this copy: Ronaldo, worst.)*
*(Picture not included in this copy: Pulisic, median.)*

## The trainings

- **C trained without a loss jump,** 50 epochs, box mAP50 0.84 on `valid` at the last epoch; it found the player in all 158 pictures.
- **Pair 1 is not usable.** A collapsed: box loss jumped from 0.5 to 8.2 at epoch 15, box mAP stayed 0, early stopping ended it at 25 epochs. Its B trained normally. The cause is unknown; the data of A and B matched. No joints of pair 1 were evaluated.
- **Pair 2 trained normally.** No loss jump. Box mAP50 1.0 for both; mAP50-95 on `valid` at the last epoch 0.58 (A) and 0.68 (B).

## Limits

- One usable run each of A, B and C, and no seed can be set. The intervals cover the choice of pictures, not the luck of a training run; pair 1 shows that luck can be large.
- The Ronaldo group is training data of A and B but not of C. For A and B it shows what was learnt, not how it generalises. Pulisic is unseen by all three.
- Joint errors on Pulisic are large for both models (10 to 38 % for shoulders, elbows, wrists and knees), so positions there say little.
- Labels are the fitted 3D body, not hand marks.
- Holds for this model type only, and for v=0 on half of the pictures.

## What would make it firmer

Repeat B and C two or three times each, and train C for twice the epochs so that it gets as many steps as B. `results_three.json` has all joints of all three comparisons.
