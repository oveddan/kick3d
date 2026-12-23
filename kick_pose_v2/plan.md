# kick-pose-v2: plan, written 2026-12-23 before any upload or training

**Question:** was v1 worse than the stock model because our joints were in a different order from the stock model's?
In the open-source code (`reinitialize_keypoint_head`, `lwdetr.py`) the stock model's per-joint memory is copied to a new joint list by position, not by name.
In v1, position 0 to 15 meant something else than in the stock model for every joint except number 0 (nose, head).

## The one change: the joint list

0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear, 5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow, 9 left_wrist, 10 right_wrist,
11 left_hip, 12 right_hip, 13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle (exactly COCO-17), then 17 neck, 18 left_toe, 19 right_toe.

- **The `nose` slot holds our head centre,** not the nose.
- **By the same code, slots 17 to 19 start as copies of slots 0 to 2** (nose, left eye, right eye). So nothing useful can carry over to the toes.
- **Eyes and ears.** The brief was to leave them unlabelled if training ignores that. It does not. In the open-source loss (`compute_l1_keypoint_loss`)
  an unlabelled joint has no position error, but "can it be found" is still trained toward no. Hosted training has the same setting, on by default (`keypoint_findable_loss_coef` = 1).
  `training/exp_unlabelled` also measured that unlabelled is not neutral. The platform does accept such joints: v1's came back unchanged.
  So these four slots take the **stock model's own points** on the uploaded pictures: the detection by the box rule below, the point's own score at least 0.5,
  within 20% of his height of our head centre. Otherwise the slot is unlabelled in that picture. Counts are in `manifest.json` (train: 44, 75, 78, 113 of 203).
- **Left/right pairs:** (1,2) (3,4) (5,6) (7,8) (9,10) (11,12) (13,14) (15,16) (18,19). The zip import does not carry them. Nothing is flipped in training, so this has no effect here.

## The same as v1

The same 246 pictures, split, crops, boxes and labels. `build.py` reads v1's own label files and checks every body label is unchanged.
The same held-out lists: 31 Pulisic front pictures and 25 Ronaldo test frames are never uploaded. The same model type, 50 epochs, early stopping off, 576 x 576 stretch, no augmentation.

**Two small differences that could not be avoided:** JPEG quality is 96, not 95 (Roboflow shares one annotation between identical pictures, so v1's files would clash);
and the eye and ear labels above are new information that v1 did not have.

**One training run.** If it fails or collapses, it is reported and not repeated.

## Checked by eye before upload

`work/check1.jpg` and `check2.jpg`: 14 training pictures, 2 for each of the 7 angles, drawn from the file to be uploaded with every joint's number.
Every number is on the right body part, and left and right are the player's own. Faults that remain are v1's label noise (for example both feet together in `ronaldo_pitch_level_3192`).

## Measures: v1's final rules, copied

`evaluate.py` gives exactly v1's published numbers for v1 and stock (checked: every row of tables A and B).
Same crop files, confidence limit 0.05, joint limit 0. Error in % of his height (head centre to ankles). Left and right stay as the model names them.
**The detection is the highest-scoring one whose own box overlaps his box by at least 0.3, for all models.** None = a miss, counted.

- **A.** Front angle, 12 pictures, blind hand marks: ankles, toes; all, and within 6 frames of contact. Main: the upright crop. Second: the better-scoring of upright and turned 90 degrees.
- **B.** Front angle, 31 pictures, our own fitted labels: median per joint group.
- **C.** Lamine Yamal clip, the same 30 crops: people and kicker found above 0.5. No accuracy verdict.
- **Better / worse** only if the 90% interval of the paired difference (4000 resamples of whole pictures) is wholly on one side of 0. Otherwise "cannot tell".
- **New: bunching.** On B's pictures, for each labelled wrist and ankle: the model's distance from its own hip centre, divided by the labelled distance from the labelled hip centre. Median. 1 = right, below 1 = bunched.
  Known before training, from v1's kept answers: wrists and ankles together v1 0.69, stock 0.97 (76 points); wrists v1 0.62, stock 0.97 (62); ankles v1 1.06, stock 1.01 (14).
  So on this number v1's bunching is in the **wrists**. Few ankles are labelled in B, and those say little.

## What would count

| result | rule |
|---|---|
| **The order was the problem** | A, all ankles: v2's median at most 2 points above stock's (at most 6.0), **and** bunching (wrists and ankles together) between 0.90 and 1.10 |
| **The order was part of it** | not the above, but v2 is "better" than v1 on A's ankles **or** on B's shoulders to ankles, by the interval rule, and "worse" on neither |
| **No sign that the order mattered** | anything else |

This is one run against one run, on one held-out clip whose moments were in training from other angles. A difference could also come from chance between runs, which was not measured.
