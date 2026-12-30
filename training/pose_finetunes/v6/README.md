# Seven overnight runs: why v5 swaps left and right, and what works

**Changing the eyes and ears did not fix it. RF-DETR Pose with COCO's 17 joints (run C) did: 1 swap in 44 on the kick it never saw, and the best ankles of any hosted run.** It has no toes.

This folder is run A. The others: B `training/pose_finetunes/v6b`, C `training/pose_finetunes/v7`, D `training/pose_finetunes/v7_onestage`, E `training/pose_finetunes/v5_repeat`, F `training/pose_finetunes/v8`, G `training/pose_finetunes/v9`.

## All runs

Medians, % of his height. Pulisic is the front angle: an unseen angle of a kick that is in training (hand marks). Yamal is the unseen kick: **agreement with ViTPose, not truth**. The seven-clip runs learned from ViTPose, so it favours them.

| Run | Pulisic ankles, by hand (n=24) | Pulisic toes, by hand (n=21) | Yamal swapped, of 44 | from behind, of 32 | Yamal ankles, swaps forgiven (n=88) | Yamal toes, swaps forgiven (n=80) | Kicker over 0.5, of 30 |
|---|---|---|---|---|---|---|---|
| v3, two kicks | 4.5 | 27.6 | 1 | 1 | 2.6 | 27.5 | 25 |
| v5 | 8.5 | 16.8 | 22 | 20 | 1.4 | 8.1 | 25 |
| A: v5, eyes and ears by v3's rule | 9.8 | 20.6 | 20 | 18 | 1.0 | 6.6 | 24 |
| B: A plus 6 side fixes | 7.2 | 16.5 | 26 | 23 | 0.9 | 8.0 | 24 |
| **C: RF-DETR Pose, 17 joints** | 1.6 | none | 1 | 1 | 0.8 | none | 29 |
| D: one-stage, 17 joints, default start | 6.7 | none | 2 | 1 | 1.5 | none | 18 |
| E: v5 again, unchanged | 6.0 | 17.8 | 20 | 17 | 0.9 | 7.0 | 24 |
| F: 15 joints, toes from ankles | 7.3 | 12.7 | 12 | 11 | 3.9 | 7.6 | 21 |
| G: 19 joints, toes from ankles | 4.0 | 10.3 | 10 | 9 | 1.9 | 5.3 | 25 |
| stock | 4.0 | none | 0 | 0 | 1.2 | none | 25 |

Pose COCO-17 trained on two kicks (`training/pose_finetunes/v3/rfpose_run.md`): ankles 2.8, no swaps, Yamal ankles 3.0, kicker over 0.5 in 11 of 30. So the extra clips helped that architecture.

## What the runs say

- **Noise:** v5 and its exact repeat swapped 22 and 20, sharing 16 pictures. Their hand-marked ankles are 8.5 and 6.0. One repeat is not a full noise estimate.
- **Eyes and ears (A):** 20 swaps. Inside the noise of v5.
- **Side fixes (B):** 26. No sign that they help.
- **The labels are not enough to cause it:** C and D learned from the same pictures and side labels as B and swap 1 and 2.
- **Skeleton or start:** D has 17 joints and Roboflow's default start. B has 20 joints and our own start. That pair is where the swaps come in. These runs cannot say which of the two does it.
- **Face points (F against G):** 12 swaps without them, 10 with them. No difference we can see.
- **Toes from ankles (F, G):** hand-marked toes 12.7 and 10.3, against 16.5 to 20.6 for A, B, v5 and E. Better, but the neck is gone too, so it is not a clean test. Whole-body ViTPose gets about 2.4 to 3.9, so no RF-DETR toe is near it.

## Mirror test (`flip.py`, 44 Yamal pictures)

In a mirrored picture, a correct model must change every limb's name. v5 did in 23, v3 in 30, stock in 39. v5 kept the name on the same limb in 18, so at least one of its two answers is wrong there. v3 did so in 7, stock in 0. The rest are unclear.

## Where v5 swaps

In 7 of 8 Yamal shots, small and large players alike: live wide 4 of 5, close behind the kicker 4 of 5, high behind diagonal 4 of 6, high behind play 3 of 5, close behind and high 3 of 6, high side 2 of 5, close side at ground level 2 of 6, close front side 0 of 6.
Training has similar views: close from behind in Serie A shot 5 and De Bruyne shot 7, wide from behind in De Bruyne shot 4 and Ronaldo's "behind".

## Flips during training

Every recipe says no augmentation. The API shows no left and right pairs for our skeleton. The open-source package flips pictures by default and swaps the names when it knows the pairs. We cannot see what Roboflow's own trainer does.

## Limits

One unseen kick, one player. One run of each except v5. The plans of A, B and C were saved a few minutes late (each says so).
Files: `plan.md`, `run.json`, `results.json`, `epochs.json`, `table.json` (all runs), `flip.json`. Code for all runs: `build.py`, `rf.py`, `evaluate.py`.
