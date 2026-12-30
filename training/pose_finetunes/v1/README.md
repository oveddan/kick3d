# kick-pose-v1: a first fine-tune of RF-DETR on our kick pictures

**It is worse than the stock model at placing feet.** It finds the player well, but it draws his arms and legs too close to the middle of his body. Do not use it in the demo as a better pose model.

## What was trained

- Roboflow's `rfdetr-keypoint-preview`, 50 epochs, early stopping off, no augmentation. One run, no restart, 20 minutes on 2026-12-23.
- Model: `3d-sports/kick-pose-v1-1-rfdetr-keypoint-preview-t1` (project `kick-pose-v1`, version 1, private).
- 246 pictures: 62 of Pulisic (live and side angles) and 184 of Ronaldo. 203 train, 21 validation, 22 test. Every label came back from Roboflow as sent.
- Never uploaded: all 31 Pulisic front pictures and the 25 Ronaldo test frames.
- Roboflow's keypoint scores on validation: mAP50 95.8%, mAP50-95 56.9%. **These score joints on near-copies of the training pictures, not on a new angle.** The API showed no credit figure.
- *Correction, 2026-12-23: this file first called these box scores. The API reference says they score keypoints, and our own rescoring agrees.*

Errors below are in % of his height in the picture (head centre to ankles). Lower is better. "Over 10%" counts clear misses.

## A. Pulisic, front angle, against a person's marks (12 pictures)

| points | new: median / 90th | over 10% | stock: median / 90th | over 10% |
|---|---|---|---|---|
| ankles, all | 24.5 / 51.4 | 22 of 24 | 4.0 / 72.4 | 10 of 24 |
| ankles, within 6 frames of contact | 32.6 / 53.9 | 6 of 6 | 25.5 / 87.4 | 4 of 6 |
| ankles, the rest | 23.1 / 44.4 | 16 of 18 | 2.1 / 54.0 | 6 of 18 |
| toes, all | 38.4 / 80.8 | 21 of 21 | has no toes | |
| toes, within 6 frames | 82.0 / 87.2 | 4 of 4 | | |
| toes, the rest | 27.1 / 64.2 | 17 of 17 | | |

**Verdict: worse on ankles.** Typical difference 15.4 points, 90% interval 4.0 to 23.4. Near contact alone (3 pictures) we cannot tell; both are bad there.
This is not a clean test: the same moments, seen from the other two angles, were in training. That should have helped the new model.

## B. Pulisic, front angle, against our own fitted labels (31 pictures)

This measures how well a model imitates our labels, not whether it is right.

| joints | n | new, median | stock, median | verdict |
|---|---|---|---|---|
| head | 31 | 4.3 | 7.8 | not comparable: stock gives the nose, we label the head's centre |
| neck | 31 | 3.6 | has none | |
| arms | 186 | 13.1 | 5.0 | worse |
| hips | 62 | 7.1 | 7.0 | cannot tell |
| knees | 62 | 14.9 | 12.4 | cannot tell |
| ankles | 14 | 22.7 | 7.0 | worse |
| toes | 11 | 20.5 | has none | |

## C. Lamine Yamal clip, never used for poses (30 crops, no labels)

| | new | stock |
|---|---|---|
| crops with any person above 0.5 confidence | 27 of 30 | 27 of 30 |
| crops with a box on the kicker above 0.5 | 27 of 30 | 25 of 30 |

**Verdict: finding a person, no difference. Accuracy: cannot tell, there are no labels.** By eye in `fresh_clip.jpg`, the stock skeleton follows his limbs better in most crops; the new one is too narrow.
The kicker was pointed out by eye and boxed by the stock model. In two crops a skeleton is on the neighbour: stock at 2473+10, new at 3067+0.

## Two things to know about these numbers

- **One rule was changed after seeing results** (end of `plan.md`). The planned rule picked a detection by its skeleton. It threw out 23 of 31 front pictures for the new model because its skeletons were too narrow, and called it "better" on 4 leftover ankles. We now pick by the box, for both models. The old results are in `results.json` under `planned_rule`.
- **It learnt its own pictures, and carried little of that over** (`check_inference.json`, against fitted labels). Median ankle error for Ronaldo: 4.6 on training pictures (n 47), 14.9 on validation (n 24). For Pulisic: 7.5 on training pictures (n 8), 22.7 on the unseen angle (n 14).

## Known weaknesses

- Two kicks, two players, near-copy pictures, one run. Another run could differ.
- Labels come from our own pipeline, not from people. Blurred feet were left unlabelled: only 142 of 203 training pictures have a left ankle label, 99 a left toe.
- The API marks the model "fromScratch". We do not know if training started from the stock pose weights. No per-epoch curve was returned.

## Next run

1. Ask Roboflow whether this training starts from the stock pose weights. If not, use a route that does.
2. Add many more kicks and players, plus ordinary people pictures. More epochs on these two clips is unlikely to help.
3. Check the left/right flip pairs, then turn on flips and rotation.
4. Judge by joint error on a held-out clip with hand marks. Roboflow's validation score hid this failure.
