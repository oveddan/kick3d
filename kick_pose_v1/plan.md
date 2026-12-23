# kick-pose-v1: plan, written 2026-12-23 before any upload, training or result

One baseline fine-tune of RF-DETR keypoint preview on this project's kick pictures, compared with the stock model.

## What goes in (246 pictures; `manifest.json` lists them)

| split | total | Pulisic live + side | Ronaldo |
|---|---|---|---|
| train | 203 | 52 | 151 |
| valid | 21 | 4 | 17 |
| test (Roboflow requires one; not used here) | 22 | 6 | 16 |

- **Split:** the experiment's time blocks, applied to both clips. `valid` is every picture 0.18 to 0.26 s after contact, all angles together. `test` is the pictures within 0.041 s either side of it. The rest is `train`.
- **Labels, crops, boxes, 16 joints, flags (2 seen, 1 hidden, 0 unlabelled):** the experiment's own functions. On the 249 pictures both have, the labels are the same.
- **JPEG quality 95.** The experiment used 91 to 94. Roboflow shares one annotation between pictures with identical pixels, so these must differ. Checked: no picture has the same pixels as one of the experiment's.
- **All pictures are kept,** also those with more than 2 unlabelled joints. The experiment dropped those. This is a difference from it.

## Held out, never uploaded

- **25 Ronaldo test frames,** checked by video frame number against the test list: 0 of them in the upload. The same check covers all 61 frames of the hand-marked test set.
- **All 31 Pulisic front pictures** (12 have hand marks). Checked: no uploaded picture has the same video frame.
- The Lamine Yamal clip (`7fq5-PfVlCg`), never used for poses.

## Settings

Workspace `3d-sports`, private project `kick-pose-v1`. `rfdetr-keypoint-preview`, 50 epochs, early stopping off (as in the experiment's later runs), resize to 576 x 576 (stretch), no augmentation, everything else Roboflow's default. No seed can be set.
**One run.** Collapse means: box loss jumps and stays up, and box mAP ends at 0. Only then, one unchanged restart.

## Measures, fixed now

Both models get the same crop files through hosted inference, confidence limit 0.05, joint limit 0. Error is in % of his height (head centre to ankles), from the stored `H_px`.
The detection used is the highest-scoring one whose joints' extent overlaps his box by at least 0.3 (the rule in `handmarks/score`). None = a miss, counted. Left and right stay as the model names them.

- **A. Front angle, 12 pictures, blind hand marks with status "placed".** Ankles: both models. Toes: new model only, the stock model has none. Median, 90th percentile, n, number over 10%; also within 6 frames of contact against the rest.
  Main: the upright crop. Second: the better-scoring of upright and turned 90 degrees, the earlier score's headline for the stock model.
- **B. Front angle, 31 pictures, fit labels, all labelled joints.** Median per group. This measures imitation of our own labels, not accuracy. Stock has no neck or toes, and its nose is not our head centre.
- **C. Lamine Yamal clip,** 10 shots x frames (contact -10, 0, +10) = 30 crops. The kicker is pointed out by eye, a stock detection near that point gives the box, and the crop is padded as in training. No labels: a picture, and the number of crops where each model returns him above 0.5.

**Verdict rule for A and B:** paired difference (new minus stock) of the error on shared points, its median, 90% interval from 4000 resamples of whole pictures. Better or worse only if the interval lies wholly on one side of 0; otherwise "cannot tell". C gets a count and no accuracy verdict.

## Known weaknesses

- Labels come from our own pipeline, not from people. Blurred feet are unlabelled, not guessed. The experiment found unlabelled joints are not simply skipped in training.
- The front pictures show the same moments of the same kick as the training pictures from the other two angles. Test A is not clean.
- Two clips, two players, near-copy pictures, one run.

## Changed after the first scoring (2026-12-23, results had been seen)

The planned rule for choosing the detection (joints' extent overlaps his box by 0.3) threw away 23 of 31 front pictures for the new model.
It had found him in all 31: score above 0.5 and its own box on his. Its skeletons were too narrow to pass. So the rule hid its worst skeletons and scored only the good ones.
The main results now choose by the detection's **own box** (overlap at least 0.3, highest score), the rule type used in `training/exp_unlabelled/evaluate.py`, for both models alike.
The planned rule's results are kept in `results.json` under `planned_rule`. Nothing else changed: same answers, crops, marks and statistics.
