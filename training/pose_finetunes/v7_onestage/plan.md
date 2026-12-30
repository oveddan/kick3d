# Run D: one-stage model, COCO's 17 joints. Plan, 2026-12-24, on disk before the training was started

**Question:** do the three extra joints, or the hand-loaded starting weights they need, cause v5's left and right swaps?

- Model: `rfdetr-keypoint-preview`, 50 epochs, early stopping off, no augmentation: v5's settings.
- **No checkpoint is named.** With COCO's 17 joints Roboflow's default keeps the pose weights; with our 20 it does not.
- Data: `kick-pose-v7` version 1, already uploaded for run C. The same 321 pictures and split, 17 joints, eyes and ears by v3's rule, the 6 side fixes. Nothing new is uploaded.

**How it will be read:** run B has the same labels with 20 joints and the hand-loaded start. If the swaps are in B and not here, the extra joints or that start are involved; this cannot tell which. The run-to-run noise from run E applies.

## Pass mark

As v5, plus the last two. All must hold.

| | Pass |
|---|---|
| Pulisic front, ankles, a person's marks, n=24, median % of his height | at most 4.5 |
| Pulisic front, shoulders to ankles, our labels, n=324 | at most 6.6 |
| Pulisic front, reach, n=76 | 0.90 to 1.10 |
| Pulisic front, toes, a person's marks, n=21 | under 27.6 (not scored: no toes) |
| Lamine Yamal, pictures with left and right exchanged | at most 2 of 44 |
| Lamine Yamal, shoulders to ankles, agreement with ViTPose | at most 2.6 |

Yamal is the unseen kick; those two are agreement with ViTPose, not truth. The Pulisic front angle is an unseen angle of a kick that is in training. Scoring rules are v5's, unchanged. Also reported: the kicker found on 30 Yamal pictures at 0.5 and at 0.05.

One training. A bad result is reported, not repeated.
