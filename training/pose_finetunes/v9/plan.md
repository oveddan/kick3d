# kick-pose-v9 (run G): plan, 2026-12-24, on disk before the upload and the training

**Question:** do the face points help, hurt or make no difference to naming left and right on back views?

This is the twin of run F (`training/pose_finetunes/v8/plan.md`). **The one difference is four joints:** eyes and ears are in the skeleton here and not there. 19 joints: COCO's 17 in COCO's order, then left toe and right toe. No neck.

Eyes and ears are labelled by run A's rule: only where the stock model is sure of the point. Elsewhere they are blank (v = 0).

## What stays

Run F's pictures, split, side fixes, recipe and settings. The starting weights are made the same way: each COCO joint from the stock model's own row, each toe a copy of its ankle. The same checks must pass before training.

## What is compared with run F

- Yamal, 44 pictures: exchanged pictures, split into seen from behind and from the front; ankles and toes, as named and with exchanged names forgiven.
- Pulisic front angle: hand-marked ankles (n=24) and toes (n=21).

Run E says how far two identical runs can differ. A gap no larger than that shows nothing.

## Pass mark

As v5, plus the last two. All must hold.

| | Pass |
|---|---|
| Pulisic front, ankles, a person's marks, n=24, median % of his height | at most 4.5 |
| Pulisic front, shoulders to ankles, our labels, n=324 | at most 6.6 |
| Pulisic front, reach, n=76 | 0.90 to 1.10 |
| Pulisic front, toes, a person's marks, n=21 | under 27.6 |
| Lamine Yamal, pictures with left and right exchanged | at most 2 of 44 |
| Lamine Yamal, shoulders to ankles, agreement with ViTPose | at most 2.6 |

Yamal is the unseen kick; those two are agreement with ViTPose, not truth. The Pulisic front angle is an unseen angle of a kick that is in training. Scoring rules are v5's, unchanged. Also reported: the kicker found on 30 Yamal pictures at 0.5 and at 0.05.

One training. A bad result is reported, not repeated.
