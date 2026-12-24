# kick-pose-v3: plan, rewritten 2026-12-23 before any training

**Question:** does a hosted training work if it really starts from the stock pose weights?
The first route, naming the stock model as `checkpoint`, was refused (403, see `README.md`). This is the second route. **Status:** the fifth upload worked (`upload.md`), the check passed, and the training is running on version 4, which is identical to version 1. The rules below were set before it started.

## Route

1. Build the stock pose weights in our 20-joint skeleton, no training (`bundle.py`). Done and checked.
2. Upload them as the model `kick-pose-v3-start` in the project `kick-pose-v2`, not tied to a version (`upload.py`).
3. Compare hosted and local joints on 5 training pictures. If they do not match, stop.
4. One training of `kick-pose-v2` version 1 with `checkpoint` set to the uploaded model. Everything else as v2: 203 / 21 / 22 pictures, 20 joints, 50 epochs, early stopping off, no augmentation, same recipe. One run at most.

The 31 Pulisic front pictures and 25 Ronaldo test frames are never uploaded. Hand marks are used for scoring only.

## Measures: v2's rules, unchanged

Same crop files, confidence limit 0.05, joint limit 0. Error in % of his height. Left and right stay as the model names them.
The detection is the highest-scoring one whose own box overlaps his box by at least 0.3. None = a miss, counted. Stock, v1 and v2 answers are the stored ones.

- **A.** Front angle, 12 pictures, blind hand marks: ankles, toes; all, and within 6 frames of contact. Main: the upright crop. Second: the better-scoring of upright and turned.
- **B.** Front angle, 31 pictures, our own fitted labels: median per joint group.
- **C.** Lamine Yamal clip, 30 crops: people and kicker found above 0.5. No accuracy verdict.
- **Bunching** on B's pictures: distance of wrists and ankles from the model's own hip centre over the labelled distance, median. 1 = right.
- **Better / worse** only if the 90% interval of the paired difference (4000 resamples of whole pictures) is wholly on one side of 0.

## Pass mark

All three:

| | v2 | needed |
|---|---|---|
| Keypoint mAP50 on validation, epochs 1 to 5 | 0.02 to 0.4 | well above zero: at least 10 in one of them (laptop run from pose weights: 87 at epoch 3) |
| Reach, wrists and ankles, B (n = 76) | 0.69 | 0.90 to 1.10 |
| A ankles, hand marks (n = 24) | 29.6 | at most 6.0 (stock 4.0) |

- Only the first: the weights were used, but training still harms the unseen angle.
- Not even the first: the uploaded weights were probably not used. Then nothing is learned about the starting weights.
- The laptop's own fine-tune did not pass all three: reach 0.83, hand-marked ankles 13.9. So a pass is not expected for certain.

One run each, one held-out clip, chance between runs not measured.
