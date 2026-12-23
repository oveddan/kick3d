# kick-pose-v3: plan, written 2026-12-23 before any training

**Question:** were v1 and v2 worse than the stock model because training did not start from the stock pose model's weights?
Neither run named a starting checkpoint, and the API marked both models `fromScratch: true`.

## The one change

The training call also sends `checkpoint = microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1`.

- **Why this one:** it is the stock pose model v1 and v2 were compared with, called by this same ID for every stock answer. If its knowledge carries over, this is the knowledge we measured.
- **The alternative** seen in the documentation is the short name `rfdetr-keypoint-preview`, the general name of the same preview model for inference. Not used: it is also the model type, so a run naming it could not be told from the default. Whether both are the same weights was not checked.
- The API reference allows "a public model ID, or one from this workspace". Whether this ID counts, and whether a 17-joint model may start a 20-joint one, is not known.
- **If the call is refused, the request and answer are recorded and nothing else is started.** One run at most.

## The same as v2

The data is not uploaded again. This is a second training on the **same dataset version** (`kick-pose-v2`, version 1): 246 pictures, 203 train, 21 validation, 22 test, 20 joints.
Before training, the version's export is compared with v2's label files: names, order, positions, flags, split.
Same model type, 50 epochs, early stopping off, no augmentation, same recipe (`rf.py` stops if it differs from v2's). `manifest.json` is v2's.
The 31 Pulisic front pictures and 25 Ronaldo test frames stay out. Hand marks are used for scoring only.

## Measures: v2's rules, unchanged

Same crop files, confidence limit 0.05, joint limit 0. Error in % of his height. Left and right stay as the model names them.
The detection is the highest-scoring one whose own box overlaps his box by at least 0.3. None = a miss, counted. Stock, v1 and v2 answers are the stored ones.

- **A.** Front angle, 12 pictures, blind hand marks: ankles, toes; all, and within 6 frames of contact. Main: the upright crop. Second: the better-scoring of upright and turned.
- **B.** Front angle, 31 pictures, our own fitted labels: median per joint group.
- **C.** Lamine Yamal clip, 30 crops: people and kicker found above 0.5. No accuracy verdict.
- **Bunching** on B's pictures: distance of wrists and ankles from the model's own hip centre over the labelled distance, median. 1 = right.
- **Better / worse** only if the 90% interval of the paired difference (4000 resamples of whole pictures) is wholly on one side of 0.

## What would count

Known: A ankles stock 4.0, v1 24.5, v2 29.6. Bunching stock 0.97, v1 0.69, v2 0.69.

| result | rule |
|---|---|
| **The starting weights were the problem** | A, all ankles: v3's median at most 2 points above stock's (at most 6.0), **and** bunching (wrists and ankles together) between 0.90 and 1.10 |
| **They were part of it** | not the above, but v3 is "better" than v2 on A's ankles **or** on B's shoulders to ankles, and "worse" on neither |
| **No sign that they mattered** | anything else |

If the API takes the call but does not show that the checkpoint was used, a poor result says nothing about the starting weights, and the README must say so.
One run each, one held-out clip, chance between runs not measured.
