# Run D: one-stage model, COCO's 17 joints, default start

**The swaps are gone (2 of 44), with the same labels as run B (26). It misses the ankle mark.**

| Mark | Got | Met |
|---|---|---|
| ankles <= 4.5 | 6.7 | **no** |
| shoulders to ankles <= 6.6 | 6.0 | yes |
| reach 0.90-1.10 | 0.95 | yes |
| toes < 27.6 | none | not scored |
| yamal exchanged <= 2 | 2 | yes |
| yamal shoulders to ankles <= 2.6 | 1.5 | yes |

Pulisic: % of his height, front angle. Yamal: 44 pictures, agreement with ViTPose, not truth.

So the extra joints, or our own starting weights, bring the swaps in. This run cannot say which.

All runs side by side: `training/pose_finetunes/v6/README.md`. Plan: `plan.md`. Numbers: `results.json`, `run.json`, `epochs.json`.
