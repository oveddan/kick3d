# kick-pose-v9 (run G): 19 joints, toes started from ankles

**The best RF-DETR toes so far (10.3), and it misses only the swap mark: 10 of 44.** Face points make no difference we can see: its twin without them swaps 12.

| Mark | Got | Met |
|---|---|---|
| ankles <= 4.5 | 4.0 | yes |
| shoulders to ankles <= 6.6 | 4.4 | yes |
| reach 0.90-1.10 | 1.01 | yes |
| toes < 27.6 | 10.3 | yes |
| yamal exchanged <= 2 | 10 | **no** |
| yamal shoulders to ankles <= 2.6 | 1.9 | yes |

Pulisic: % of his height, front angle. Yamal: 44 pictures, agreement with ViTPose, not truth.

- Yamal toes against ViTPose (n=80): closer than run F by 2.2 points, 90% interval 1.2 to 3.1.
- 11 of the 21 hand-marked toes are still over 10% off. Whole-body ViTPose is at about 2.4 to 3.9.
- Blank eyes and ears: see `training/pose_finetunes/v3/upload.md`.

All runs side by side: `training/pose_finetunes/v6/README.md`. Plan: `plan.md`. Numbers: `results.json`, `run.json`, `epochs.json`.
