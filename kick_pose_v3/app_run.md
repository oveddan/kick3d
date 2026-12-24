# The Preview run started from the Roboflow app (2026-12-23)

**It starts from near zero, like v2, and ends worse than the stock model at the unseen angle. Starting from the app with "COCO Pretrained Weights" did not bring pose knowledge.**

Training `8437a6a89234ad5ae595`, project `kick-pose-v2`, version 1 (246 pictures, 203 / 21 / 22), 20.5 minutes, 50 epochs. v2 is the same training started through the API.

## Checkpoint options in the app (as reported by the person who started it)

- "Train from COCO Pretrained Weights", used here: "Starts from COCO pretrained weights. RF-DETR Keypoint automatically uses COCO pretraining for best results."
- "Train from Public Checkpoint", greyed out: "No public checkpoints available for this model type."
- "Train from Previous Checkpoint": our own earlier runs only.

## Its record against v2's

Same: model type `rfdetr-keypoint-preview`, dataset version, every hyperparameter, no augmentation, 576 x 576.
Different, apart from ids and times:

- `online_augmentation.probability: 1` is stated (there are no augmentation steps, so it should change nothing).
- A `compatibility` block is stated: transform backend `roboflow-transform-pipeline`, no online resize.
- `recipe_id` differs.

Neither training record has a `fromScratch` or checkpoint field. Those are only on the version record, which still describes v2 (`fromScratch: true`, `checkpoint: null`). **So the API does not say what the app run started from.**

## Keypoint scores on the 21 validation pictures, %

| Epoch | App mAP50 | App mAP50-95 | v2 mAP50 | v2 mAP50-95 |
|---|---|---|---|---|
| 1 | 0.06 | 0.01 | 0.06 | 0.01 |
| 2 | 0.17 | 0.02 | 0.02 | 0 |
| 3 | 0.05 | 0.01 | 0.06 | 0.01 |
| 5 | 0.16 | 0.02 | 0.39 | 0.04 |
| 10 | 0.20 | 0.02 | 0.21 | 0.02 |
| 20 | 51.4 | 7.1 | 19.3 | 2.5 |
| 30 | 80.0 | 24.0 | 60.8 | 15.7 |
| 40 | 93.9 | 28.9 | 78.3 | 23.7 |
| 50 | 87.6 | 34.3 | 89.6 | 40.9 |

The laptop run from pose weights had mAP50 36.5 at epoch 1 and 86.7 at epoch 3. Its scoring tolerance may differ from Roboflow's.

## Unseen angle: median error in % of his height

A: 12 Pulisic front pictures, hand marks. B: 31 Pulisic front pictures, our own labels. C: 30 Lamine Yamal crops, no labels.

| | n | App | v2 | v1 | stock |
|---|---|---|---|---|---|
| A ankles | 24 | 25.1 | 29.6 | 24.5 | 4.0 |
| A ankles near contact | 6 | 30.7 | 33.2 | 32.6 | 25.5 |
| A toes | 21 | 33.4 | 37.5 | 38.4 | none |
| B shoulders to ankles | 324 | 13.9 | 15.7 | 12.5 | 6.6 |
| B arms | 186 | 15.8 | 17.4 | 13.1 | 5.0 |
| B hips | 62 | 8.9 | 10.9 | 7.1 | 7.0 |
| B knees | 62 | 15.2 | 17.0 | 14.9 | 12.4 |
| B ankles | 14 | 18.9 | 19.8 | 22.7 | 7.0 |
| Reach, wrists and ankles (1 = right) | 76 | 0.67 | 0.69 | 0.69 | 0.97 |
| C kicker found above 0.5 | 30 | 26 | 28 | 27 | 25 |

- Worse than stock on A ankles (paired difference 9.8, 90% interval 0.5 to 23.0) and on B shoulders to ankles (3.8, 0.4 to 5.9).
- Somewhat better than v2 on both (-8.1 and -1.4, intervals below 0). The recorded settings are the same, so this may be chance between runs. Limbs are as bunched as before.

## Asking each model

The app run did not replace v2's model: `kick-pose-v2/1` is still recorded as v2. By name:
v2 is `3d-sports/kick-pose-v2-1-rfdetr-keypoint-preview-t1`, the app run is `3d-sports/kick-pose-v2-1-rfdetr-keypoint-preview-t2`.

Files: `epochs_app.json`, `results_app.json`, `hosted_curves.jpg`.
