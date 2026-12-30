# kick-pose-v4: plain COCO-17 joints, default start

**With COCO's 17 joints the hosted default does start with pose knowledge.** On an angle it never saw it is slightly better than the stock model on our labels, and level with it on a person's marks. With our 20-joint skeleton the same default starts near zero.

Training `b6f808c6f08873349f9a`, model `3d-sports/kick-pose-v4-1-rfdetr-keypoint-preview-t1`, project `kick-pose-v4` version 1. Same 246 pictures, split and settings as v2, no `checkpoint`. The one change is the skeleton: neck and toes dropped (`plan.md`).

## Keypoint mAP50 by epoch, 21 validation pictures

| epoch | 1 | 2 | 3 | 5 | 10 | 50 |
|---|---|---|---|---|---|---|
| v4, COCO-17, default | 19.6 | 35.5 | 54.4 | 76.7 | 86.5 | 95.9 |
| v3, 20 joints, our upload of the pose weights | 10.3 | 45.3 | 47.6 | 70.1 | 83.7 | 96.6 |
| v2, 20 joints, default | 0.06 | 0.02 | 0.06 | 0.39 | 0.21 | 89.6 |

The rule set beforehand was at least 10 in one of epochs 1 to 5.

## On pictures it never saw

Median error, % of his height. A: 12 Pulisic front pictures, a person's marks. B: 31 Pulisic front pictures, our labels. C: 30 Lamine Yamal pictures, no labels.

| | n | v4 | v3 | v2 | v1 | app | stock | laptop E2 |
|---|---|---|---|---|---|---|---|---|
| A ankles | 24 | 3.8 | 4.5 | 29.6 | 24.5 | 25.1 | 4.0 | 13.9 |
| A ankles near contact | 6 | 16.4 | 24.0 | 33.2 | 32.6 | 30.7 | 25.5 | 33.1 |
| B shoulders to ankles | 324 | 5.1 | 6.3 | 15.7 | 12.5 | 13.9 | 6.6 | 7.7 |
| B reach (1 = right) | 76 | 0.94 | 0.93 | 0.69 | 0.69 | 0.67 | 0.97 | 0.83 |
| C kicker above 0.5 | 30 | 25 | 25 | 28 | 27 | 26 | 25 | not run |

- Against stock, B shoulders to ankles: better by 0.9 points, 90% interval 0.2 to 2.0. A ankles: cannot tell.
- It has no neck or toes.
- The front angle is an unseen angle of a kick whose other angles are in training. One run; chance between runs is not measured.

Files: `run.json`, `epochs.json`, `results.json`, `fresh_clip.jpg`. Scored with `training/pose_finetunes/v3/evaluate.py score coco17`, which writes into `training/pose_finetunes/v3/`; its files were moved here.
