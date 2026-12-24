# kick-pose-v3: v2 again, starting from the stock pose model

**Starting from the stock pose weights fixed the hosted fine-tune. On an angle it never saw it beats v2, v1 and the app run, and is level with stock.** Training `592061e52e59c83048a1`, model `3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t2`. Same pictures and settings as v2; the only change is `checkpoint`, set to our own upload of the stock weights (`3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1`).

It met all three marks set in `plan.md` before the run: early mAP50 of 10 or more, reach 0.90 to 1.10, ankles at most 6.0.

- **Upload:** worked on the fifth try. The file must keep an empty background class before the person. See `upload.md`.
- **Preview started from the app:** starts from near zero, like v2, and is worse than stock on the unseen angle. See `app_run.md`.
- **RF-DETR Pose:** with our 20 joints it failed at Roboflow's export three times out of three. With COCO-17 joints it finished. See `rfpose_run.md` and `rfpose_api.md`.
- **Plain COCO-17 joints:** the hosted default then starts with pose knowledge by itself. See `../kick_pose_v4/README.md`.

## First route: name the stock model (refused by Roboflow)

One change from v2: the training call also named a starting checkpoint, `microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1`. That is the stock model every score here is compared with.
Everything else was v2's: the same Roboflow dataset version (`kick-pose-v2`, version 1), 203 / 21 / 22 pictures, 20 joints, 50 epochs, same recipe. Before the call, the labels on Roboflow were checked against v2's files and matched.

## What Roboflow answered

HTTP 403, code `checkpoint_access_denied`:

> Checkpoint "microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1" is private to another workspace. Training through the API can only start from this workspace's own checkpoints or public ones; start this training in the Roboflow app to use it.

- The refusal is about **access**, not about 17 joints against 20. Whether that mismatch is allowed was not reached.
- We can run this model through the API but cannot start training from it through the API.
- Checked afterwards: no training started. The plan allowed one request and no fallback, so nothing else was tried.
- The full request and answer are in `run.json`.

## Scores

Hosted keypoint mAP50 by epoch, validation pictures (n=21):

| epoch | 1 | 2 | 3 | 5 | 10 | 50 |
|---|---|---|---|---|---|---|
| v3 | 10.3 | 45.3 | 47.6 | 70.1 | 83.7 | 96.6 |
| app run | 0.06 | 0.17 | 0.05 | 0.16 | 0.20 | 87.6 |
| v2 | 0.06 | 0.02 | 0.06 | 0.39 | 0.21 | 89.6 |

Median error in % of his height. A: 12 Pulisic front pictures, a person's marks. B: 31 Pulisic front pictures, our own labels. C: 30 Lamine Yamal pictures, no labels.

| | n | v3 | v2 | v1 | app | stock | laptop E2 |
|---|---|---|---|---|---|---|---|
| A ankles | 24 | 4.5 | 29.6 | 24.5 | 25.1 | 4.0 | 13.9 |
| A ankles near contact | 6 | 24.0 | 33.2 | 32.6 | 30.7 | 25.5 | 33.1 |
| A toes | 21 | 27.6 | 37.5 | 38.4 | 33.4 | none | 66.7 |
| B shoulders to ankles | 324 | 6.3 | 15.7 | 12.5 | 13.9 | 6.6 | 7.7 |
| B reach (1 = right) | 76 | 0.93 | 0.69 | 0.69 | 0.67 | 0.97 | 0.83 |
| C kicker above 0.5 | 30 | 25 | 28 | 27 | 26 | 25 | not run |

- Against stock: A ankles and B shoulders to ankles, cannot tell. B head and knees are better.
- Still weak: toes, and ankles near contact. 10 of 24 ankles are over 10% off, the same count as stock.
- `results.json` has every number, `fresh_clip.jpg` the C pictures.
- The training record has no `fromScratch` or checkpoint field, so the API does not confirm what it started from.

## For the RF-DETR team

- Naming our own upload of the public weights as the checkpoint fixed it. A documented public checkpoint id for this model would remove the need to upload.
- Two hosted runs of `rfdetr-keypoint-preview` (203 training pictures of two kicks, 50 epochs, no checkpoint named) placed limbs worse than the stock model on a held-out angle. Wrists sat at about 0.6 of their true distance from the hips. Using COCO-17 joint order in the second run did not change that.
- Both came back with `fromScratch: true` and `checkpoint: null`. The API reference defines the flag as "True when training did not start from a checkpoint", but also says leaving the checkpoint out starts "from the default public checkpoint". From the answers we cannot tell which happened.
- A third request named the stock pose model we call for inference and got a 403: private to another workspace. We did not find, in the API reference copy we have, which ID to use for the public keypoint weights.
