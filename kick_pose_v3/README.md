# kick-pose-v3: v2 again, starting from the stock pose model

**No hosted training has started from the stock pose weights yet. Naming the stock model is refused, and our own uploads of the same weights fail on Roboflow. The one approved training is unused.**

- **Upload route:** four uploads accepted, none usable. See `upload.md`.
- **Preview started from the app:** starts from near zero, like v2, and is worse than stock on the unseen angle. See `app_run.md`.
- **RF-DETR Pose started from the app:** learned fast, then failed at export, so there is no model. See `rfpose_run.md`.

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

## Scores so far (nothing new; v3 has none)

Median error in % of his height. A: 12 Pulisic front pictures, a person's marks. B: 31 Pulisic front pictures, our own labels.

| | n | v3 | v2 | v1 | stock |
|---|---|---|---|---|---|
| A ankles | 24 | not trained | 29.6 | 24.5 | 4.0 |
| A ankles within 6 frames of contact | 6 | not trained | 33.2 | 32.6 | 25.5 |
| B arms | 186 | not trained | 17.4 | 13.1 | 5.0 |
| B ankles | 14 | not trained | 19.8 | 22.7 | 7.0 |
| Bunching, wrists and ankles (1 = right) | 76 | not trained | 0.69 | 0.69 | 0.97 |

## Other ways on, each needing a decision

1. **Start it in the Roboflow app.** The answer itself points there. Use `kick-pose-v2` version 1 and this checkpoint, with v2's settings.
2. **Ask through the API with the short name** `rfdetr-keypoint-preview`, which the documentation gives for the public model. Not tried. It may be the same as the default, which would change nothing.
3. **Ask Roboflow** which weights v1 and v2 started from. This costs no training.

`plan.md` holds the scoring rules and what would count. `evaluate.py` is ready for a v3 model but has not been run.
There is no `results.json` for v3, because there is no model. `results_app.json` is the app run.

## For the RF-DETR team

- Two hosted runs of `rfdetr-keypoint-preview` (203 training pictures of two kicks, 50 epochs, no checkpoint named) placed limbs worse than the stock model on a held-out angle. Wrists sat at about 0.6 of their true distance from the hips. Using COCO-17 joint order in the second run did not change that.
- Both came back with `fromScratch: true` and `checkpoint: null`. The API reference defines the flag as "True when training did not start from a checkpoint", but also says leaving the checkpoint out starts "from the default public checkpoint". From the answers we cannot tell which happened.
- A third request named the stock pose model we call for inference and got a 403: private to another workspace. We did not find, in the API reference copy we have, which ID to use for the public keypoint weights.
