# Uploading our own pose weights to Roboflow

**It works when the file keeps an empty background class before the person, and is uploaded to a dataset version. Four uploads without that background class failed.** The working model is `3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1`. Hosted training accepts it as `checkpoint`.

## Five uploads of the same weights (2026-12-23)

"Joints per class" is `num_keypoints_per_class` in the file. "Class list" is `class_names.txt`.

| Route | Joints per class | Class list | What Roboflow did |
|---|---|---|---|
| Workspace | `[20]` | background, player | listed; no record, no error; inference 404; as checkpoint: 400 "is not trained" |
| Workspace | `[20]` | player | listed; no record, no error; inference 404 |
| Version 3 | `[20]` | background, player | failed after 2.8 minutes: `max() iterable argument is empty` |
| Version 2 | `[20]` | player | failed after 3.5 minutes: the same message |
| **Version 4** | **`[0, 20]`** | background, player | **works: answered 3 minutes after the file arrived** |

- **The fix is the layout.** Versions 3 and 4 used the same route and the same class list. Only the joints per class (and the matching tensors) differ.
- `[0, 20]` means: background with no joints, then the person with 20. The stock weights are laid out the same way, `[0, 17]`.
- The `rfdetr` package makes `[20]` by itself when it reads our dataset. So **a model fine-tuned on a laptop with this dataset would probably fail to upload in the same way**. Not tried.
- Our reading of the error: the converter skips the first class, and with `[20]` nothing is left. We have not seen Roboflow's code.
- The new layout was not tried on the workspace route.
- All versions were checked to be identical to version 1. Version 1's models are untouched, and nothing was deleted. The four unusable models are still listed.

## Hosted against laptop

5 training pictures, the same file: the median joint difference is 0.25% of his height (100 joints, 90% under 0.81%). The pass mark, set before, was 2%. One picture (`ronaldo_behind_1458`) has a joint 48% apart; its median is 0.47%.

## To repeat

Run from the project folder. `KP=kick_pose_local/.venv/bin/python`, `PY=training/exp_unlabelled/.venv/bin/python`. The key helper must allow `GET /{workspace}/{project}/{version}/uploadModel`.

1. Build the file: `$KP -B kick_pose_v3/schema_check.py`. It loads the stock weights with `num_keypoints_per_class=[0, 20]` and `num_classes=1`, sets the class name `player`, and calls rfdetr's `export_for_roboflow`. It then scores the result on the laptop.
2. Pack it: `$KP -B kick_pose_v3/layout.py pack`. This is the SDK's own packing (`rfdetr-keypoint-preview`).
3. Make an identical dataset version, check it, upload: `$PY -B kick_pose_v3/layout.py upload`. The script is fixed to version 4 and refuses to run twice.
   - `GET /3d-sports/kick-pose-v2/4/uploadModel?modelType=rfdetr-keypoint-preview` answers 200 with a signed address.
   - `PUT` the zip there: 200. No key is sent.
4. Wait: `$PY -B kick_pose_v3/layout.py watch 15`.
5. Compare: `$PY -B kick_pose_v3/hosted_check.py 3 <model id> local_check_v4.json`.
6. Train from it: `$PY -B kick_pose_v3/start.py`. It sends v2's request plus `checkpoint`. One training only.

The failed ones: `bundle.py` and `upload.py` (first), `version2.py`, `ab.py a`, `ab.py b`.

## The first upload, step by step (Pacific time)

| Time | Step | Answer |
|---|---|---|
| about 17:32 | `POST api.roboflow.com /3d-sports/models/prepareUpload` through our first key helper | 403 from the helper, not from Roboflow |
| 17:46 | The same call, helper widened: `modelType=rfdetr-keypoint-preview`, `modelName=kick-pose-v3-start`, `projectIds=kick-pose-v2` | 200, one field: a signed address |
| 17:46 | `PUT` of the 151 MB zip to that address | 200 |
| 17:46 | `GET /3d-sports/kick-pose-v2/models` | listed as `3d-sports/kick-pose-v3-start`, with an empty `train` and no metrics |
| 17:47 to 18:05 | hosted inference on one training picture, repeated | 404 "Requested Roboflow resource not found" every time, up to 19 minutes after the upload |
| 18:06 | `POST /3d-sports/kick-pose-v2/1/v2/trainings` with `checkpoint=3d-sports/kick-pose-v3-start`, otherwise v2's request | 400 `Model "kick-pose-v3-start" is not trained. Please train the model first.` |

- **The planned check of hosted against local joints did not pass before the training request.** It could not run at all: there was no hosted answer to compare.
- For comparison, the app run's model was listed at 17:53:18 and answered at about 17:55.
- No other id was tried: the 400 names our model, so the id was found.
- `kick-pose-v3-start` is left in the workspace. It is unusable, and Roboflow gives no reason.

## What the documentation says

Page: https://docs.roboflow.com/models/model-weights/upload-custom-weights

- `rfdetr-keypoint-preview` is in its list of uploadable types.
- Uploads tied to a version are called "Ideal for using model as checkpoint for training other models". Nothing similar is said of uploads to the workspace, which is what we made.
- The page, as we read it, does not describe processing time, failed conversions, or the background class.

