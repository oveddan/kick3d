# Uploading our own pose weights to Roboflow

**Four uploads were accepted and none became a usable model. Neither the upload route nor the class list was the fix. The two uploads tied to a version ended "failed" with `max() iterable argument is empty`. No training was started from any of them.**

## Which change mattered? Neither (2026-12-23, same weights in all four)

| Route | Class list | Model | Training record | Hosted inference |
|---|---|---|---|---|
| Workspace | with `background_class83422` | `kick-pose-v3-start` | none | 404 |
| Workspace | `player` only | `kick-pose-v3-start-b` | none | 404 |
| Version (3) | with `background_class83422` | `kick-pose-v2-3-rfdetr-keypoint-preview-t1` | `external-upload`, failed after 2.8 minutes | 404 |
| Version (2) | `player` only | `kick-pose-v2-2-rfdetr-keypoint-preview-t1` | `external-upload`, failed after 3.5 minutes | 404 |

- Last checked 20:46, two and a half hours or more after every upload. A network cut on the laptop stopped the checks in between.
- The failure text is the same for both versions: `max() iterable argument is empty`.
- **Uploading to a version is better for one reason: it gives a record with a reason.** The workspace route shows the model in the list and never says that anything went wrong.
- Versions 2 and 3 were checked to be identical to version 1: pictures, split, joint order, positions, flags. Version 1's models are untouched.
- As a checkpoint: only the first model was tried, and refused (400, "is not trained"). A failed one was not tried.

## What may be behind the error (not proven)

- The file matches what the SDK packs for our own trained checkpoint: 736 tensors, same names and shapes, same settings. Only the class list differed, and that is now ruled out.
- The stock weights keep an empty background slot before the person (0 and 17 joints). Ours, made by the package from our dataset, has one slot (20 joints). A converter that skips the first slot would be left with an empty list, which would give this message. **This is a guess**: the open-source package did not give this error when we built and ran it with an empty list.
- A file in the stock layout (0 and 20 joints) is ready in `work/upload_bg/`. On this laptop it gives 6.4% joint error on the 31 Pulisic front pictures (n = 324), against 6.9% for ours. Not uploaded; that needs a decision.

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
- Processing time and failed conversions are not described.

## What the SDK accepts (roboflow 1.7.5, read from its source)

- `rfdetr-keypoint-preview` is in its list of upload types, and counts as a pose model for a keypoint project.
- File: a checkpoint with `model` (weights) and `args` (settings and class names). It is zipped as `weights.pt` and `class_names.txt`; the SDK adds the line `background_class83422` first.
- Two routes. `workspace.deploy_model` makes a named model attached to a project, not to a version, so v2's model is not touched and no new version is needed. `version.deploy` puts the model on a version; the SDK has an error for versions that already have a trained one. We used the first.

## The file

- The stock pose weights in our 20-joint skeleton, not trained: the "E0" model of `kick_pose_local`.
- Made with rfdetr's own `export_for_roboflow`. 736 tensors, zip 151 MB. No folder of this machine is in it.
- Checked on this laptop: saved, loaded again, and scored on the 31 Pulisic front pictures. Joint error 6.9% of his height (n = 324), ankles 8.8% (n = 14), reach 0.97 (n = 76): the same as E0.

## To repeat

    kick_pose_local/.venv/bin/python -B kick_pose_v3/bundle.py       # build and check the file
    export KICK3D_KEYHELPER=http://127.0.0.1:8798
    kick_pose_local/.venv/bin/python -B kick_pose_v3/upload.py       # one upload; stops at the first error
    training/exp_unlabelled/.venv/bin/python -B kick_pose_v3/hosted_check.py 10    # hosted against local, retried for 10 minutes

Local answers on 5 training pictures are stored in `work/local_check.json`, for the comparison with the hosted model.

The other three uploads: `version2.py generate`, `version2.py upload`, `ab.py a`, `ab.py b`. States over time: `ab.py watch`. The local checks: `schema_check.py`.
