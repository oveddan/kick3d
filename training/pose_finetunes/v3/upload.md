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

Run from the project folder. `KP=training/pose_finetunes/local/.venv/bin/python`, `PY=training/exp_unlabelled/.venv/bin/python`. The key helper must allow `GET /{workspace}/{project}/{version}/uploadModel`.

1. Build the file: `$KP -B training/pose_finetunes/v3/schema_check.py`. It loads the stock weights with `num_keypoints_per_class=[0, 20]` and `num_classes=1`, sets the class name `player`, and calls rfdetr's `export_for_roboflow`. It then scores the result on the laptop.
2. Pack it: `$KP -B training/pose_finetunes/v3/layout.py pack`. This is the SDK's own packing (`rfdetr-keypoint-preview`).
3. Make an identical dataset version, check it, upload: `$PY -B training/pose_finetunes/v3/layout.py upload`. The script is fixed to version 4 and refuses to run twice.
   - `GET /3d-sports/kick-pose-v2/4/uploadModel?modelType=rfdetr-keypoint-preview` answers 200 with a signed address.
   - `PUT` the zip there: 200. No key is sent.
4. Wait: `$PY -B training/pose_finetunes/v3/layout.py watch 15`.
5. Compare: `$PY -B training/pose_finetunes/v3/hosted_check.py 3 <model id> local_check_v4.json`.
6. Train from it: `$PY -B training/pose_finetunes/v3/start.py`. It sends v2's request plus `checkpoint`. One training only.

The failed ones: `bundle.py` and `upload.py` (first), `version2.py`, `ab.py a`, `ab.py b`.

The first failed upload, step by step: `upload_failed.md`.

## What the documentation says

Page: https://docs.roboflow.com/models/model-weights/upload-custom-weights

- `rfdetr-keypoint-preview` is in its list of uploadable types.
- Uploads tied to a version are called "Ideal for using model as checkpoint for training other models". Nothing similar is said of uploads to the workspace, which is what we made.
- The page, as we read it, does not describe processing time, failed conversions, or the background class.

## A custom start: choosing what each joint begins as (2026-12-24)

**It works, twice, with fewer or more joints than COCO's 17.** The weights hold one row per joint in only three tensors. Everything else is shared by all joints and is left alone.

| Tensor | Shape |
|---|---|
| `transformer.decoder.keypoint_pos_embed` | joints x 256 |
| `transformer.keypoint_query_initializer.queries` | joints x 256 |
| `transformer.keypoint_query_initializer_enc.queries` | joints x 256 |

Left to itself, the `rfdetr` package fills the rows by position: with 20 joints, the last three become copies of the first three (nose, left eye, right eye). So neck and toes started on the face.

Steps, for `training/pose_finetunes/v8` (15 joints); `training/pose_finetunes/v9` (19 joints) is the same with its own folder and `rf.py G`:

1. `$PY -B training/pose_finetunes/v8/build.py`: the labels with the wanted joints.
2. `$KP -B training/pose_finetunes/v8/start.py pack`: loads the stock weights with `num_keypoints_per_class=[0, 15]`, then writes the three tensors row by row, by joint NAME. Each toe gets its ankle's row. It checks nothing else differs from stock, and packs the file as the SDK does.
3. `$PY -B training/pose_finetunes/v6/rf.py F upload`, `generate`, `verify`: version 1, to train on.
4. `$PY -B training/pose_finetunes/v8/start.py upload`: an identical version 2, and the weights uploaded to it.
5. `$PY -B training/pose_finetunes/v8/start.py check`: waits until the model answers, then compares. Training is refused if this fails.
6. `$PY -B training/pose_finetunes/v6/rf.py F train`: names `3d-sports/kick-pose-v8-2-rfdetr-keypoint-preview-t1` as `checkpoint`.

| Check on 5 training pictures, median % of his height | 15 joints | 19 joints |
|---|---|---|
| Hosted against the laptop | 0.14 (n=75) | 0.12 (n=95) |
| COCO joints against the unchanged stock model | 0.60 (n=65) | 0.16 (n=85) |
| Toe against its own ankle | 0.0 (n=10) | 0.0 (n=10) |

- Both models answered 2 to 3 minutes after the upload.
- Taking the face joints out moves the other joints a little (worst 17%), because the joints look at each other inside the model.

## How a blank joint (v = 0) is treated

- **Roboflow's export** keeps it as `0, 0, 0`. Checked on `kick-pose-v9` version 1: all 617 blanks in the training split. None was moved or filled.
- **The open-source loss** (`compute_l1_keypoint_loss`) leaves blanks out of the position loss, so they are not pulled to a corner. But they still count in the two yes/no losses: the model is taught that this joint cannot be found and is not visible. So a blank is not neutral.
- We have not seen the code Roboflow's own trainer runs. This is the open-source package's.
