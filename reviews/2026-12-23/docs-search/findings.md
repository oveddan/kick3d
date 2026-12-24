# What the public docs say about hosted RF-DETR keypoint training

All pages were read on 2026-12-23. Nothing was signed into and no API key was used.

**Quoting:** Roboflow's docs, blog, issues and forum are paraphrased here, apart from one short quote, because of copyright limits on copying web pages. Open the link to see the exact wording. Code lines are copied from `roboflow/rf-detr` (Apache 2.0) at commit `b548279`.

Two names to keep apart: **RF-DETR Keypoint Preview** (`rfdetr-keypoint-preview`, the model we train) and **RF-DETR Pose**, a newer two-stage model (detector plus keypoint head). Statements about one do not carry to the other.

Links used more than once:

- [T] trainings API spec: https://docs.roboflow.com/assets/models/.gitbook/assets/trainings.yaml
- [P] platform API spec: https://docs.roboflow.com/assets/reference/.gitbook/assets/platform-api.yaml
- [TM] Train a Model: https://docs.roboflow.com/models/train/train-a-model
- [B] fine-tuning blog (dated June 26, 2026): https://roboflow.com/blog/train-rf-detr-keypoint
- [R] repo base: https://github.com/roboflow/rf-detr/blob/b54827925cab8448474aa892536ec29818b0e2f9/

## 1. What a hosted run starts from when no `checkpoint` is sent

**Answer:** the docs say it starts from the default public checkpoint. They do not say which file that is for `rfdetr-keypoint-preview` (COCO pose, COCO detection or backbone only).

- [T] and [P], field `checkpoint` of the start-training request: "Leave it out to start from the default public checkpoint."
- [P], field `fromScratch` (on the model object of a dataset version): boolean, true when no checkpoint was the starting point of training. That one-line description is the whole definition.
- [TM], section "Checkpoints": the app's "Public checkpoint" is the default and is trained on COCO. The section is framed around object detection.
- https://docs.roboflow.com/models/supported-models/rf-detr : the Keypoint Preview model that you run for inference is pretrained on COCO person keypoints. It does not say that this is the training default.
- [B]: in the app you can start this architecture from COCO pre-trained weights or from a checkpoint you trained earlier. It does not say what the API does.

**Not found:** an explicit statement of the default weights for keypoint training, or how `fromScratch: true` fits with a default public checkpoint.

## 2. Choosing a checkpoint

**Answer:** the API accepts a public model ID or one from your own workspace; another workspace's private checkpoint has to be started in the app. The docs do not say whether the stock pose model is public or private.

- [T]: a private checkpoint from another workspace returns 403 (`checkpoint_access_denied`); an unknown checkpoint, or one without saved weights, returns 400. With an OAuth token a private checkpoint also needs the Get Weights permission.
- [TM]: a previous checkpoint of your own model is offered for object detection, instance segmentation and keypoint detection. A Universe project as the source is offered for object detection only. Random initialization is also listed.
- https://docs.roboflow.com/models/train/roboflow-universe-checkpoints : a Universe checkpoint has to be starred in Universe and is chosen in the app.
- https://docs.roboflow.com/models/pretrained-aliases : the stock model has the alias `rfdetr-keypoint-preview`, and its test link points to `universe.roboflow.com/microsoft/coco-pose-detection/17`. An alias can be used wherever a model ID is accepted (this is said about running models).
- The Universe page itself refused the fetch (HTTP 403), so its visibility was not checked.

**Not found:** a list of public checkpoint IDs for training, or whether the alias `rfdetr-keypoint-preview` is accepted as `checkpoint`.

## 3. Custom skeletons

**Answer:** in the open-source package, per-joint weights are matched by position in the list, not by name: the rows are repeated or cut to the new count. The hosted docs do not say what happens.

Starting weights (`RFDETRKeypointPreviewConfig`), [R]`src/rfdetr/config.py#L988-L1000`:

```python
num_keypoints_per_class: list[int] = [17]
pretrain_weights: PathLikeStr | None = "rf-detr-keypoint-preview-xlarge.pth"
```

`reinitialize_keypoint_head` resizes the per-joint parameters, [R]`src/rfdetr/models/lwdetr.py#L404-L417`:

```python
decoder.keypoint_pos_embed = _resize_parameter_rows(keypoint_pos_embed, total_keypoints)
...
initializer.queries = _resize_parameter_rows(queries, total_keypoints)
```

The resize itself, [R]`src/rfdetr/models/lwdetr.py#L142-L143`:

```python
repeats = [int(math.ceil(num_rows / current_rows)), *([1] * (parameter.dim() - 1))]
new_data = parameter.detach().repeat(*repeats)[:num_rows]
```

- Loading first resizes the model to the checkpoint's schema, loads, then resizes back ([R]`src/rfdetr/models/weights.py#L974-L1017`).
- Read from that code (an inference, not a documented statement): going from 17 joints to 20 keeps rows 0 to 16 and fills rows 17 to 19 with copies of rows 0 to 2 (nose and eyes in COCO order). A reordered 17-joint list would inherit the wrong joint's row.
- At the start of fine-tuning the uncertainty (precision) output rows are also reset; location, visibility, findability and class outputs are kept ([R]`src/rfdetr/models/lwdetr.py#L419-L436`, called from `src/rfdetr/training/module_model.py#L158-L162`).
- [B]: fine-tuning starts from the same Preview checkpoint and replaces the 17-keypoint person head setup with your own counts and class names.
- https://roboflow.com/blog/launch-rf-detr-keypoint-in-roboflow : your skeleton does not need to match COCO.

## 4. Metrics during hosted training

**Answer:** yes. For keypoint training the trainings API says mAP is scored on keypoints (OKS), not boxes, and it can return it per epoch. PCK and per-joint scores are not mentioned.

- [T], fields `map50` and `map5095`: on a keypoint detection training both are scored on keypoint positions with OKS.
- [T], Get a Training with `includeEpochs=true`: per-epoch mAP, precision, recall, F1, validation loss, and `nativeMetrics`, whose listed keys include `loss_keypoints_nll`. A metric the run did not record is absent.
- https://docs.roboflow.com/models/evaluate/training-results : live graphs appear on the dataset version page while training; afterwards under Models, the training, section "Training Graphs".
- https://docs.roboflow.com/models/evaluate/model-metrics : the task table lists only mAP@50 as the training metric for keypoint detection, and mAP@50, precision, recall and F1 with OKS for the test set.
- [B]: live charts track keypoint mAP, precision, recall and several losses.
- **Check our own notes:** `kick_pose_v2/README.md` calls its mAP50 89.6% and mAP50-95 40.9% "box scores". If they came from a training's metrics, [T] says they are keypoint scores.
- **Not found:** downloadable text logs for a hosted run.

## 5. Recommended fine-tuning settings

**Answer:** there are examples, not a recommendation for small datasets. No minimum picture count for keypoints was found, and nothing says a few hundred is too few.

| source | epochs | learning rate | note |
|---|---|---|---|
| quick start, [R]`docs/learn/train/index.md#L84-L90` | 50 | 1e-5 | `batch_size="auto"` |
| custom-skeleton example, [R]`docs/learn/train/index.md#L128-L143` | 50 | 2e-5 (encoder too) | batch 8 x 2, `use_ema=False` |
| [B] | 50 | 1e-4 (encoder too) | batch 2 x 2, Colab T4, 576 px |

- [R]`docs/learn/train/augmentations.md#L89`: under 500 images, use `AUG_CONSERVATIVE` (flip and mild brightness/contrast). This is general, not keypoint-specific.
- [R]`docs/learn/train/training-parameters.md#L220`: keypoint models skip the first 10 epochs when picking the best checkpoint and counting patience. Line 278 there warns that the untouched starting weights can score artificially high.
- [R]`docs/learn/train/index.md#L14`: early stopping is off unless `early_stopping=True` (open-source package). Patience default 10.
- [R]`docs/learn/train/training-parameters.md#L391-L393`: with no flip pairs on a keypoint dataset, horizontal flips are switched off.
- [B]: training loss falling while validation keypoint mAP stalls indicates overfitting.
- [B]: the hosted platform handles hyperparameters itself.
- [T]: epochs 1 to 300, default depends on the model type.
- **Not found:** hosted keypoint defaults (epochs, learning rate, augmentation, early stopping).

## 6. Reports from others

**Answer:** no report was found of a keypoint fine-tune worse than the pretrained model, of points collapsing toward the body centre, or of `fromScratch` confusion. One related bug is worth knowing.

- https://github.com/roboflow/rf-detr/issues/1742 : fine-tuning with an explicit schema such as `[17]` started the person class from the checkpoint's background row, and the model predicted only background. Fixed by https://github.com/roboflow/rf-detr/pull/1744, listed in the 1.13.0 changelog (2026-12-04). It concerns the class rows, not joint placement. Which package version hosted training runs is not stated.
- https://github.com/roboflow/rf-detr/issues/1452 : a maintainer answered that OKS sigmas are used only for scoring; the model learns its own spread.
- https://github.com/roboflow/rf-detr/issues/1656 : a maintainer answered that the preview model was trained on COCO only.
- Searched: the repo's issues (Discussions are switched off) and the forum's public search for several keypoint, checkpoint and `fromScratch` terms. Forum search can miss posts.

## Still needs a person at Roboflow to answer

1. Which weights did our two API runs start from when no `checkpoint` was sent: COCO pose, COCO detection, or backbone only?
2. Why do those models report `fromScratch: true` if the default is a public checkpoint?
3. Which `checkpoint` ID starts from the stock COCO pose weights through the API? Is `rfdetr-keypoint-preview` accepted, and is it the same as the default?
4. Is the 403 on `microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1` intended?
5. Does hosted training carry per-joint weights the way the open-source code does, and does it include the class-row fix (1.13.0 or later)?
6. What settings does hosted keypoint training use (learning rate, augmentation, early stopping, best-checkpoint choice)?
7. How many pictures do they advise for a 20-joint person skeleton?
