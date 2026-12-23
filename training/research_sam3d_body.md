# SAM 3D Body: how training treats missing or uncertain joints

Researched 2026-12-22. Paper: arXiv 2602.15989 (v1). Source text was read through a page reader that summarizes, so check exact wording before quoting it. The CVPR supplement returned HTTP 403 and was not read.

Links: [P] [paper](https://arxiv.org/html/2602.15989), [R] [repo](https://github.com/facebookresearch/sam-3d-body), [S] [prompt sampler](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/decoders/keypoint_prompt_sampler.py), [E] [estimator](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/sam_3d_body_estimator.py)

| Question | Answer | Status (documented / inferred / not confirmed) | Source link |
|---|---|---|---|
| 1. Training code public? | No. The repo offers inference code, model, data annotations and data preparation scripts. No loss or training loop was found in the files read. An open issue asking for training code has no maintainer answer. | documented (README); absence based on files read | [R], [issue 126](https://github.com/facebookresearch/sam-3d-body/issues/126) |
| 2. Losses | Weighted sum of tasks: L1 on 2D and 3D joints, L2 on MHR pose and shape, joint limit penalty, hand box L1 and GIoU. The user-prompted joint gets extra weight. Hand joints are weighted by whether annotations exist. Weight values are not given. | documented | [P] |
| 2. Per-joint weight | The keypoint L1 has a "learnable per-joint uncertainty" that modulates the loss. No equation. Unknown whether it is predicted per image or one learned value per joint. | documented that it exists; form not confirmed | [P] |
| 2. Unlabelled or invisible joints in the loss | The paper does not say they are masked out. Likely they are, since the sampler skips joints whose last label column is below 0.5 (`mask_1 = gt[:, :, -1] < 0.5`), but that line is prompt sampling, not the loss. | inferred for the loss | [S] |
| 3. Label sources | Manual 2D correction, then a detector for 595 dense keypoints, then MHR mesh fitting (single-view, or multi-view with triangulation), repeated twice. Plus studio and synthetic 3D data. A vision-language model picks hard images to annotate. | documented | [P] |
| 3. Occluded, blurred, truncated | Annotators give each joint a visibility label. Heavy occlusion (about 50%), motion blur or anything preventing accurate placement means "not visible". Truncation rule and how the label enters any loss are not stated. | documented; use in losses not confirmed | [P] |
| 3. Quality filtering | Multi-view fitting uses robust losses, RANSAC and smoothing. Single-view fitting is regularized toward the model's first guess and a pose prior; no dropping rule is described. The data packing script filters no joints or people on `mhr_valid` or score. | documented | [P], [packing script](https://github.com/facebookresearch/sam-3d-body/blob/main/data/scripts/create_webdataset.py) |
| 4. Prompts in training | Simulated clicks over several rounds. One joint per sample per round, usually the worst predicted one. Labels: joint index (correct point here), -1 (your prediction there is wrong), -2 (dummy, 10% by default). Joints without ground truth are never chosen. | documented | [S], [P] |
| 4. Partial prompts at inference | The model takes any sparse set of points, each with a joint label. The public estimator accepts no keypoints from the caller (boxes and masks only). In "full" mode it prompts itself with wrists and elbows. | documented | [E], [model](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/meta_arch/sam3d_body.py) |
| 5. Per-joint confidence in output? | None. Keys include `pred_keypoints_2d`, `pred_keypoints_3d`, `pred_vertices`, MHR parameters, `bbox`, `mask`. No confidence, visibility or uncertainty. Hand box logits exist inside the model, not per joint. | documented | [E], [MHR head](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/heads/mhr_head.py) |

## 6. Comparison

Line numbers were not confirmed; each entry shows the line itself.

- **HMR 2.0 / 4D-Humans** ([losses.py](https://github.com/shubham-goel/4D-Humans/blob/main/hmr2/models/losses.py), `Keypoint2DLoss`): takes `conf = gt_keypoints_2d[:, :, -1]` and multiplies each joint's error by it. Confidence 0 means no penalty; partial confidence means partial penalty.
- **CameraHMR** ([losses.py](https://github.com/pixelite1201/CameraHMR/blob/master/core/losses.py), `Keypoint2DLoss`): same rule, `loss = (conf * self.loss_fn(...)).sum(dim=(1,2))`.
## What this means for an "ignore this joint" option

- The common mesh-recovery answer is a per-joint weight on the target: set it to 0 and the joint is not graded. This is separate from claiming the joint is absent.
- SAM 3D Body is not a template for a detector here. It outputs a position for every joint from a body model and has no "findable" score, so it never has to decide between "absent" and "unsure". Its annotators do record "not visible", but its effect on training is unpublished.
- For RF-DETR keypoint, an ignore state would need to zero both the position loss and the findability loss for that joint (and any matching cost that uses them). This is an inference from how our model was described to behave; check it in its loss code.
