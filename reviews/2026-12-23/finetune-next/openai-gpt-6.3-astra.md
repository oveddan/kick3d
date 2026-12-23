## Bottom line

I would **separate the demo from the RF-DETR research**. You already have a model that localises every evaluated ankle within your tolerance, modulo left/right naming. That is a substantially stronger starting point for reconstruction than either fine-tune.

The identical 0.69 contraction is suspicious. I would investigate a systematic training or coordinate problem before paying for more annotations.

## 1. Likely causes, ranked

| Rank | Hypothesis | Cheapest check |
|---|---|---|
| 1 | Missing pretrained pose weights, or reinitialised keypoint head, followed by undertraining | Run 3; ideally evaluate the initial checkpoint before any optimiser updates. |
| 2 | Coordinate transformation or evaluation bug | Overlay raw predictions, training targets and hand labels on original images. Check resize, padding, box-relative versus image-relative coordinates and inverse transforms. |
| 3 | Too few effective optimisation steps | Obtain batch size, optimiser-step count and training keypoint-loss curves. Evaluate on training pictures. |
| 4 | Systematically biased projected labels | Measure the same hip-relative contraction statistic on projected labels against hand labels. |
| 5 | Visibility or joint-index handling | Inspect exported annotations and actual decoded training targets, including missing joints, visibility values and flip mappings. |
| 6 | Keypoint loss underweighted relative to detection | Inspect individual loss magnitudes, gradients and training keypoint accuracy. |

The contraction resembles regression towards a mean pose when the model cannot confidently localise extremities. But an almost identical scale factor across runs also warrants checking for a deterministic transform.

**Fit predicted versus true hip-relative displacement separately for x and y**, by joint, image size and box aspect ratio. A consistent linear scaling suggests geometry; contraction concentrated on difficult joints suggests learning failure.

`fromScratch: true` is concerning, not conclusive. Neither training duration nor good box AP establishes whether pretrained pose weights loaded.

## 2. Run 3 and one additional experiment

Yes, run 3 is worthwhile.

My additional experiment would be **overfitting 20 pictures**, with verified labels, no augmentation, and evaluation on those same pictures. Train until convergence, not merely 50 epochs.

- Cannot fit them: investigate implementation, targets, loss and optimisation.
- Fits them but fails elsewhere: investigate generalisation, diversity and label quality.

I prefer this to teacher-generated COCO labels because it tests your actual skeleton and annotation pipeline.

## 3. Hosted versus local

Go local for debugging, assuming the open-source implementation supports your exact checkpoint and architecture. Keep hosted training for convenient production runs once understood.

My initial local settings—not validated RF-DETR-specific defaults—would be:

- Explicit pretrained pose checkpoint; log every missing or mismatched tensor.
- AdamW, backbone LR `1e-5`, head LR `1e-4`.
- Effective batch 8–16.
- 100–200 epochs, short warmup, validation-based checkpoint selection.
- Initially no augmentation; subsequently rotation, motion blur, scale and correctly remapped horizontal flips.
- Track ankle error, miss rate, contraction and left/right swaps every epoch.

Keep default loss weights initially. Change one variable at a time.

## 4. Is 400 pictures enough?

Enough for an informative experiment; not enough to confidently predict success. Seven clips are closer to seven independent examples than 400 independent poses.

Prioritise different players, viewpoints, kick types, inversion, blur, occlusion and contact phases. Hold out entire kick events, not merely camera angles.

Correct some **unflagged** examples too: teachers can agree and both be wrong. Independently hand-label the test set, including toes and heels. Stock COCO-17 has no toes, so evaluate those separately.

I would postpone substantial annotation expenditure until the overfit test passes.

## 5. Demo priorities

In order:

1. Integrate ViTPose+ huge into the reconstruction pipeline.
2. Resolve left/right using temporal continuity, multi-view reprojection and skeletal constraints. Preserve competing assignments where ambiguous.
3. Add SAM foot landmarks, rejecting geometrically inconsistent observations.
4. Validate reconstructed foot trajectories around contact, not just aggregate 2D metrics.
5. Run RF-DETR diagnostics in parallel.

Your best-naming result is an **oracle**, not yet an operational result. Closing that gap is probably the highest-return work available.

Frame RF-DETR as a subsequent **deployment/distillation project**: retain teacher accuracy while improving speed, cost and deployability, subject to checking teacher and output licensing. For the demo, optimise for convincing, accurate 3D reconstruction—not for which network produced the joints.

cost: $0.0504
tokens: 1112 in, 983 out