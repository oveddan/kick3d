# Roboflow keypoint training: gaps found (2026-12-22)

From public docs, the rf-detr source (commit `a5aad10`) and our own upload on 2026-12-18. Nothing was tested on the platform
for this note. Links in `research.md`.

## Missing

1. **No "ignore this joint".** v=0 skips the position loss but still trains findable and visible toward "no". We need a state
   meaning "it is there, I cannot say where", with no loss at all. Annotate offers Visible, Occluded and Deleted only.
2. **No per-keypoint or per-label weight.** The loss coefficients are one value for all joints, and a label cannot carry its
   own uncertainty (we have one from the multi-camera fit).
3. **OKS sigmas do not shape training**, only scoring.

## Undocumented (could not confirm)

4. Whether hosted training runs the same loss and defaults as the open-source package.
5. How Visible / Occluded / Deleted map to v on export and import, and whether v=0 points are zeroed.
6. Which augmentations move keypoints correctly (rotation, shear, flip), and how motion blur is centred relative to the label.
   Its shortest length, 10 px, is long for a player about 100 px tall.
7. Training time and credits for a keypoint model (only the general rate, 1 credit per 30 GPU minutes).
8. Which pretrained keypoint weights carry over to a custom skeleton. The code tiles or cuts per-joint embeddings by index,
   so joint order may matter; matching by name, or a superset of COCO-17 plus toes, is not described.
9. Choosing OKS sigmas on the platform, and per-joint test results there.
10. A maximum number of keypoints.

## Friction we hit (2026-12-18, journal)

11. Per-image SDK upload of COCO keypoints lost joint names (became `kp_0`...) and skeleton edges; only zip import kept them.
12. Zip import did not bring the left/right pairs, so flipped pictures would be mislabelled unless set by hand.

## Limits to note

13. The platform offers the keypoint preview at X Large only, and it is a preview that may change.

## Starting weights for a keypoint fine-tune (2026-12-23)

14. **For the RF-DETR Preview keypoint model we found no direct way to start a hosted training with a custom skeleton from the stock COCO pose model. Uploading the weights ourselves works.**
    - API: naming the stock pose model as `checkpoint` gives a 403, because it belongs to another workspace.
    - App: "Train from Public Checkpoint" is greyed out ("No public checkpoints available for this model type"). The app's
      RF-DETR Pose card has the same three checkpoint options, with public and previous checkpoints greyed out.
    - We did not find in the docs whether "COCO pretrained weights" means pose weights or detection weights for this model.
    - What the curves show: the same pictures, started through the API and from the app, both sit under 0.5% keypoint mAP50 for
      the first 7 epochs. The open-source package on a laptop, from the pose weights, was at 87% by epoch 3. So the hosted Preview
      runs behave as if they did not start with pose knowledge. We have not seen which weights they load.
    - **It depends on the skeleton.** The same pictures with plain COCO-17 joints and no checkpoint named reached 19.6% at
      epoch 1 and 76.7% at epoch 5. With our 20-joint skeleton the default stayed under 0.5% (one run with COCO-17, two with 20 joints).
    - What fixed it for 20 joints: uploading the stock pose weights ourselves and naming that upload as `checkpoint`. 10.3% at
      epoch 1, 70.1% at epoch 5, and on an unseen angle the errors fell to the stock model's level.
    - What would help: a warning when a custom skeleton loses the pose weights, and a public checkpoint id for this model.
    - RF-DETR Pose, trained from the app on the same pictures, reached 89% by epoch 5. That run then failed at export
      (`ONNX verification failed for sigmas: max abs difference 0.0107421875 > 0.001`), so there was no model to use.
      The same error stopped a run started through the API with the Medium head (1.75) and an identical repeat of the first
      (0.0043). All three used our 20-joint skeleton.
      With plain COCO-17 joints the same request (Small, Medium) finished and gave a working model. So the custom skeleton
      looks like the cause; one run.
15. **Uploading our own keypoint weights fails without saying why (2026-12-23).** The docs list `rfdetr-keypoint-preview` as
    uploadable. Four uploads were accepted (200) and never became usable. The fifth worked.
    - Cause: the file must keep an empty background class before the person (`num_keypoints_per_class` `[0, 20]`, not `[20]`). The
      open-source `rfdetr` package writes `[20]` by itself for our one-class dataset, and we did not find the rule in the docs.
    - Uploaded to a version, the only message is `max() iterable argument is empty`.
    - Uploaded to the workspace, there is no message at all: the model is listed, inference answers 404, and using it as a
      `checkpoint` gives a 400, "is not trained".
    - What would help: check the class layout at upload and name the problem, and show failed workspace uploads as failed.
16. **RF-DETR Pose, the recommended keypoint model, can be started through the API, but its model type names are not in the API spec
    (2026-12-23).** We found `rfdetr-keypoint-two-stage` and `rfpose-*` only in the error list for a wrong model type.
