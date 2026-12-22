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
