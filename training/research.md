# Research for issue #40 (2026-12-22)

Web pages were read on this date. "Source" means read in the rf-detr code at commit `a5aad10` (version 1.13.2); "snippet"
means only a search-result summary was seen, so check the page before relying on it.

## 1. Visibility flags and what the loss does with them

- COCO: v=0 not labelled, v=1 labelled but hidden, v=2 labelled and seen. The OKS score averages over v>0 only, and each
  joint has its own tolerance sigma (ankle .089, hip .107, wrist .062, shoulder .079; no toes in COCO-17).
  [COCO keypoint evaluation](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm)
- RF-DETR, source (`src/rfdetr/models/heads/keypoints.py`, `compute_l1_keypoint_loss`):

  | loss term | joints it covers | v=1 against v=2 |
  |---|---|---|
  | position (L1, area-scaled) | v>0 | the same weight |
  | position uncertainty (Gaussian NLL, predicted 2x2 covariance) | v>0 | the same weight |
  | "findable" (yes/no) | **every joint in the schema** | target 1 for v>0, **0 for v=0** |
  | "visible" (yes/no) | **every joint in the schema** | target 1 only for v=2 |

  So v=0 is **not "ignore this"**. The position is not graded, but the model is taught that the joint cannot be found
  there. For a blurred boot that is plainly in the picture, this is the wrong lesson. There is no per-joint ignore flag.
- The four coefficients (`keypoint_l1_loss_coef`, `..findable..`, `..visible..`, `..nll..`) are one number each for all joints.
  [Training parameters](https://github.com/roboflow/rf-detr/blob/develop/docs/learn/train/training-parameters.md)
- `keypoint_oks_sigmas` is used for evaluation (source: not referenced by the loss). The inferred default for a custom
  skeleton is 0.1 for every joint in the schema helper (docs).
- Whether Roboflow's hosted training runs this same code and these defaults: **not confirmed**. Everything above about v=0
  is read from the open-source code; for hosted training it is an assumption.
- Ultralytics, for comparison, lets sigmas weight the training loss (snippet:
  [Ultralytics academy](https://academy.ultralytics.com/courses/beyond-detection/custom-keypoints-and-oks)).

## 2. Uncertainty-aware losses

- RF-DETR already predicts a covariance per keypoint and fits it by likelihood, so it can learn that a blurred boot is
  uncertain along the streak. It learns this from the spread of its errors; a label cannot say "this one is uncertain".
  [Keypoint launch post](https://roboflow.com/blog/launch-rf-detr-keypoint-in-roboflow),
  [keypoint docs](https://rfdetr.roboflow.com/latest/learn/run/keypoints/)
- Residual log-likelihood estimation (RLE) is the best-known likelihood loss for keypoint regression:
  [Li et al., ICCV 2021](https://arxiv.org/abs/2107.11291).

## 3. Blur augmentation and synthetic blur

- Blurred pictures are often made by averaging consecutive frames of fast video; it looks right only if the source rate is
  high, otherwise it ghosts (snippet: [face deblurring](https://arxiv.org/pdf/2112.07599), GoPro-style datasets).
- [Human from Blur](https://arxiv.org/abs/2303.17209) (ICCV 2023) built blurred pose data from high-rate sequences; per a
  search summary, sub-frame labels came from running a pose model on the sharp sub-frames. Its PDF could not be parsed.
- A pitching study simulated motion blur and reports better pose results under blur; the abstract's figures are losses, not
  a standard pose metric ([2309.01010](https://arxiv.org/abs/2309.01010)).
- [PoseBench](https://arxiv.org/html/2406.14367v1) (snippet): motion blur is among the most damaging corruptions, and
  blur/noise augmentation recovered only about 1 point of it (59.50 to 60.16 mAP).
- **Not found:** a study saying which instant of the exposure a blurred joint should be labelled at. Taking the middle is
  our convention, not an established rule.

## 4. Roboflow and RF-DETR

| question | finding | status |
|---|---|---|
| format | COCO keypoint JSON, `train/`, `valid/`, `test/` each with `_annotations.coco.json`; bbox required. The open-source package also reads YOLO pose | documented ([dataset formats](https://github.com/roboflow/rf-detr/blob/develop/docs/learn/train/dataset-formats.md), [blog](https://roboflow.com/blog/train-rf-detr-keypoint)) |
| custom skeleton (ankles and toes) | any number of points and names; need not match COCO | documented ([launch](https://roboflow.com/blog/launch-rf-detr-keypoint-in-roboflow), [skeleton editor](https://docs.roboflow.com/annotate/edit-keypoint-skeletons)). No maximum stated |
| occluded / deleted points | the annotation tool has Visible, Occluded and Deleted (meaning not in the picture) | documented ([annotate keypoints](https://docs.roboflow.com/annotate/annotate-keypoints)). "In the picture but unknown" has no state; how each state exports is **not documented** |
| left/right pairs | "Symmetries" tab in the skeleton editor; `keypoint_flip_pairs` in code (inferred from left_/right_ names; empty means flips are switched off) | documented. Our zip import on 2026-12-18 did not carry the pairs (journal) |
| per-keypoint weights | none | source |
| platform architecture | "RF-DETR Keypoint Preview", currently X Large only, 576 px; a preview, weights and API may change | documented ([blog](https://roboflow.com/blog/train-rf-detr-keypoint), docs) |
| open-source fine-tune | `RFDETRKeypointPreview().train(dataset_dir=...)`; blog uses 50 epochs, batch 2 x 2 accumulation, lr 1e-4, a Colab T4 (the docs suggest 1e-5); best checkpoint skips the first 10 epochs | documented; code Apache 2.0 |
| what carries over to a new skeleton | the keypoint rows are rebuilt for the new schema; per-joint embeddings are tiled or cut **by index**, not matched by name | source (`lwdetr.py`, `reinitialize_keypoint_head`). Effect on accuracy not known |
| blur augmentation on the platform | Motion Blur exists (length 10-1000 px, default 100) | documented ([motion blur](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation/augmentation-types/motion-blur-augmentation), snippet). Whether rotation etc. move keypoints correctly is **not documented** |
| training cost | 1 credit = 30 minutes of GPU training | documented ([credits](https://roboflow.com/credits)). No keypoint-specific rate and no run-time estimate found |

## 5. How much data

No source gives a minimum, and none studies broadcast football. What was found:

| study | fine-tuning data | result |
|---|---|---|
| [Trampoline poses, ViTPose-S](https://arxiv.org/html/2604.01322v2) | 3,624 synthetic (+5,000 COCO) | AP 50.5 to 59.3 |
| same | 10,000 real sports pictures (+5,000 COCO) | to 64.1 |
| same | both | to 68.4 |
| [OpenPose + sports set](https://openaccess.thecvf.com/content/WACV2022W/CV4WS/papers/Kitamura_Refining_OpenPose_With_a_New_Sports_Dataset_for_Robust_2D_WACVW_2022_paper.pdf) (snippet) | size not seen | AP75 on extreme poses .19 to .46 |
| [BRACE breakdancing](https://arxiv.org/pdf/2207.10120) (snippet) | about 26,000 hand-labelled skeletons | large gain over COCO-only HRNet |
| [DeepLabCut primer](https://arxiv.org/pdf/2009.00564) (snippet) | 10-500 pictures | works for one lab setup: not evidence for new matches |

Reading: gains on rare poses are real, and were shown with thousands of varied pictures, mixed with COCO so ordinary poses
are not forgotten. We have about 280 usable pictures of two kicks, many of them near-copies. Expect a fine-tune on them to
fit those two kicks and prove little about a third.
