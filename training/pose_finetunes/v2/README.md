# kick-pose-v2: the same training as v1 with the joints in the stock model's order

**Putting the joints in the stock model's order did not fix it: v2 is still much worse than the stock model, and no better than v1.** Do not use it for poses.

## What changed from v1

One thing: the joint list. Places 0 to 16 are now the stock model's 17 joints in its own order, then neck, left toe, right toe.
The pictures (246), the split, the body labels, the settings and the scoring rules are v1's. The rules were written in `plan.md` before the upload.

Two side effects of that change:
- Our labels have no eyes or ears. Leaving them blank is not neutral: the open-source training code teaches the model that a blank joint cannot be found. So those four places hold the stock model's own confident points, in 22% to 56% of the training pictures. The nose place holds our head centre.
- Pictures were saved at JPEG quality 96, not 95. Roboflow shares labels between identical pictures.

## The run

`3d-sports/kick-pose-v2-1-rfdetr-keypoint-preview-t1`. One run, 50 epochs, 21.6 minutes, no restart. All labels came back from Roboflow as sent, in the right order.
Roboflow's keypoint scores on 21 validation pictures: mAP50 89.6%, mAP50-95 40.9% (v1: 95.8% and 56.9%). They score joints on near-copies of the training pictures, not on a new angle.
*Correction, 2026-12-23: this file first called these box scores. The API reference says they score keypoints.*

Errors below are the median, in % of his height in the picture. Lower is better.

## A. Pulisic, front angle, against a person's marks (12 pictures)

| points | n | v2: median / 90th / over 10% | v1 | stock |
|---|---|---|---|---|
| ankles, all | 24 | 29.6 / 41.0 / 24 | 24.5 / 51.4 / 22 | 4.0 / 72.4 / 10 |
| ankles, within 6 frames of contact | 6 | 33.2 / 51.9 / 6 | 32.6 / 53.9 / 6 | 25.5 / 87.4 / 4 |
| toes, all | 21 | 37.5 / 61.3 / 21 | 38.4 / 80.8 / 21 | has none |
| toes, within 6 frames of contact | 4 | 52.7 / 65.4 / 4 | 82.0 / 87.2 / 4 | has none |

Ankles: v2 is worse than stock (typical difference 12.8 points, 90% interval 6.0 to 26.6). Against v1 we cannot tell (2.9, interval -4.5 to 7.3).

## B. Pulisic, front angle, against our own fitted labels (31 pictures)

| joints | n | v2 | v1 | stock | v2 against v1 |
|---|---|---|---|---|---|
| arms | 186 | 17.4 | 13.1 | 5.0 | worse |
| hips | 62 | 10.9 | 7.1 | 7.0 | worse |
| knees | 62 | 17.0 | 14.9 | 12.4 | worse |
| ankles | 14 | 19.8 | 22.7 | 7.0 | cannot tell |

v2 is worse than stock on all four rows.

**Bunching:** how far wrists and ankles are from the hips, as a share of the labelled distance. 1.0 is right, less is bunched toward the middle. Same 31 pictures.

| points | n | v2 | v1 | stock |
|---|---|---|---|---|
| wrists and ankles | 76 | 0.69 | 0.69 | 0.97 |
| wrists only | 62 | 0.61 | 0.62 | 0.97 |
| ankles only | 14 | 0.96 | 1.06 | 1.01 |

## C. Lamine Yamal clip (30 crops, no labels)

Any person above 0.5: v2 28, v1 27, stock 27. The kicker above 0.5: v2 28, v1 27, stock 25. By eye in `fresh_clip.jpg`, v2's skeletons are narrow and often miss the limbs; stock's follow them better.

## Did the idea hold?

No, by the rule set beforehand: it needed ankles within 2 points of stock (they are 25.6 away) and bunching between 0.90 and 1.10 (it is 0.69). v2 also beat v1 on neither of the two fallback checks.
This is one run against one run, on 12 hand-marked pictures of one clip. It shows the order is not enough to explain v1. It does not show that order never matters. The small loss against v1 could be chance between runs, which we have not measured.

## Can training start from a named checkpoint?

Yes, by the documentation. The training call has an optional `checkpoint`: a public model ID or one from the workspace. Neither run sent it. The API reference says leaving it out starts "from the default public checkpoint", yet both models came back `fromScratch: true`, which it defines as "did not start from a checkpoint". Those two statements disagree, or the flag only means none was named. Not tested.
**Next run to try:** change only this, and name the stock pose model as the checkpoint.

## For the RF-DETR team

In two hosted runs of `rfdetr-keypoint-preview` (203 training pictures of two kicks, 50 epochs, default loss settings), the fine-tuned model placed limbs worse than the stock model on a held-out angle, with wrists at about 0.6 of their true distance from the hips. Using COCO-17 order with three extra joints did not change that. Both runs reported `fromScratch: true` with no checkpoint named. We did not see loss curves and do not know which weights the runs started from.
