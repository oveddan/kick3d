# kick-pose-v4: plan, written 2026-12-23 before the training

**Question:** does a hosted `rfdetr-keypoint-preview` training with no checkpoint start with pose knowledge when the skeleton is exactly COCO's 17 joints?
Every hosted default run so far had a custom skeleton (16 joints, then 20) and started near zero. So we cannot tell whether the default never brings the pose weights, or only loses them with a custom skeleton.

## The one change from v2

The skeleton: COCO's 17 joints, COCO's names and order, nothing else. Neck and both toes are dropped.
Same 246 pictures, same split (203 / 21 / 22), same labels for the 17 joints, same box, class `player`, same version settings, same training request (50 epochs, early stopping off, no `checkpoint`). One run.

- The pictures are the same video frames and crops, saved again at JPEG quality 97 (v2: 96). Roboflow shares one annotation between pictures with the same pixels, and v2's project must not change.
- As in v2, the nose slot holds the head centre, and eyes and ears come from the stock model where it was sure.
- The 31 Pulisic front pictures, 25 Ronaldo test frames and the Lamine Yamal clip are not uploaded.

## What would count (keypoint mAP50 on the 21 validation pictures)

| Result | Rule |
|---|---|
| The default carries pose knowledge into COCO-17 | at least 10 in one of epochs 1 to 5 |
| It does not | under 2 in all of epochs 1 to 5 |
| Unclear | anything between |

Known at epochs 1 to 5: v2 (20 joints, default) 0.02 to 0.39; the run from our own upload (20 joints) 10 to 70.
Reference: the untouched stock model on the same validation pictures, scored on the laptop. Roboflow does not state its OKS tolerance, so ours is a guide.

If it does carry over, the custom skeleton is what loses the weights. If not, the default does not bring them for this skeleton either.
At the end the model is measured as v2 was (A, B, C, reach). One run each; chance between runs is not measured.
