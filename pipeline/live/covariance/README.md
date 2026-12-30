# Does the model's covariance make the 3D body better?

**Verdict so far, STOCK RF-DETR only: not as a weight. Do not turn it on. As a flag for "this joint is a guess" it is worth another look.
Our fine-tune (run C) has not been tested: its weights need one call that the key helper refuses, and that waits for approval.**

Every number here is the **stock** model, run on this laptop (`rfdetr` 1.13.2). Stock is a weak model for this footage: it names legs wrongly far more often than run C. So this does not say what run C would gain.

## What is missing for run C
- `inference-models` 0.44.0, already in `pipeline/workflow/.venv`, has this two-stage model and returns covariance from Python (read in the code, not run). By reading, the fork patch is not needed locally.
- It first asks `GET https://api.roboflow.com/models/v1/external/weights?modelId=3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1`. The helper answered 403, "call not in the allowlist for the Roboflow SDK"; nothing reached Roboflow. Then the same call for the detector and the pose head (their ids come in the first answer), then the files from the addresses given.
- **Whether Roboflow lets hosted-trained RF-DETR Pose weights be downloaded is therefore not known.**
- **Read in the code:** the two-stage model predicts one sigma for x and one for y, no tilt. Its ellipse can only lie along the axes of the crop. The stock model's can tilt.
- `ours.py` is a draft that reads a model already on disk. It has never run.

## Units (stock)
| same picture | box share of the image | variance as returned | variance x box share | right |
|---|---|---|---|---|
| twice the pixels (335 joints) | 1.0 x | 4.03 x | 4.03 x | 4 |
| more background round him (264 joints) | 0.45 x | 2.45 x | **1.08 x** | 1 |

Rule used: **multiply by box area / image area.** Run C's code multiplies its sigmas by the crop's own size, so by reading it is in pixels already. The same test must confirm that.

## Local against hosted joints (stock, 81 pictures, 972 joints)
Middle 0.5 px (0.4 % of his height), 9 in 10 within 5.0 px (3.3 %), worst 216 px. 109 joints differ by more than 4 px. In 4 pictures the whole answer differs (live_+000, live_+008, front_+014, yfb_8_02562).

## (a) Is it honest?
Rank correlation of spread with real miss; in brackets the 90 % range. Honest would be 39 % inside 1 sigma and 86 % inside 2.

| | joints | spread | confidence | in 1 sigma | in 2 sigma |
|---|---|---|---|---|---|
| Hand-marked Pulisic ankles | 69 | 0.48 (0.25 to 0.63) | 0.35 (0.10 to 0.55) | 19 | 36 |
| ... those on the right leg | 38 | 0.66 (0.44 to 0.79) | 0.57 (0.30 to 0.78) | 19 | 32 |
| Person-checked, seen joints, all clips | 608 | 0.64 (0.55 to 0.71) | 0.49 (0.40 to 0.56) | 340 | 475 |
| ... Lamine Yamal | 278 | 0.63 (0.53 to 0.70) | 0.42 (0.28 to 0.52) | 200 | 255 |
| Joints a person moved | 68 | 0.05 (-0.19 to 0.31) | 0.01 (-0.16 to 0.22) | 24 | 43 |

- Person-checked labels began as ViTPose's proposals. The 68 moved joints are the hard ones, and there the spread says nothing.
- Within 6 pictures of contact: planted ankle 0 of 8 inside 1 sigma, 5 of 8 inside 2. Kicking ankle: only 7 marks, not scored.
- **Wrong leg:** 31 of 69 hand-marked ankles. The surest three quarters still hold 22 of them. As before, it does not catch this.

## (b) At contact, the stored runs
Verdict, doubtful joints, middle of the views' misses in % of his height. "Shuffled" deals the same covariances out at random (first of 3).

| Clip | plain | covariance | shuffled | drop over 10 cm |
|---|---|---|---|---|
| Lamine Yamal | good, 0, 3.2 | **rough**, 0, 3.7 | rough, 2, 3.0 | rough, 6, 2.8 |
| Pulisic (3 views) | rough, 9, 3.0 | rough, 10, 2.3 | rough, 8, 2.1 | rough, 8, 2.3 |
| Ronaldo | rough, 4, 4.0 | rough, 1, 5.0 | rough, 3, 5.7 | rough, 5, 1.9 |
| Serie A | rough, 6, 3.0 | rough, 6, 3.8 | rough, 2, 3.4 | rough, 6, 2.2 |
| Bellingham | rough, 8, 2.5 | rough, 7, 2.3 | rough, 5, 2.8 | rough, 9, 1.2 |
| De Bruyne | rough, 8, 3.5 | rough, 8, 3.5 | rough, 11, 4.0 | rough, 7, 2.2 |
| Vinícius | refused: one view | same | same | same |

A lower miss after dropping is no proof: fewer joints are left to miss. Against the hand-marked body, cm:

| Pulisic | plain | covariance | shuffled, 3 draws | drop |
|---|---|---|---|---|
| stored run, 3 views: middle joint | 17.5 | 23.8 | 20 to 24 | 14.0, but two joints over 2 m off |
| ... kicking ankle | 97 | 106 | 69 to 97 | 138 |
| hand-solved cameras, 5 views: middle joint | 11.7 | 17.0 | 13 to 22 | 4.1 with 4 joints gone; 6.7 to 4.1 on the 8 both have |
| ... kicking ankle | 86 | 78 | 81 to 88 | none (dropped) |
| ... planted ankle | 35 | 48 | 35 to 83 | **3** |

Covariance is no better than shuffled covariance. The kicking leg is on the wrong place in every arm, a naming error. Dropping helped with 5 good views and hurt with 3.
The new solver is not the cause on Pulisic: with all covariances zero ("flat") its middle joint is within 0.5 cm of plain, and on made-up honest errors covariance cuts the miss from 4.9 to 3.8 cm (`selftest.py`). On De Bruyne "flat" alone moves the body by 11 cm, so that body is fragile and its row says little.

## (c) In the motion, `--sides window`, all arms from the plain contact body
Verdict and instants / fastest ankle m/s / limb drift cm / legs right in the pictures a person settled.

| Clip | plain | covariance | drop |
|---|---|---|---|
| Lamine Yamal | rough 46 / 12.5 / 4.5 / 8 of 9 | rough 46 / 16.7 / 4.7 / 8 of 9 | rough 46 / 16.1 / 5.0 / 8 of 9 |
| Pulisic | refused | refused | refused |
| Ronaldo | refused | refused | refused |
| Serie A | rough 35 / 15.9 / 5.5 / 4 of 5 | rough 35 / 15.2 / 6.3 / 4 of 5 | rough 37 / 12.1 / 6.7 / 4 of 5 |
| Bellingham | refused (see below) | same | same |
| De Bruyne | rough 19 / 3.1 / 4.5 / 2 of 3 | rough 19 / 13.1 / 4.6 / 2 of 3 | rough 18 / 0.0 / 3.9 / 1 of 3 |
| Vinícius | refused: one view | same | same |
| Pulisic, hand-solved cameras | rough 33 / 5.5 / 4.3 | rough 33 / 9.2 / 5.2 | **refused** |

Only the last row has truth (fastest ankle 10.2 m/s). Middle joint 6.1 cm plain, 6.0 covariance, 6.1 to 6.6 shuffled. The better ankle speed is not the covariance: shuffled gives 10.9, 8.5 and 11.2. Limb drift is slightly worse with covariance in all four clips that have a motion.

## (d) As a flag
Joints with a spread over 7.7 % of his height (10 cm), and how many of them are truly over 10 % off. Beside it: as many joints picked by lowest confidence.

| | flagged | truly bad, by spread | by confidence | bad joints in all |
|---|---|---|---|---|
| Hand-marked ankles | 22 of 69 | 21 | 21 | 42 |
| Person-checked, all clips | 74 of 633 | **59** | 44 | 161 |
| ... Lamine Yamal | 16 of 293 | **10** | 5 | 27 |

A flagged joint is usually bad. Most bad joints are not flagged. As a mark on the page this is honest; as a filter it broke two bodies.

## Limits
- Stock model. One 3D truth, one kick, itself hand-made. The counts are small and neighbouring pictures are alike.
- Limits (3 cm, 10 cm) were set before scoring (`plan.md`, with the changes made after).
- Run C trained on other frames of Pulisic, Ronaldo, Serie A, Bellingham and De Bruyne; Vinícius was its validation clip. That will matter once it is run. Stock trained on none.
- Joints are stock, but toes come from ViTPose, and so do up to 5 pictures a motion in which stock found nobody. Those have no covariance and count as sure to 3 cm.

## Found on the way
- `pipeline/live/sequence.py`: in a slow view, if following the background has already stopped on one side, asking for pictures further out raises `KeyError: picture -33 is missing`. `finish.py` turns that into "refused". Bellingham does it with the stock joints, in every arm.
- `sequence.py` and `sides.py` were edited while this ran. This test uses the committed ones (9467270). The new `sides.exchange` moves part of a view's joints without `Track.swap`: a covariance on the track must be exchanged there too, or it sits on the wrong joint.

## Run it
    training/pose_finetunes/local/.venv/bin/python -B pipeline/live/covariance/local_stock.py            # the stock model, port 8791; and pipeline/live/vitpose_server.py for toes
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/units.py | honest.py | flag.py | selftest.py
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/compare.py contact | motion --few | unchanged | unchanged-motion

`cov.py` wraps `body3d` and `sequence`; no file of the live chain is changed. With the plain arm it gives the same output as the untouched code: contact on all 7 clips and the hand-solved one, motion on Serie A. Pictures and answers go to `work/` (not in git).
