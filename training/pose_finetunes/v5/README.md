# kick-pose-v5: the same recipe on more kicks

**It does not pass. More variety placed most joints better, but on the kick it never saw it mixes up left and right.** It meets three of the four marks set in `plan.md` and misses the ankles.

Training `d451c1177bc69b136498`, model `3d-sports/kick-pose-v5-2-rfdetr-keypoint-preview-t1`, project `kick-pose-v5` version 2. v3's recipe and starting weights, 27 minutes. 281 training pictures from 5 clips; validation is all 40 Vinícius pictures.

## Pulisic front angle: an unseen angle, NOT an unseen kick

29 pictures of the same kick from other angles are in training. Median error, % of his height. A: 12 pictures, a person's marks. B: 31 pictures, our labels.

| | n | Pass mark | v5 | v3 | stock | ViTPose+ huge | v2 | v1 | app | laptop E2 |
|---|---|---|---|---|---|---|---|---|---|---|
| A ankles | 24 | at most 4.5 | **8.5, missed** | 4.5 | 4.0 | 1.5 | 29.6 | 24.5 | 25.1 | 13.9 |
| A ankles near contact | 6 | | 27.3 | 24.0 | 25.5 | 2.7 | 33.2 | 32.6 | 30.7 | 33.1 |
| A toes | 21 | under 27.6 | 16.8, met | 27.6 | none | none | 37.5 | 38.4 | 33.4 | 66.7 |
| B shoulders to ankles | 324 | at most 6.6 | 4.7, met | 6.3 | 6.6 | not scored | 15.7 | 12.5 | 13.9 | 7.7 |
| B reach (1 = right) | 76 | 0.90 to 1.10 | 0.97, met | 0.93 | 0.97 | not scored | 0.69 | 0.69 | 0.67 | 0.83 |

- Against v3, paired: toes better by 10.5 points (90% interval 1.5 to 19.7). Ankles and shoulders to ankles: cannot tell.
- Against stock: ankles cannot tell. 10 of 24 ankles are over 10% off for v5, v3 and stock alike.
- ViTPose is given the player's box. The others find him themselves.

## Lamine Yamal: the unseen kick

**Agreement with ViTPose, not truth**, on 44 pictures. It should favour v5, whose labels came from the same model.

| Median, % of his height | n | v5 | v3 | v4 | Pose COCO-17 | stock |
|---|---|---|---|---|---|---|
| Shoulders to ankles | 502 | **8.2** | 2.6 | 2.8 | 3.0 | 1.2 |
| Ankles | 88 | 10.9 | 2.6 | 2.9 | 3.0 | 1.2 |
| Toes | 80 | 11.7 | 27.9 | none | none | none |
| Pictures with left and right exchanged | 44 | **22** | 1 | 2 | 0 | 0 |
| Shoulders to ankles, exchanged names forgiven | 502 | 1.4 | 2.6 | 2.6 | 3.0 | 1.2 |

- So v5 puts the points in the right places and gives them the wrong side. 20 of the 22 are among the 32 pictures seen from behind.
- The side check was made after seeing the results, to explain them (`sides.py`).
- **Why it happens is not known.** Two suspects were checked in `sides.md` and neither explains it: few labels are swapped (6 of the 35 that 3D can settle), and 102 of the 281 pictures are from behind, more than v3 had.
- Later runs: blanking hidden eyes and ears did not help (20 of 44). With COCO's 17 joints and the same labels the swaps are gone (`training/pose_finetunes/v6/README.md`).
- On 30 Yamal pictures the kicker scores above 0.5 in 25, as with v3 and stock.

## Limits

- No label was checked by a person. 220 of the 321 pictures carry a flag, and all were kept.
- The nose slot holds the real nose; v2 and v3 held the head centre. Head scores are left out.
- Pictures and labels both changed from v3, and there was one run.
- Validation mAP50 went 42.6 at epoch 1, 68.9 at epoch 5, 80.9 at epoch 50. Not comparable with v2 or v3, whose validation pictures were near-copies of training ones.

## Held-out check

0 of 321 pictures matched a held-out one, by frame number and by pixels (`manifest.json`). Two are one frame away from Ronaldo pictures marked by eye that are not among the 25 test frames.
Roboflow refused version 1 because it had no test pictures (400). Two validation pictures were saved again as a test split; nothing is read from them.

Steps: `training/labels/export.py --unseen-flagged --order <build.py's ORDER> --out training/pose_finetunes/v5/work/export`, then `build.py`, `rf.py`, `evaluate.py`, `sides.py`, `sides_all.py`.
