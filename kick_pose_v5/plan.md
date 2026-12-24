# kick-pose-v5: plan, written 2026-12-23 before the upload and the training

**Question:** does more variety (five clips in training instead of two, with a sixth for validation) make the hosted `rfdetr-keypoint-preview` fine-tune better on angles and kicks it never saw?

## What changes from the last run (v3)

- **Pictures:** the 321 training pictures of `labels/`, from 6 clips: Serie A 95, Bellingham 80, De Bruyne 48, Vinícius 40, Pulisic 29, Ronaldo 29. v3 had 203, from two kicks.
- **Labels:** proposed by models, not checked by a person. Body from ViTPose+ huge, toes from the whole-body ViTPose, neck = middle of the shoulders. Hand corrections are used where there are any. Flagged joints are kept.
- **The nose slot holds the real nose.** In v2 and v3 it held the head centre. So the head score is not comparable, and is left out.

Both change at once, so a difference cannot be pinned on one of them.

## What stays

The 20 joints and their order, class `player`, 576 x 576, 50 epochs, early stopping off, no augmentation, v2's recipe.
`checkpoint` = `3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1`, our untrained upload of the stock pose weights. If Roboflow refuses a checkpoint from another project, the same file is uploaded to a version of `kick-pose-v5` and used instead. One training.

## Split by clip

Validation: all 40 Vinícius pictures. Training: the other 281. (Added after the first request: Roboflow refuses to train without 2 test pictures, so two validation pictures were saved again and added as the test split. Nothing is read from them.) The validation score is not comparable with v2's and v3's, whose validation pictures were near-copies of training ones.

## Held out, checked before the upload

By video and frame number, and again by comparing pixels: the 25 Ronaldo test frames, the 31 Pulisic front pictures, the 36 hand-marked pictures, every Lamine Yamal picture, the 91 test pictures of `labels/`. Any match is dropped and counted in `manifest.json`.

**Not an unseen kick:** 29 Pulisic pictures from OTHER angles of the same kick are in training. So the Pulisic front angle is an unseen angle, not an unseen kick. The Lamine Yamal clip is the unseen kick.

## Pass mark (Pulisic front angle)

All of these:

| | Pass | Stock | v3 |
|---|---|---|---|
| A ankles, a person's marks, n=24, median % of height | at most 4.5 | 4.0 | 4.5 |
| B shoulders to ankles, our labels, n=324 | at most 6.6 | 6.6 | 6.3 |
| B reach, n=76 | 0.90 to 1.10 | 0.97 | 0.93 |
| A toes, a person's marks, n=21 | under 27.6 | none | 27.6 |

The scoring rules are v1's and v2's, unchanged.

## Extra measure, Lamine Yamal (no pass mark)

Distance to the ViTPose proposals on the 44 Yamal test pictures, for v5, v3 and stock. **This is agreement with ViTPose, not truth.** It favours v5, whose labels came from the same model.
Same rule for picking the detection: highest score with IoU 0.3 or more with his box. Joints ViTPose scored under 0.5 are left out. Medians, % of his height.
