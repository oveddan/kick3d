# Does Roboflow training skip a joint marked "not labelled"?

Written 2026-12-22, before any upload, training or result. Data and scripts are ready; nothing has been sent to Roboflow.

**Question.** A joint is marked visibility 0 (`0,0,0`). Is it skipped in training, or is the model taught that the joint is not there?
**Why it matters.** The recipe leaves out blurred feet. If "left out" teaches "absent", the fine-tune learns that fast feet cannot be found.

**What we expect.** In the open-source rf-detr code, v=0 skips the position loss, but the "findable" output is trained toward no
(`training/research.md` section 1). So we expect "taught absent" for the RF-DETR keypoint preview. That hosted training does the same is the thing being tested.

## The test

| | A | B |
|---|---|---|
| pictures | 128 train + 15 valid + 13 test, Ronaldo | the same scenes |
| labels | the recipe's | the same, but the **head** is `0,0,0` in 65 of the 128 train pictures (half of each shot, seed 20261222, list in `manifest.json`) |
| everything else | same box, valid and test labels, version settings, model type, epochs | same |

- **Pictures:** recipe option C, at most 2 joints left out (156 of 184). One block of moments (0.18 to 0.26 s after contact, every shot) is `valid`; 13 pictures
  within 0.041 s of it are the test split (see the note below). None of the 25 test frames is included. Crops as in the recipe: tight, native size.
- **Why the head:** labelled in every picture, the fit never overrode the model on it, hidden by another player in 1 of 128, and it has no left/right twin to be
  confused with. The left knee is hidden by another player in 19 of the 156 pictures.
- **Pictures differ between A and B on purpose.** Pictures with the same decoded pixels share one annotation across a workspace (take-home feedback, item 11), so
  B's labels could overwrite A's. Each scene is saved twice from the same raw crop, at JPEG quality 92 and 93, and a seeded draw decides which set gets which. Mean
  difference 0.6 of 255 grey levels, and neither set is systematically sharper. `split_moves.py` works by removing and re-adding pictures, which needs a delete call; not needed here.
- **Check before training:** `upload.py verify` exports both versions and compares every flag and position with what was sent. `train` refuses until it passes.

**Added 2026-12-22, after the first training attempt was refused; decided before any result.** Version 1 of both projects had no test split, and Roboflow refused to
train (`insufficient_split_images`, every split needs at least 2). The 13 pictures around the `valid` block, first used nowhere, became the test split of both
projects, with the same labels in A and B (head included). Nothing else changed: train and valid are the same files, and version 2 has version 1's settings. These 13 are close in
time to train and valid pictures, so Roboflow's own test score says little; it is not used here. `data/eval` and the rules below are unchanged.

**Second pair, early stopping off, started 2026-12-22 after the first A run scored 0; decided before any evaluation of joints.** First pair, as stored: A 0 on box mAP,
precision and recall, ended by early stopping after 25 epochs; B finished 50, box mAP50 1.0, mAP50-95 0.68 (valid) and 0.77 (test). The exports of A and B are the same in pictures,
boxes, sizes, categories and all joints except the 65 heads. The curves show both at 0 until epoch 13, when B took off; at epoch 15 A's box loss jumped from 0.5 to 8.2
and stayed there. So A broke down in training, and early stopping only ended it. Why is not known. Early stopping off does not prevent a second breakdown.
Second pair: same versions, model type and 50 epochs, `early_stopping` false for both. The recipe has no seed. The pair is judged by the rules below, as fixed;
a model that never finds the player gives "inconclusive". Results of the two pairs are never mixed (A from one with B from the other).

**Third set, C, added 2026-12-22 after the result of pair 2 (`summary.md`) and before C was uploaded or trained.** B was less sure of the head than A and placed it worse. B's
v=0 could have done that, or simply B's having half as many head labels. C tells them apart: A's labels, but without the 65 pictures whose head is v=0 in B. So 63 train
pictures, every head labelled, the same `valid` and `test`. Project `unlabelled-exp-a-half`, JPEG quality 91 or 94 by a seeded draw, version settings and recipe as in pair 2.

*Measure:* as below, on both groups: the head's gap less the mean gap of the 11 control joints. Pairs: C minus B (the question), A minus C (what fewer labels do). Limits as below. Code: `reading` in `evaluate.py`.

| C against B | reading |
|---|---|
| confidence interval wholly within 0.10 of zero | **alike**: B's drop is what fewer head labels give. v=0 behaves as skipped |
| interval wholly above 0.10 | **v=0 does harm** beyond the missing labels. It is called "taught absent" only from a gap of 0.25, and that is out of reach if C is as sure as A, because A minus B was 0.19 and 0.24. So harm below 0.25 is a result here, not "inconclusive" |
| anything else | unclear |

Position is read separately: B **worse** than C if its head error is at least 10 % of height worse beyond the control, interval above 5; **alike** if the interval is within 5 of zero; else unclear.
Both groups must give the same reading; if not, both are reported and the answer is "mixed". If C misses the player in over 10 % of pictures, or is under 0.7 confident of the head, C gives no answer.

*Confounds:* C has half the pictures for every joint and, at the same 50 epochs, about half the training steps. The control joints are there for that, but take it up only if the head suffers like the others.
A and B trained on the 65 Ronaldo pictures and C did not, which works against C there. Pulisic is unseen by all three and so the cleaner group for C. One run, no seed.

## How it is scored

Both models see `data/eval`: the 65 Ronaldo pictures whose head is unlabelled in B (main group), and the 93 Pulisic pictures (second group).
The Ronaldo ones are **training pictures** of both models, so they show what was learnt, not how well it generalises. Pulisic was never trained on.

- Confidence per joint, as the service returns it (for RF-DETR keypoints, Roboflow's inference code fills it with the "findable" output), asked with the joint threshold at 0.
- Detected = confidence at least 0.5. Position error in % of his height.
- **Gap** = (A minus B on the head) less (A minus B averaged over the 11 other body joints). The other joints are the control: they take up differences between two training runs.
- 95 % intervals from resampling 0.08 s blocks of time, 5000 times. Feet are shown, not used as control: some are unlabelled in both sets.

## What each outcome means (fixed now; the rules are in `evaluate.py`, `verdict`)

| outcome | rule, on confidence unless said otherwise |
|---|---|
| **taught absent** | gap at least 0.25, interval above 0.10, and larger than any control joint's own deviation. With half the pictures saying "absent", B's head confidence should sit near 0.5, or lower on pictures it memorised |
| **skipped** | the whole interval of the gap lies within -0.10 to 0.10 |
| **taught a wrong place** | B's head error is at least 10 % of his height worse than A's, beyond the control, interval above 5: `0,0` was learnt as a position |
| **inconclusive** | anything between; or model A itself is under 0.7 confidence or 90 % detected on the head; or either model misses him in over 10 % of pictures |

The Ronaldo group decides. Pulisic can confirm or contradict it; if the two contradict, the answer is inconclusive. The thresholds are choices, not validated.

If `verify` fails because v=0 did not survive the import, that is the finding: we stop and do not train.

## Limits

- One run each, and the training seed cannot be set as far as we know. A result close to a threshold needs a second pair of runs.
- The answer holds for the model type trained, not for others. Roboflow's docs list RF-DETR Pose (two stages, recommended), RF-DETR Preview, YOLO26, Roboflow 3.0 and YOLOv11.
- The intervals cover the choice of pictures, not the luck of one training run. The control joints show that only roughly.
- Labels are the fitted body, not truth. Errors here compare A with B; they are not accuracy.

## Steps

```sh
cd training/exp_unlabelled && uv sync
uv run --with matplotlib python build.py       # makes data/ (footage, git-ignored)
uv run python dry_run.py                       # made-up Roboflow on this machine
export KICK3D_KEYHELPER=http://127.0.0.1:8799  # helper restarted after the 2026-12-22 change
uv run python upload.py local && uv run python upload.py whoami
uv run python upload.py upload --go            # first call that changes anything: needs Dan's yes
uv run python upload.py generate --go && uv run python upload.py verify && uv run python upload.py recipe
uv run python upload.py train --go             # spends credits: needs Dan's yes
uv run python upload.py train2 --go            # second pair, spends credits
uv run python evaluate.py predict --pair 2 --go && uv run python evaluate.py score --pair 2
```
