# Does choosing training pictures by pose embedding beat choosing them at random?

An experiment, outside the product path. Training c (253 pictures) gets 150 more in two ways: CHOSEN takes the poses farthest from what is in the set, RANDOM draws from the same pool. RANDOM is the control: it tells "the choice helped" from "more pictures helped".

**State: both versions (9 and 10) are made and checked, and both trainings are running, started in the app on 2026-12-28 at about 17:02 (`ed1877ad49b1d2dbe4f3` on version 9, `5f04c3bf305783b61590` on version 10; the app estimated 6 h 51 min each). The API refused the same start request six times with "429 Too Many Requests" between 15:24 and 17:01; the key helper let it through and the reason is not known. Scored: see Result.**

## How it will be read (written before any training was started)

Measure: the share of joints missed by more than 10 % of his height, shoulders to ankles, on four sets: the unseen clip against ViTPose, Pulisic's front view, Ronaldo's test set, the hand-marked ankles.

- **The embedding helped** if CHOSEN minus RANDOM is below zero, its interval leaves out zero, and it is larger than the spread of the four identical trainings of c, in at least two of the four sets, and the reverse is true in none.
- Anything else: cannot tell. One training of each never settles it; a clear result must be repeated with a second pair.
- **Expected: no difference that can be measured.** Training d added 129 pictures and changed nothing measurable. All 150 come from the five kicks that c knows. The tests hold two or three other views and one unseen kick.

## Run it

    pipeline/workflow/.venv/bin/python -B experiments/embeddings/training/measure_trust.py      # is the trust check any good?
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/training/choose_sets.py        # pool, both choices, contact sheets
    export KICK3D_KEYHELPER=http://127.0.0.1:8796
    training/exp_unlabelled/.venv/bin/python -B experiments/embeddings/training/send.py check|upload|generate|verify|train|watch

In the morning, `watch` prints the two model ids (also in `platform_state.json`). Then, one command:

    training/exp_unlabelled/.venv/bin/python -B experiments/embeddings/training/score.py CHOSEN_MODEL_ID RANDOM_MODEL_ID

It was tried with training c's model in both places: same misses as `training/pose_finetunes/v10/r2_table.json` (14 of 502, 5 of 285, 26 of 324, 8 of 69 over 10 %), difference 0. It counts one unseen picture as exchanged where the old table has none, because it compares only joints with both sides marked.

The first two need the ViTPose service on 8782. `out/` holds footage and is not in git.

## Training c, and how it was trained

- Project `3d-sports/kick-pose-v10`, version 2: 253 training, 40 validation (Vinícius), 2 test pictures. 17 COCO joints. **No toes**, so this experiment says nothing about toes.
- Version: auto-orient, stretched to 576 x 576, no augmentation.
- Started by API, `POST /3d-sports/kick-pose-v10/2/v2/trainings`: `rfdetr-keypoint-two-stage`, detector `rfdetr-small`, keypoint head `rfpose-medium`. Everything else is the platform's default: at most 100 epochs, patience 15, starting weights from COCO.
- It was trained four times (c, c2, c3, c4). Their spread is what luck alone does.

## The pool

The kicker was followed through every kick shot when the labels were made, camera or not (`training/labels/work/tracks.json`, checked by eye). Left out:

- Lamine Yamal (unseen) and Vinícius (he decides when training stops; every usable shot of him holds validation pictures).
- Pulisic's front view and Ronaldo's slow side view, whole; anything within 2 frames of a scoring picture or of a picture of training c.
- `seriea_6` and `seriea_8`, which replay the frames of other shots.
- Added frames are also compared by content with every scoring frame of the same clip.

| | Serie A | Bellingham | De Bruyne | Pulisic | Ronaldo | together |
|---|---|---|---|---|---|---|
| asked | 282 | 251 | 219 | 179 | 76 | 1,007 |
| trusted | 186 | 209 | 197 | 121 | 29 | 742 |
| pool, at least 0.06 s apart | 105 | 117 | 106 | 66 | 16 | 410 |
| CHOSEN and RANDOM, each | 43 | 41 | 36 | 21 | 9 | 150 |

- 150, not 200: with half of the pool in each set they would be too alike. 53 pictures are in both.
- Only 18 of the 410 have a 3D body to be checked against; for the rest the veto below cannot act.
- Counts by shot: `sets.json`. Distance: "pose + view, mirror image counts as equal", from trusted joints only.

## The trust check (`trust.py`)

Labels come from ViTPose. In every view, camera or not, a joint must be one that ViTPose is sure of and must move smoothly. A joint that fails gets no label. A crop is dropped if more than 3 of its 12 body joints fail, or if the 3D body vetoes it.

| Threshold | Value | Why |
|---|---|---|
| ViTPose's confidence | 0.5 | the project's scoring limit |
| jump against the middle of the frames before and after | 6 % of his height | about the sharpest turn of a fast foot |
| left and right exchanged between two frames | renamed fits 30 % better | the project's scoring rule; the names most of the shot carries are believed |
| nearer to the film's edge | 2 % of his height | the body is cut off there |
| veto: arms, legs or trunk away from the projected 3D body, middle joint | 15 % of his height | about 27 cm: another man or exchanged legs, not an error of the 3D body |

**Measured on marks that ViTPose had no part in** (`trust_check.json`). Rule fixed beforehand: passing labels need a smaller middle miss and at most half the share of big misses.

| Marks | pictures (dropped) | pass: labels, middle miss %, over 10 % | fail | clearly better |
|---|---|---|---|---|
| Pulisic, by hand, ankles | 36 (12) | 47, 0.9, 2 | 22, 1.2, 4 | yes |
| Pulisic front, from a hand-marked 3D body | 31 (11) | 208, 2.0, 0 | 116, 3.4, 25 | yes |
| Ronaldo, by eye | 31 (2) | 269, 4.6, 61 | 22, 24.6, 19 | yes |

- **The veto adds nothing that these marks can show:** on the 49 marked pictures with a 3D body every number is the same with and without it. In the candidates it drops 4 pictures that would have passed, all in `rnvd_9`.
- **Weak spot:** a leg pair that is named wrongly through a whole shot moves smoothly and passes. Ronaldo's 61 big misses are partly that, partly the marks (placed by eye, good to 5 to 8 %).
- "Fail" counts every mark in a dropped crop too, so some failing labels are good ones: the rule is strict.
- **Changed after the first measurement:** an exchange now turns the names over and a second one turns them back (at first everything outside the longest stretch was refused). In the first try, views with a 3D body were judged joint by joint against it at 6 %; `experiments/camera/camera_from_body/README.md` showed that this rejects many good wrists and ankles. Ronaldo's 3D body is not used at all: it kicks with the wrong foot.

## What was sent

Three batches of 53, 97 and 97 pictures, tagged `kick-pose-v10-pose-embedding-2-both`, `-chosen` and `-random`. Nothing there was changed or deleted. `platform_state.json` has the ids.

| Version | Set | training / validation / test |
|---|---|---|
| 9 | CHOSEN | 403 / 40 / 2 |
| 10 | RANDOM | 403 / 40 / 2 |

- Every label came back as it was sent.
- **Do not train versions 7 and 8.** They are the first try, with the older trust check: 247 more pictures, tagged `kick-pose-v10-pose-embedding-both`, `-chosen` and `-random`. One of them, `pe_seriea_0_00278`, was at first refused as a copy of a picture of training d, which may now carry the first try's `chosen` tag.
- **Any later version must leave out all six `pose-embedding` tags.**

If the platform goes on refusing, start them by hand in the app, twice: project `kick-pose-v10`, version 9 or 10, Custom Train, RF-DETR keypoint two-stage, detector Small, pose head Medium, everything else as offered. Then write the two model ids into the scoring command; `watch` knows only trainings that `train` started.

## Result (2026-12-28, one training each)

Both trainings ended after about 27 minutes (the app had estimated 6 h 51 min). Models
`kick-pose-v10-9-rfdetr-keypoint-two-stage-t1` (CHOSEN) and `kick-pose-v10-10-rfdetr-keypoint-two-stage-t1` (RANDOM).

**Neither set is a clear gain over training c, and CHOSEN is clearly better than RANDOM on one set only.**

- Pulisic, front view: joints missed by more than 10 % of height, CHOSEN 7.1 %, RANDOM 15.4 %, training c 8.0 to 9.6 %. The only row where the 90 % interval of the difference leaves out zero.
- Lamine Yamal (never trained on), ankles missed by more than 10 %: CHOSEN 12.5 %, RANDOM 11.4 %, training c 4.5 to 10.2 %. Both added sets are a little worse than any of c's four trainings, and CHOSEN exchanges left and right in 2 pictures where c does in 0 or 1.
- Ronaldo test set: CHOSEN 28.4 %, RANDOM 29.7 %, training c 30.1 to 31.0 %. A small gain for both.
- Everything else is inside the spread of c's four identical trainings.

So the 150 auto-labelled pictures did not help on the clip the model had not seen, whichever way they were chosen. A second pair of trainings would be needed to say whether the Pulisic difference is the choice or luck.

### Shoulders to ankles

| Set | joints | measure | c | c, lowest to highest | chosen | random | chosen minus random (90 %) |
|---|---|---|---|---|---|---|---|
| Unseen clip (Yamal), against ViTPose | 502 | middle miss, % of height | 1.1 | 1.0 to 1.1 | 1.2 | 1.0 | +0.2 (+0.1 to +0.3) |
| Unseen clip (Yamal), against ViTPose | 502 | over 10 %, % of joints | 3.4 | 2.6 to 5.0 | 4.6 | 5.2 | -0.6 (-2.6 to +1.0) |
| Unseen clip (Yamal), against a person's corrections | 285 | middle miss, % of height | 1.1 | 1.1 to 1.2 | 1.2 | 1.0 | +0.2 (+0.1 to +0.3) |
| Unseen clip (Yamal), against a person's corrections | 285 | over 10 %, % of joints | 2.7 | 1.4 to 5.3 | 4.2 | 5.3 | -1.1 (-4.5 to +1.4) |
| Pulisic, front view | 324 | middle miss, % of height | 3.2 | 3.1 to 3.3 | 3.1 | 3.6 | -0.5 (-1.5 to +0.0) |
| Pulisic, front view | 324 | over 10 %, % of joints | 9.0 | 8.0 to 9.6 | 7.1 | 15.4 | -8.3 (-17.3 to -2.4) |
| Test set (Ronaldo) | 229 | middle miss, % of height | 6.7 | 6.6 to 6.8 | 6.5 | 6.6 | -0.1 (-1.1 to +0.2) |
| Test set (Ronaldo) | 229 | over 10 %, % of joints | 30.7 | 30.1 to 31.0 | 28.4 | 29.7 | -1.3 (-5.6 to +2.0) |
| Hand-marked (Pulisic), ankles only | 69 | middle miss, % of height | 1.8 | 1.5 to 1.9 | 1.8 | 2.0 | -0.2 (-0.7 to +0.2) |
| Hand-marked (Pulisic), ankles only | 69 | over 10 %, % of joints | 12.7 | 11.6 to 13.0 | 13.0 | 15.9 | -2.9 (-6.7 to +0.0) |

### Ankles

| Set | joints | measure | c | c, lowest to highest | chosen | random | chosen minus random (90 %) |
|---|---|---|---|---|---|---|---|
| Unseen clip (Yamal), against ViTPose | 88 | middle miss, % of height | 0.8 | 0.8 to 0.9 | 1.0 | 1.0 | -0.0 (-0.2 to +0.2) |
| Unseen clip (Yamal), against ViTPose | 88 | over 10 %, % of joints | 6.8 | 4.5 to 10.2 | 12.5 | 11.4 | +1.1 (-2.3 to +4.5) |
| Unseen clip (Yamal), against a person's corrections | 48 | middle miss, % of height | 0.9 | 0.8 to 0.9 | 0.9 | 1.0 | -0.1 (-0.4 to +0.2) |
| Unseen clip (Yamal), against a person's corrections | 48 | over 10 %, % of joints | 4.7 | 2.1 to 8.3 | 10.4 | 8.3 | +2.1 (-4.0 to +8.5) |
| Pulisic, front view | 14 | middle miss, % of height | 4.6 | 4.4 to 5.0 | 2.8 | 4.9 | -2.1 (-4.1 to +1.1) |
| Pulisic, front view | 14 | over 10 %, % of joints | 14.3 | 14.3 to 14.3 | 7.1 | 14.3 | -7.1 (-33.3 to +14.3) |
| Test set (Ronaldo) | 43 | middle miss, % of height | 5.3 | 5.0 to 5.5 | 4.6 | 4.6 | +0.0 (-17.8 to +1.2) |
| Test set (Ronaldo) | 43 | over 10 %, % of joints | 37.2 | 37.2 to 37.2 | 34.9 | 37.2 | -2.3 (-7.0 to +0.0) |
| Hand-marked (Pulisic), ankles only | 69 | middle miss, % of height | 1.8 | 1.5 to 1.9 | 1.8 | 2.0 | -0.2 (-0.7 to +0.2) |
| Hand-marked (Pulisic), ankles only | 69 | over 10 %, % of joints | 12.7 | 11.6 to 13.0 | 13.0 | 15.9 | -2.9 (-6.7 to +0.0) |

Toes: no row. Training c and the project it is in have no toe joints.

### Pictures with left and right exchanged

| Set | pictures | c | c2 | c3 | c4 | chosen | random |
|---|---|---|---|---|---|---|---|
| Unseen clip (Yamal), against ViTPose | 44 | 1 | 0 | 0 | 1 | 2 | 1 |
| Unseen clip (Yamal), against a person's corrections | 25 | 0 | 0 | 0 | 0 | 2 | 1 |
| Pulisic, front view | 31 | 0 | 0 | 0 | 0 | 0 | 2 |
| Test set (Ronaldo) | 25 | 3 | 3 | 3 | 3 | 2 | 3 |
| Hand-marked (Pulisic), ankles only | 36 | 3 | 3 | 3 | 3 | 3 | 4 |

## Limits

- One training each. The interval covers which pictures are scored, not the luck of a training.
- The counts per clip are the same, but the choice within a clip changes the shots too: CHOSEN has more men lying on the grass after the kick.
- No person checked the added labels. 80 were looked at by an AI: the right man in all, no exchanged legs seen; ankles hidden behind a team-mate are sometimes placed on him.
