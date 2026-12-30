# Can the 3D body from several cameras name left and right, and make training labels?

Measured 2026-12-24 from stored runs. Nothing was recomputed, no labels were written, nothing was trained.

**Short answer: promising where it reaches, but it reaches too little to say so firmly, and it is not ready to write labels.**
On legs it caught all 3 of his swaps that it could see and wrongly swapped 2 of the 21 he left alone: 22 of 24 right, against 21 of 24 for doing nothing. The other 6 swaps have no 3D.
Hidden joints, the main hope, could not be tested: only 1 hidden leg joint falls inside the 3D.

- Truth now: 105 pictures. He swapped the legs on 9 and the hips on 4 of those, the arms on none. 20 are "cannot tell", 5 dropped. `yamal_8_03737` has no leg answer any more: the AI review's moved toes and heels make its vote a tie.
- Settings are in `settings.json`, written before the first score and not changed. The bar and the 40 degrees too.
- Names: the 3D joints are projected into the picture; if they lie nearer the model's opposite joints, the 3D says "swap". "Clear" needs a margin and a fit, see `settings.json`.

## How many of his answers the 3D can be scored on

| clip | his answers | of those with 3D | his leg swaps | of those with 3D | "cannot tell" with 3D | labelled pictures with 3D |
|---|---|---|---|---|---|---|
| yamal | 25 | 9 | 0 | 0 | 0 | 9 of 44 |
| seriea | 21 | 5 | 0 | 0 | 2 | 21 of 95 |
| yfb | 28 | 4 | 6 | 2 | 1 | 15 of 80 |
| rnvd | 9 | 2 | 0 | 0 | 1 | 10 of 48 |
| pfof | 2 | 0 | 0 | 0 | 0 | 0 of 40 |
| pulisic | 13 | 3 | 1 | 1 | 0 | 20 of 53 |
| ronaldo | 7 | 2 | 2 | 0 | 5 | 19 of 52 |
| all | 105 | 25 | 9 | 3 | 9 | 94 of 412 |

## Left and right

His swaps **caught / missed / wrongly swapped** (pictures he left alone).

| clip | legs: pictures | he swapped | 3D, legs | 3D, legs, clear ones only | one correction per clip | doing nothing: legs right | hips: pictures, 3D | arms: pictures, 3D |
|---|---|---|---|---|---|---|---|---|
| yamal | 8 | 0 | 0 / 0 / 1 | 0 / 0 / 0 of 7 | 0 / 0 / 1 | 8 | 9: 0 / 0 / 0 | 9: 0 / 0 / 0 |
| seriea | 5 | 0 | 0 / 0 / 0 | 0 / 0 / 0 of 5 | 0 / 0 / 0 | 5 | 5: 0 / 0 / 0 | 5: 0 / 0 / 0 |
| yfb | 4 | 2 | 2 / 0 / 0 | 2 / 0 / 0 of 3 | 2 / 0 / 0 | 2 | 4: 0 / 0 / 0 | 4: 0 / 0 / 0 |
| rnvd | 2 | 0 | 0 / 0 / 1 | 0 / 0 / 1 of 2 | 0 / 0 / 1 | 2 | 2: 0 / 0 / 0 | 2: 0 / 0 / 0 |
| pfof | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 of 0 | 0 / 0 / 0 | 0 | 0: 0 / 0 / 0 | 0: 0 / 0 / 0 |
| pulisic | 3 | 1 | 1 / 0 / 0 | 1 / 0 / 0 of 3 | 1 / 0 / 0 | 2 | 3: 0 / 0 / 0 | 3: 0 / 0 / 0 |
| ronaldo | 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 of 0 | 0 / 0 / 0 | 2 | 2: 0 / 0 / 0 | 2: 0 / 0 / 0 |
| all | 24 | 3 | 3 / 0 / 2 | 3 / 0 / 1 of 20 | 3 / 0 / 2 | 21 | 25: 0 / 0 / 0 | 25: 0 / 0 / 0 |

## Which foot the chain says kicks

| clip | motion | body at contact | truth | whole body flipped? |
|---|---|---|---|---|
| yamal | left (rough) | left (rough) | left | no, it is right |
| seriea | left (rough) | left (rough) | not known here | not allowed |
| yfb | right (rough) | right (good) | not known here | not allowed |
| rnvd | right (rough) | right (rough) | not known here | not allowed |
| pfof | none (refused) | none (refused) | not known here | not allowed |
| pulisic | right (rough) | right (rough) | right | no, it is right |
| ronaldo | right (rough) | right (good) | right | no, it is right |

## How far the projected joints land from his

% of his height: middle value (joints; how many over 10%). The leg names are put right first, so this is place only.

| clip | knees seen | ankles seen | big toes seen | hidden, all | seen, left where the model had them | seen, dragged by him |
|---|---|---|---|---|---|---|
| yamal | 4.7 (17; 1) | 3.5 (16; 0) | 4.0 (10; 2) | none | 3.5 (36; 1) | 5.2 (7; 2) |
| seriea | 2.8 (6; 0) | 2.8 (5; 0) | 2.3 (5; 0) | 2.5 (1; 0) | 2.6 (16; 0) | none |
| yfb | 1.7 (5; 1) | 2.7 (4; 0) | 3.8 (3; 0) | none | 2.2 (11; 0) | 10.4 (1; 1) |
| rnvd | none | none | none | none | none | none |
| pfof | none | none | none | none | none | none |
| pulisic | 2.5 (4; 0) | 3.8 (3; 1) | 4.3 (3; 0) | none | 3.7 (7; 1) | 3.9 (3; 0) |
| ronaldo | none | none | none | none | none | none |
| all | 3.5 (32; 2) | 3.0 (28; 1) | 3.3 (21; 2) | 2.5 (1; 0) | 2.9 (70; 2) | 5.2 (11; 3) |

## How many pictures could be labelled this way

Each cell: **all / over 40 degrees from upright / head below hips**, measured in the picture.

| clip | views | pictures with 3D | pass the bar | of those allowed for training | training set now |
|---|---|---|---|---|---|
| yamal | 4 | 172 / 0 / 0 | 172 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| seriea | 4 | 144 / 0 / 0 | 144 / 0 / 0 | 144 / 0 / 0 | 95 / 0 / 0 |
| yfb | 4 | 131 / 79 / 12 | 118 / 79 / 12 | 118 / 79 / 12 | 80 / 46 / 6 |
| rnvd | 3 | 54 / 0 / 0 | 42 / 0 / 0 | 42 / 0 / 0 | 48 / 0 / 0 |
| pfof | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 40 / 1 / 0 |
| pulisic | 3 | 136 / 70 / 26 | 128 / 65 / 21 | 56 / 34 / 12 | 29 / 22 / 10 |
| ronaldo | 4 | 20 / 18 / 3 | 6 / 6 / 0 | 2 / 2 / 0 | 29 / 11 / 4 |
| all | 22 | 657 / 167 / 41 | 610 / 150 / 33 | 362 / 115 / 24 | 321 / 80 / 20 |

## Where it fails, and why
- **`rnvd_4_00604`: wrong, and marked clear.** The 3D has the right foot kicking up to 600, loses the left ankle from 601 to 603 while the legs cross, and comes back with the names exchanged: from 604 the *left* foot is the one in the air.
  The path through one view failed at the same place. Several cameras did not help, because each view's names follow a path through time too.
  **Two of the wrong instants (605 and 606) pass the quality bar**, so about 6 pictures would have been written with wrong legs.
- **`yamal_6_03067`: wrong, but not marked clear.** The legs lie almost on top of each other in this view.
- **Ronaldo's 3D is unusable.** It is 16 to 22% of his height off on the two scored pictures. The motion is 6 instants long.
- **`yfb_7_02299`:** the model had drawn the defender's leg. The names agree, but only because the comparison means nothing there.
- **Vinicius:** no 3D at all, one camera.
- 6 of his 9 swaps are out of reach: 4 in Bellingham shots that are not in the 3D (`yfb_1`, `yfb_2`, `yfb_6` twice), `ronaldo_high_wide_01169` and `ronaldo_pitch_level_03174`.

## The mirror
In these stored runs the chain names the right foot for all three clips where the truth is known, **so the one correction per clip changes nothing here** and its value was not shown.
Ronaldo was named left in other replays (`pipeline/live/pose_models.md`), not in this one. The correction is still a cheap safeguard. It would not have fixed `rnvd_4_00604`, which goes wrong partway through.

## Place of the joints
- Most of the agreement is circular: the 3D was made from ViTPose's joints, and 70 of the 82 joints scored are ones he left where ViTPose had them.
- On the 11 he dragged, the 3D was nearer to his place than the model in 3, and further in 8. (Counted after seeing the results.) So the 3D does not improve joints that can be seen.

## Reading the training counts
- Neighbouring frames of the same kicks. They bring no new kick, player or place. Of the 7 clips only Bellingham and Pulisic add bodies far from upright, and both are in training already.
- Yamal can never be used, nor can the test views and the frames within 2 of a test picture.
- The bar measures how well the 3D fits ViTPose, not whether it is right (see `rnvd_4`).

## Limits
- 24 pictures and 3 swaps for the legs. One picture either way changes the reading.
- All motions are "rough". With two cameras almost any naming fits.
- His answers were made looking at ViTPose's names.
- The 22 pictures the AI review changed: its joints are left out of the distances, but do count in the leg vote.

## Again
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/multiview/score.py [answers folder]
The answers as used are in `results.json` under `truth`.
