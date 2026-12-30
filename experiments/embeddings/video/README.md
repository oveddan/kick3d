# Can embeddings over time line up replays of the same kick?

An experiment, outside the product path. Each kick shot is turned into a row of numbers for every film frame; one shot is slid along another, and the offset where they match best is compared with the offset that the contact frames give.

**Answer: not well enough.** With the kicker already found and the search kept to about a quarter of a second either way, the joints line up 40 of 96 hand-checked pairs within 2 frames (random offsets: 20). The run's own contact frames line up 80 of the same 96. Over 2.5 s, without knowing the kicker, whole-picture embeddings find 7 to 11 of 151 (random: 7). So it cannot replace the contact frame or the hand step, and as a check on the contact frame it doubts too many right ones.

What does work a little: the quarter of pairs that `pose` finds most similar are within 2 frames in 17 of 24 and within 5 in 22 of 24.

*(Picture not included in this copy: similarity of one pair at every offset.)*

## Run it

    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/follow_kicker.py        # needs the ViTPose service
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/embed_frames.py clip
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/embed_frames.py perception_encoder
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/score_pairs.py
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/tables.py               # every table below, and the plot

`out/` holds footage, joints, embeddings and scores, and is not in git. The project's `.gitignore` leaves out every png.

## Method

- **Shots:** kick shots of the stored run `run5`. **Truth:** the 35 hand-checked contact frames of four clips. For the other three clips, and Ronaldo's shot 6, the run's own contact frame; the weak labels of Bellingham and Vinícius are not used.
- **Narrow stretch:** about 0.6 s of film round the run's contact frame, where the kicker can be followed (56 shots). **Wide stretch:** 2.5 s round contact (60 kick shots, and 29 shots without a kick round their middle). Both are cut or moved at random, so that offset 0 is not the answer.
- **motion** (narrow): six numbers a frame from his 2D joints: speed of the limbs, speed of the faster ankle, angle of the more bent knee and its change, gap between the ankles, height of the higher ankle. Measured from his own hips, in his own size. Chosen because they change little with the camera's side, and need no left and right, which the pose model sometimes exchanges.
- **pose** (narrow): where each of the 17 joints is from the hips; also tried mirrored, for a camera on the other side.
- **CLIP, Perception Encoder:** the kicker cut out, in the frames that have joints (narrow), or the whole picture, every 3rd frame, at 25 a second every frame (wide). Between two pictures the numbers are mixed.
- **Picture change:** the mean difference to the frame before. The baseline, no model.
- **Similarity:** a correlation over the shared frames, after taking off each number's mean, so kit and stadium do not count. At least 60% of the shorter stretch must be shared.
- **Speed:** the run's stored speed where there is one, else real time. "Speed searched" also tries 1/3 to 3 times that.
- **Chance:** the average over all offsets that were allowed. **Control:** the same with shots of different clips.
- The joints are found in each shot by itself. The run's 3D body is not used: it was made from views already lined up, so it would give the answer away.

## B. Lining up, narrow stretch

Each cell: pairs within 2 frames / within 5 frames / middle error in frames (seconds of real time). Frames are those of the second film.

| pairs | number | motion | pose | picture change (baseline) | CLIP, kicker | Perception Encoder, kicker | chance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yamal (checked) | 28 | 12 / 17 / 3 (0.05) | 5 / 11 / 7 (0.14) | 2 / 4 / 12 (0.21) | 7 / 10 / 8 (0.15) | 10 / 15 / 5 (0.08) | 4 / 10 / 8 |
| pulisic (checked) | 10 | 4 / 7 / 4 (0.06) | 6 / 6 / 2 (0.03) | 0 / 1 / 12 (0.19) | 2 / 4 / 9 (0.15) | 2 / 5 / 4 (0.08) | 2 / 4 / 8 |
| ronaldo (checked) | 21 | 9 / 15 / 4 (0.11) | 10 / 15 / 3 (0.12) | 5 / 15 / 4 (0.16) | 10 / 15 / 3 (0.08) | 6 / 15 / 4 (0.12) | 7 / 15 / 3 |
| seriea (checked) | 43 | 12 / 25 / 4 (0.08) | 22 / 27 / 2 (0.04) | 5 / 18 / 7 (0.14) | 12 / 24 / 5 (0.09) | 18 / 29 / 3 (0.06) | 9 / 20 / 6 |
| bellingham (run's) | 45 | 12 / 20 / 6 (0.10) | 11 / 17 / 9 (0.15) | 6 / 13 / 11 (0.18) | 2 / 16 / 7 (0.12) | 10 / 20 / 6 (0.10) | 8 / 17 / 8 |
| debruyne (run's) | 15 | 7 / 13 / 2 (0.08) | 5 / 10 / 3 (0.12) | 5 / 12 / 3 (0.12) | 8 / 12 / 2 (0.08) | 4 / 13 / 3 (0.12) | 6 / 12 / 3 |
| vinicius (run's) | 21 | 3 / 8 / 7 (0.12) | 1 / 7 / 11 (0.18) | 5 / 8 / 8 (0.13) | 3 / 9 / 6 (0.10) | 1 / 7 / 8 (0.13) | 4 / 8 / 7 |
| **all checked by hand** | 96 | 32 / 59 / 4 (0.08) | 40 / 55 / 4 (0.09) | 11 / 34 / 9 (0.17) | 27 / 48 / 5 (0.12) | 33 / 60 / 4 (0.08) | 20 / 44 / 6 |
| all, run's frames | 87 | 27 / 46 / 5 (0.10) | 20 / 38 / 6 (0.15) | 17 / 37 / 7 (0.16) | 17 / 42 / 6 (0.10) | 18 / 44 / 5 (0.12) | 20 / 43 / 7 |
| checked, both speeds stored | 18 | 7 / 13 / 4 (0.08) | 7 / 10 / 4 (0.09) | 3 / 7 / 9 (0.14) | 6 / 7 / 6 (0.13) | 5 / 15 / 3 (0.05) | 4 / 8 / 7 |
| checked, speed searched | 96 | 24 / 37 / 9 (0.20) | 31 / 62 / 4 (0.07) | 5 / 14 / 17 (0.33) | 12 / 27 / 12 (0.25) | 9 / 33 / 9 (0.17) | 20 / 44 / 6 |
| checked, most similar quarter | 24 | 14 / 20 / 2 (0.03) | 17 / 22 / 1 (0.03) | 3 / 11 / 6 (0.16) | 9 / 11 / 8 (0.17) | 9 / 20 / 3 (0.05) | 4 / 10 / 8 |
| control: other clips | 1193 | 245 / 567 / 5 (0.12) | 157 / 380 / 8 (0.17) | 137 / 390 / 7 (0.17) | 200 / 496 / 6 (0.15) | 215 / 515 / 6 (0.15) | 247 / 579 / 7 |

Ronaldo's row holds 6 pairs with shot 6, whose contact is the run's; the "checked" totals leave them out.

- Searching the speed gives fewer hits within 2 frames with all five: a wrong speed often matches better than the right one.
- No description is best on every clip. `pose` is far above chance on Serie A (22 against 9) and Pulisic (6 against 2), and near it on Lamine Yamal (5 against 4), where `motion` does better (12).
- Against shots of other clips nothing beats chance, so what is found is this kick, not kicks in general.

### As a check on the contact frame

The run's own contact frames line up 80 of the 96 pairs within 2 frames and 92 within 5. A shot is doubted if the other shots together put its contact more than 3 frames elsewhere:

| description | wrong contacts doubted | right contacts doubted |
| --- | --- | --- |
| motion | 1 of 3 | 6 of 26 |
| pose | 2 of 3 | 10 of 26 |
| picture change (baseline) | 3 of 3 | 18 of 26 |
| CLIP, kicker | 2 of 3 | 9 of 26 |
| Perception Encoder, kicker | 1 of 3 | 6 of 26 |

## B. Lining up, wide stretch

| pairs | number | picture change (baseline) | CLIP, whole picture | Perception Encoder, whole picture | chance |
| --- | --- | --- | --- | --- | --- |
| yamal (checked) | 45 | 0 / 2 / 29 (0.48) | 2 / 3 / 32 (0.53) | 1 / 7 / 31 (0.51) | 2 / 4 / 32 |
| pulisic (checked) | 15 | 2 / 4 / 36 (0.60) | 0 / 0 / 49 (0.82) | 1 / 4 / 26 (0.43) | 1 / 1 / 30 |
| ronaldo (checked) | 21 | 3 / 4 / 14 (0.56) | 2 / 6 / 16 (0.64) | 2 / 7 / 8 (0.28) | 2 / 4 / 14 |
| seriea (checked) | 76 | 4 / 7 / 37 (0.74) | 4 / 11 / 28 (0.56) | 7 / 16 / 23 (0.45) | 4 / 8 / 25 |
| bellingham (run's) | 55 | 3 / 8 / 43 (0.72) | 2 / 5 / 32 (0.53) | 7 / 13 / 29 (0.48) | 2 / 5 / 30 |
| debruyne (run's) | 15 | 2 / 6 / 10 (0.40) | 4 / 6 / 10 (0.36) | 6 / 9 / 3 (0.12) | 1 / 3 / 13 |
| vinicius (run's) | 21 | 1 / 1 / 33 (0.55) | 2 / 3 / 24 (0.40) | 3 / 5 / 26 (0.43) | 1 / 2 / 31 |
| **all checked by hand** | 151 | 8 / 15 / 32 (0.62) | 7 / 17 / 29 (0.58) | 11 / 30 / 24 (0.48) | 7 / 16 / 25 |
| all, run's frames | 97 | 7 / 17 / 32 (0.60) | 9 / 17 / 24 (0.43) | 16 / 31 / 17 (0.36) | 5 / 11 / 30 |
| checked, both speeds stored | 18 | 1 / 2 / 21 (0.56) | 1 / 2 / 29 (0.59) | 1 / 4 / 14 (0.47) | 1 / 2 / 31 |
| checked, speed searched | 151 | 5 / 5 / 54 (1.07) | 3 / 7 / 53 (0.98) | 3 / 10 / 45 (0.88) | 7 / 16 / 25 |
| checked, most similar quarter | 38 | 0 / 1 / 32 (0.57) | 4 / 9 / 27 (0.49) | 5 / 14 / 13 (0.23) | 2 / 4 / 30 |
| control: other clips | 1520 | 57 / 142 / 30 (0.68) | 52 / 144 / 27 (0.61) | 95 / 208 / 23 (0.50) | 72 / 173 / 30 |

Perception Encoder is a little above chance (30 within 5 frames, against 16), the others are not. Middle errors are about half a second.

## A. The same moment or not

How often a pair showing the same kick is more similar than another pair; 0.5 is a coin toss. Narrow stretch, against shots of other clips:

| clip | motion: other clip | pose: other clip | picture change (baseline): other clip | CLIP, kicker: other clip | Perception Encoder, kicker: other clip |
| --- | --- | --- | --- | --- | --- |
| yamal | 0.52 | 0.64 | 0.65 | 0.58 | 0.66 |
| pulisic | 0.81 | 0.61 | 0.53 | 0.77 | 0.70 |
| ronaldo | 0.65 | 0.61 | 0.73 | 0.68 | 0.81 |
| seriea | 0.58 | 0.71 | 0.48 | 0.62 | 0.60 |
| bellingham | 0.55 | 0.60 | 0.46 | 0.66 | 0.71 |
| debruyne | 0.45 | 0.53 | 0.61 | 0.77 | 0.70 |
| vinicius | 0.52 | 0.48 | 0.35 | 0.55 | 0.59 |
| **all** | 0.55 | 0.62 | 0.53 | 0.63 | 0.66 |

Wide stretch, against other clips, and against pairs of the same clip in which one shot shows no kick:

| clip | picture change (baseline): other clip | CLIP, whole picture: other clip | Perception Encoder, whole picture: other clip | picture change (baseline): same clip, one without a kick | CLIP, whole picture: same clip, one without a kick | Perception Encoder, whole picture: same clip, one without a kick |
| --- | --- | --- | --- | --- | --- | --- |
| yamal | 0.60 | 0.60 | 0.69 | 0.76 | 0.61 | 0.77 |
| pulisic | 0.42 | 0.59 | 0.73 | 0.59 | 0.57 | 0.77 |
| ronaldo | 0.54 | 0.68 | 0.80 | 0.58 | 0.73 | 0.80 |
| seriea | 0.46 | 0.68 | 0.64 | 0.60 | 0.75 | 0.77 |
| bellingham | 0.56 | 0.64 | 0.70 | 0.94 | 0.64 | 0.77 |
| debruyne | 0.56 | 0.65 | 0.88 | 0.75 | 0.82 | 0.92 |
| vinicius | 0.43 | 0.70 | 0.74 | 0.57 | 0.45 | 0.59 |
| **all** | 0.51 | 0.65 | 0.70 | 0.67 | 0.66 | 0.74 |

The second comparison shares kit and stadium, so it is the fairer one. But a shot without a kick is also a different kind of picture (a face, the crowd), which is easier to tell than another moment of play.

## C. Where it fails

| views | pairs | motion within 2 | pose within 2 |
| --- | --- | --- | --- |
| close + close | 12 | 5 | 8 |
| close + wide | 39 | 8 | 11 |
| close + wide, behind the goal | 5 | 1 | 1 |
| wide + wide | 28 | 14 | 17 |
| wide + wide, behind the goal | 7 | 3 | 2 |
| wide + wide, slow motion | 5 | 1 | 1 |

Views are named from the size of the kicker's box and the picking step's description, so Serie A's shot 3 is missing "behind the goal". Hits fall when a close view meets a wide one. Most close replays have no stored speed; if they play in slow motion, real time is the wrong guess.

| pair | views | motion | pose |
| --- | --- | --- | --- |
| yamal_1, yamal_3 | close + wide | +14 | +16 |
| yamal_1, yamal_7 | close + wide | +10 | +15 |
| yamal_1, yamal_10 | close + wide | +13 | +16 |
| yamal_1, yamal_11 | close + wide | +8 | +13 |
| yamal_3, yamal_4 | close + wide | -14 | +13 |
| yamal_3, yamal_8 | close + wide | -15 | +7 |
| yamal_4, yamal_11 | close + wide | +1 | +11 |
| yamal_7, yamal_8 | close + wide | -14 | -14 |
| yamal_8, yamal_10 | close + wide | +17 | -10 |
| yamal_8, yamal_11 | close + wide | -16 | -9 |
| pulisic_0, pulisic_10 | wide + wide, behind the goal | -15 | -12 |
| pulisic_0, pulisic_11 | close + wide | +2 | +19 |
| ronaldo_3, ronaldo_8 | wide + wide, slow motion | +20 | +14 |
| ronaldo_4, ronaldo_8 | wide + wide, slow motion | +5 | +11 |
| seriea_0, seriea_3 | wide + wide | +1 | +12 |
| seriea_0, seriea_6 | wide + wide, behind the goal | +0 | +11 |
| seriea_2, seriea_3 | wide + wide | -13 | -1 |
| seriea_2, seriea_5 | close + wide | -17 | -5 |
| seriea_2, seriea_12 | close + wide | -3 | -15 |
| seriea_2, seriea_13 | close + wide | +15 | -7 |
| seriea_3, seriea_8 | wide + wide | +13 | +1 |
| seriea_3, seriea_12 | close + wide | -10 | -12 |
| seriea_5, seriea_8 | close + wide | +4 | +11 |
| seriea_6, seriea_11 | wide + wide, behind the goal | +0 | +11 |
| seriea_6, seriea_12 | close + wide, behind the goal | +1 | -11 |
| seriea_8, seriea_13 | close + wide | +16 | -7 |

## Limits

- 96 pairs come from 29 shots of four kicks, so they are far from independent. Serie A's shots 2 and 8, and 3 and 6, are the same recording shown twice. Those two pairs are left out, but each copy still counts against every other shot. As a check of the method, those two pairs are lined up within about 1 frame by everything except `motion`, which misses one by 10.
- The narrow stretch needs the run's contact frame to find the kicker, so it tests a check or a refinement, not finding the moment from nothing. Pairs whose true contact lies outside are left out (Lamine Yamal 5 and 9, Pulisic 9, Serie A 7, 9 and 10).
- By eye, another player than the kicker is followed at least in Pulisic 10, Bellingham 3 and 8 and De Bruyne 3 and 8, and Vinícius's shots show different actions. The rows with the run's contacts are weak for that reason.
- The least shared part was fixed at 60% before scoring. Tried afterwards, 70% gives `pose` 49 hits (chance 25) and 80% gives 54 (chance 32); 40% gives 37 (14). The conclusion is the same.
- Joints are sampled every 3 frames (every 1 or 2 at 25 a second). They come from the run's model where stored, else from ViTPose.
- No video model was tried: the platform hosts none. It would have to describe short movements rather than single pictures, stay the same when the camera side and the playing speed change, and give a description every frame or two instead of one for a whole clip.
