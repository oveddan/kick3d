# Can a description of the body and the viewing angle tell us what to label next?

An experiment, outside the product path. Each player picture becomes a pose descriptor and a viewing angle, made from 2D joints only. Then: does distance from the 252 training pictures predict where the fine-tuned model does badly?

**Answer.**
- **The description works.** Its clusters mix the clips and can be put into words ("upside down, seen from behind"). CLIP on the same crops groups by kit: 90% of a cluster is one clip.
- **The prediction is real but weak, and mostly not about our training set.** Pictures with a far pose have larger misses (rank correlation 0.45 for pose, 0.38 for pose + view). But the stock model, which never saw our pictures, does worse on the same ones just as much (0.44, 0.45). So distance mostly says "a strange pose, hard for any model".
- Use it to spread labels over different poses and to skip near copies. Do not use it as a forecast of where labels will help; only a training on such pictures can test that.

## Run it

    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/build_pictures.py     # needs the ViTPose service on 8782
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/embed_crops.py
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/measure.py            # tables A, B and C
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/label_next.py         # label_next.json

`out/` holds footage and is not in git. Made with 39 hosted CLIP calls and about 350 crops through the local ViTPose service.

## The descriptors (`descriptors.py`)

- **Pose:** 17 joints from the middle of the hips, in metres as they appear in the picture. Not turned upright, so lying differs from standing. Toes are left out: the training labels have none.
- **Body size:** pixels per metre. Each limb and the torso give (length in the picture) / (usual length in metres). A part that points at the camera looks short, never long, so the second largest of the nine is taken. Against solved cameras it is mostly within 10 to 15% (Bellingham: about 10% too large).
- **Joints not known** (no label, or ViTPose below 0.3) are left out of the comparison, not guessed. At least 6 joints must be shared. The five face points count as one joint.
- **View:** the direction from body to camera in the body's own axes, from the shoulder and hip lines, the torso's length and the side the nose is on. How rough: against the 3D body and solved camera (263 pictures) the middle error is 18 degrees, 1 in 10 is over 33. Seen from above the head and from below the feet are not told apart.
- **Size in the picture** is part of the view: a doubling counts like a turn of 29 degrees.
- **Pose + view:** each divided by its middle distance between two training pictures, then equal weights.
- **The solved angle** exists for only 48 of 252 training pictures, so the rough one is used everywhere and the solved one only checks it.
- **Mirror:** optionally the mirrored picture (sides exchanged) counts as equal.

## The pictures

| Set | pictures | miss measured against |
|---|---|---|
| Training c: Serie A 92, Bellingham 73, De Bruyne 44, Pulisic 26, Ronaldo 17 | 252 of 253 | |
| Pulisic, hand-marked (12 front, 12 live, 12 side) | 36 | a person's ankles, marked from nothing |
| Pulisic, front view (12 frames also among the 36) | 31 | our labels, from the hand-marked 3D body |
| Lamine Yamal | 44 | ViTPose |
| Motion frames of `run5`, more than 2 frames from a training picture | 149 | ViTPose; no stock answers stored |
| Ronaldo test set | 61 | no answer of the final model is stored: coverage only |
| Vinícius, validation pictures | 40 | the same |

A miss is the mean over the picture's joints, shoulders to ankles, in % of his height. Fine-tuned is the mean of the four identical trainings c, c2, c3, c4 (motion frames: c alone).

## A. Pose and view, or kit?

| Embedding | commonest clip's share of a cluster (chance) | nearest picture of another shot is of the same clip (chance) | turn between him and his nearest of another clip, degrees (any other clip's) |
|---|---|---|---|
| pose | 42% (25%) | 57% (14%) | 35 (96) |
| pose, mirror image counts as equal | 41% (25%) | 53% (14%) | 37 (96) |
| view | 38% (25%) | 20% (14%) | 27 (96) |
| pose + view | 46% (25%) | 41% (14%) | 29 (96) |
| pose + view, mirror image counts as equal | 42% (25%) | 38% (14%) | 33 (96) |
| CLIP on the crop | 90% (25%) | 91% (14%) | 62 (96) |

- 428 pictures, 10 clusters. The last column is checked against the solved 3D view, which no embedding has seen: lower is better.
- Part of the 57% for pose is right: two shots of one clip often replay the same kick, so the poses are the same.
- Clusters looked at. Pose + view: 1 = upside down, seen from behind (Pulisic, Bellingham); 4 = lying in the air or falling, chest visible (Pulisic, Ronaldo); 7 = running or shooting towards the camera (Serie A, De Bruyne, Vinícius); 9 = running or striking, seen from his front or side (six clips). View: 8 = upright, from behind and one side; 10 = back to the camera, standing or upside down. Pose: 6 = standing or striding with the back to us; 8 = overhead kick, legs up.

## B. Coverage

Middle distance to the nearest training picture. 1.0 = what a training picture has to the four other training kicks.

| Set | pictures | pose | pose, mirror image counts as equal | view | pose + view | pose + view, mirror image counts as equal | CLIP on the crop |
|---|---|---|---|---|---|---|---|
| bellingham, left out of training | 73 | 1.11 | 1.10 | 0.90 | 1.07 | 1.19 | 0.86 |
| pulisic, left out of training | 26 | 1.01 | 0.99 | 0.82 | 1.23 | 1.32 | 0.82 |
| ronaldo, left out of training | 17 | 1.38 | 1.43 | 1.16 | 1.16 | 1.32 | 0.83 |
| seriea, left out of training | 92 | 0.97 | 0.96 | 1.15 | 0.93 | 0.98 | 1.12 |
| debruyne, left out of training | 44 | 0.85 | 0.84 | 0.71 | 1.00 | 0.82 | 1.19 |
| Lamine Yamal, 44 pictures | 44 | 0.91 | 0.88 | 0.47 | 0.86 | 0.88 | 1.00 |
| Pulisic, front view | 31 | 1.23 | 1.27 | 1.36 | 1.06 | 1.21 | 0.80 |
| Pulisic, 36 hand-marked | 36 | 0.94 | 0.97 | 0.65 | 0.84 | 0.95 | 0.53 |
| Ronaldo test set | 61 | 1.02 | 1.05 | 0.68 | 0.89 | 0.98 | 0.77 |
| Vinícius (validation) | 40 | 0.94 | 0.88 | 0.93 | 0.93 | 0.91 | 1.12 |
1.0 is: pose 0.17, pose, mirror image counts as equal 0.17, view 0.28, pose + view 0.40, pose + view, mirror image counts as equal 0.35, CLIP on the crop 0.15

- No held-out set is far outside. Pulisic's front view is the least covered, by its viewing angle.
- Lamine Yamal is as well covered as a training kick that is left out, and better in view.
- Pulisic and Ronaldo have other views of the same kick in training.

## C. Does distance predict the miss?

"Ranked within each": a set that is both farther and harder than another does not count. Intervals draw stretches of 10 frames again; they are too narrow, since the sets are only two kicks.

### Pose

| Set | pictures | fine-tuned: rank correlation (90 %) | nearest third, farthest third, % | stock: rank correlation (90 %) | nearest, farthest third, % |
|---|---|---|---|---|---|
| Pulisic, 36 hand-marked | 36 | +0.54 (+0.32 to +0.71) | 0.9, 3.9 | +0.30 (-0.02 to +0.57) | 17.5, 30.5 |
| Pulisic, front view | 31 | +0.65 (+0.19 to +0.85) | 2.1, 5.2 | +0.82 (+0.51 to +0.90) | 3.0, 16.7 |
| Lamine Yamal, 44 pictures | 44 | +0.24 (-0.01 to +0.47) | 1.4, 2.3 | +0.28 (+0.03 to +0.49) | 1.7, 4.4 |
| motion frames, yamal | 58 | +0.26 (-0.10 to +0.55) | 1.1, 4.6 |  |  |
| motion frames, pulisic | 42 | +0.20 (-0.04 to +0.41) | 1.4, 2.3 |  |  |
| motion frames, ronaldo | 9 | -0.23 (-0.86 to +0.50) | 3.0, 2.8 |  |  |
| motion frames, seriea | 9 | +0.60 (+0.12 to +1.00) | 1.1, 1.6 |  |  |
| motion frames, bellingham | 22 | +0.55 (+0.14 to +0.84) | 1.5, 7.9 |  |  |
| motion frames, debruyne | 9 | +0.28 (-0.31 to +0.94) | 1.6, 17.5 |  |  |
| **the three with stock, ranked within each** | 111 | +0.45 (+0.27 to +0.57) | 1.4, 3.6 | +0.44 (+0.27 to +0.55) | 7.3, 16.5 |
| **all motion frames, ranked within each clip** | 149 | +0.28 (+0.10 to +0.43) | 1.4, 4.9 |  |  |

### View

| Set | pictures | fine-tuned: rank correlation (90 %) | nearest third, farthest third, % | stock: rank correlation (90 %) | nearest, farthest third, % |
|---|---|---|---|---|---|
| Pulisic, 36 hand-marked | 36 | +0.18 (-0.16 to +0.48) | 4.8, 3.9 | -0.11 (-0.41 to +0.20) | 24.0, 19.0 |
| Pulisic, front view | 31 | +0.69 (+0.31 to +0.81) | 2.1, 5.7 | +0.72 (+0.37 to +0.82) | 3.8, 16.0 |
| Lamine Yamal, 44 pictures | 44 | +0.14 (-0.13 to +0.40) | 1.2, 2.6 | +0.04 (-0.23 to +0.31) | 2.1, 3.3 |
| motion frames, yamal | 58 | +0.18 (-0.06 to +0.39) | 2.0, 3.6 |  |  |
| motion frames, pulisic | 42 | +0.21 (-0.02 to +0.40) | 1.3, 3.1 |  |  |
| motion frames, ronaldo | 9 | +0.13 (-0.96 to +0.89) | 3.4, 4.1 |  |  |
| motion frames, seriea | 9 | -0.55 (-0.95 to +0.19) | 1.4, 1.0 |  |  |
| motion frames, bellingham | 22 | +0.32 (-0.03 to +0.61) | 3.6, 5.5 |  |  |
| motion frames, debruyne | 9 | +0.15 (-1.00 to +0.58) | 11.5, 1.6 |  |  |
| **the three with stock, ranked within each** | 111 | +0.31 (+0.10 to +0.44) | 2.7, 3.9 | +0.18 (-0.01 to +0.32) | 9.9, 12.0 |
| **all motion frames, ranked within each clip** | 149 | +0.16 (-0.01 to +0.28) | 2.7, 3.5 |  |  |

### Pose + view, mirror image counts as equal

| Set | pictures | fine-tuned: rank correlation (90 %) | nearest third, farthest third, % | stock: rank correlation (90 %) | nearest, farthest third, % |
|---|---|---|---|---|---|
| Pulisic, 36 hand-marked | 36 | +0.34 (+0.03 to +0.62) | 3.4, 4.2 | +0.29 (-0.04 to +0.54) | 19.3, 28.3 |
| Pulisic, front view | 31 | +0.55 (-0.00 to +0.81) | 2.2, 4.6 | +0.80 (+0.37 to +0.93) | 3.3, 16.9 |
| Lamine Yamal, 44 pictures | 44 | +0.29 (+0.03 to +0.51) | 1.2, 2.2 | +0.33 (+0.08 to +0.54) | 1.6, 3.9 |
| motion frames, yamal | 58 | +0.34 (+0.01 to +0.59) | 1.1, 6.2 |  |  |
| motion frames, pulisic | 42 | +0.37 (+0.18 to +0.54) | 1.6, 2.4 |  |  |
| motion frames, ronaldo | 9 | +0.02 (-0.73 to +0.82) | 3.0, 3.1 |  |  |
| motion frames, seriea | 9 | -0.18 (-0.68 to +0.73) | 1.4, 1.4 |  |  |
| motion frames, bellingham | 22 | +0.47 (+0.07 to +0.80) | 1.7, 8.0 |  |  |
| motion frames, debruyne | 9 | +0.45 (-0.36 to +1.00) | 1.4, 17.5 |  |  |
| **the three with stock, ranked within each** | 111 | +0.38 (+0.16 to +0.52) | 2.2, 3.5 | +0.45 (+0.26 to +0.57) | 7.9, 15.6 |
| **all motion frames, ranked within each clip** | 149 | +0.33 (+0.16 to +0.46) | 1.5, 5.6 |  |  |

### CLIP on the crop

| Set | pictures | fine-tuned: rank correlation (90 %) | nearest third, farthest third, % | stock: rank correlation (90 %) | nearest, farthest third, % |
|---|---|---|---|---|---|
| Pulisic, 36 hand-marked | 36 | +0.22 (-0.11 to +0.45) | 1.0, 3.4 | -0.19 (-0.52 to +0.22) | 24.3, 14.7 |
| Pulisic, front view | 31 | +0.06 (-0.22 to +0.35) | 4.4, 3.6 | -0.18 (-0.45 to +0.27) | 15.6, 7.9 |
| Lamine Yamal, 44 pictures | 44 | -0.51 (-0.69 to -0.28) | 1.8, 0.8 | -0.57 (-0.73 to -0.37) | 3.4, 1.1 |
| motion frames, yamal | 58 | -0.19 (-0.40 to +0.08) | 6.8, 1.2 |  |  |
| motion frames, pulisic | 42 | -0.06 (-0.33 to +0.16) | 2.1, 2.0 |  |  |
| motion frames, ronaldo | 9 | +0.60 (+0.20 to +0.95) | 1.6, 4.3 |  |  |
| motion frames, seriea | 9 | -0.08 (-0.68 to +0.36) | 1.5, 1.4 |  |  |
| motion frames, bellingham | 22 | +0.50 (+0.06 to +0.71) | 1.2, 4.0 |  |  |
| motion frames, debruyne | 9 | +0.28 (-0.67 to +1.00) | 11.4, 7.4 |  |  |
| **the three with stock, ranked within each** | 111 | -0.12 (-0.26 to +0.03) | 2.3, 2.5 | -0.34 (-0.47 to -0.14) | 13.7, 7.5 |
| **all motion frames, ranked within each clip** | 149 | +0.03 (-0.12 to +0.17) | 4.3, 2.4 |  |  |

### Is it our training set?

| Embedding | fine-tuned miss and distance to training | ... to pictures never trained on | ... to training, stock miss held equal (90 %) |
|---|---|---|---|
| pose | +0.45 | +0.34 | +0.28 (+0.11 to +0.43) |
| pose, mirror image counts as equal | +0.46 | +0.27 | +0.29 (+0.12 to +0.45) |
| view | +0.31 | +0.11 | +0.25 (+0.07 to +0.38) |
| pose + view | +0.34 | +0.32 | +0.17 (-0.02 to +0.37) |
| pose + view, mirror image counts as equal | +0.38 | +0.25 | +0.18 (+0.00 to +0.37) |
| CLIP on the crop | -0.12 | +0.02 | +0.10 (-0.09 to +0.21) |

- The middle column measures distance to Ronaldo's test set and Vinícius instead, 101 pictures that no weight was learned from. For pose it predicts nearly as well.
- The last column is the most that can be blamed on our training set. It is an upper limit: one stock model's miss is a noisy measure of how hard a picture is.
- The mirror makes no clear difference.

## D. What to label next

`label_next.json`, 30 crops by pose + view (mirror counts as equal), chosen one at a time, the farthest first; each choice then counts as covered. Pool: 95 crops, frames more than 2 from any training or held-out picture.

| Clip | Yamal | Bellingham | De Bruyne | Ronaldo | Pulisic | Vinícius | Serie A |
|---|---|---|---|---|---|---|---|
| chosen | 14 | 7 | 4 | 2 | 1 | 1 | 1 |
| in the pool | 43 | 24 | 11 | 4 | 1 | 1 | 11 |

- **The 14 of Lamine Yamal are marked `ends_the_unseen_test`.** Training on them would end the only test on an unseen kick. Without them 16 are left.
- Looked at: at least one is another player (Serie A 4580, a goalkeeper), two Ronaldo crops are badly blurred, and some of the same shot are still alike. A person must check the list.

## Limits

- Two held-out kicks with both models' misses. Six motion clips, four of them with 9 to 22 frames.
- The descriptor needs joints first. Where ViTPose is wrong the distance is wrong too, and where it is also the reference, the miss as well. The hand-marked set is free of the second problem.
- The descriptor of training pictures comes from labels, that of the others from ViTPose.
- Chosen by hand, not tuned: 10 clusters, weights, the 0.3 limit (first 0.5, lowered before any correlation was looked at, because 6 of the 36 hand-marked pictures dropped out).
- Many comparisons were made; single rows with 9 pictures say nothing.
