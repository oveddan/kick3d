# Why does v5 swap left and right on players seen from behind?

**Neither suspect explains it. Few labels are swapped (6 found in the 35 pictures 3D can settle), and pictures from behind are not rare (102 of the 281 trained on).** The face labels were checked next, and are not the cause either (last section).

No training and no uploads. Hosted stock model on all 321 pictures; the rest is arithmetic (`sides_all.py`, `view3d.py`). "Training pictures" here are the 281 trained on plus the 40 Vinícius ones used for validation.

## Per clip

| | Serie A | Bellingham | De Bruyne | Vinícius | Pulisic | Ronaldo | All |
|---|---|---|---|---|---|---|---|
| Pictures | 95 | 80 | 48 | 40 | 29 | 29 | 321 |
| From behind, by the view rule | 5 | 23 | 14 | 0 | 18 | 11 | 71 |
| of those, player upright | 5 | 15 | 14 | 0 | 5 | 6 | 45 |
| From the front | 41 | 23 | 15 | 22 | 1 | 5 | 107 |
| Side-on or unclear | 47 | 33 | 19 | 18 | 10 | 13 | 140 |
| Kicker not found by stock | 2 | 1 | 0 | 0 | 0 | 0 | 3 |
| From behind, by the label's own sides | 8 | 42 | 22 | 0 | 20 | 10 | 102 |
| Label against stock: whole body swapped | 3 of 93 | 5 of 79 | 1 of 48 | 1 of 40 | 1 of 29 | 2 of 29 | 13 of 318 |
| Label against stock: arms or legs only | 5 | 13 | 5 | 1 | 5 | 3 | 32 |
| Label against the view | 1 of 46 | 5 of 46 | 3 of 29 | 0 of 22 | 2 of 19 | 3 of 16 | 14 of 178 |
| Label against 3D: whole body swapped | - | - | - | - | 0 of 19 | 3 of 16 | 3 of 35 |
| Label against 3D: legs only | - | - | - | - | 1 of 19 | 2 of 16 | 3 of 35 |

"Swapped" means the other side's names fit at least 30% better.

## The view rule, and how far to trust it

Side-on: shoulders and hips together narrower than 0.2 of the trunk. Otherwise from behind if stock's mean confidence in nose and eyes is under 0.3, from the front if over 0.7, unclear between. It uses no left or right name from the labels.

- Checked against the 3D body on 20 pictures of Pulisic and Ronaldo: it decided 10 and got 8 right. On all 35 that 3D can settle: decided 18, 15 right. Upright players only: 8 of 8, all from behind.
- So it is weak on overhead kicks, and unchecked on the other four clips.
- 3 of its 14 disagreements with the labels can be settled by 3D. The label was right in all 3. Do not read the 14 as label errors.

## What 3D says

- Six swaps, listed in `sides_fix.json` (**6 pictures**, not applied): Ronaldo "behind" 1451, 1453, 1456 whole body; Ronaldo high wide 1169, pitch level 3174 and Pulisic low 3654 legs only. All are overhead kicks.
- 23 of the 58 Pulisic and Ronaldo pictures cannot be settled: no camera (Pulisic close-up 10, Ronaldo low 9) or no body at that moment (4).
- Pulisic's 3D sides were checked by hand. Ronaldo's come from five shots that agree, not from a person.
- 11 pictures where stock disagrees on the whole body cannot be settled. They are listed apart in the same file. Stock was the wrong one in both such cases that 3D could settle.

## Why the two suspects do not fit

- **Swapped labels:** v5 swaps 20 of 32 Yamal pictures from behind. Swaps this few, mostly in overhead kicks, are unlikely to teach that. Serie A, Bellingham, De Bruyne and Vinícius have no 3D check, so swaps that fool stock too would be missed.
- **Too few from behind:** v3 swapped 1 of 44 with fewer of them. By the labels' own sides, upright from behind: v3 39 of 203, v5 60 of 281. All from behind: v3 82, v5 102.
- The labels sent to Roboflow match ours: 1,926 points checked, 0 differ.

## The face was checked, and it is not that (2026-12-24)

v5 marks eyes and ears as visible in every picture, even when hidden; v3 mostly left them blank. Seven hosted runs tested this and more (`training/pose_finetunes/v6/README.md`). Yamal pictures swapped, of 44:

| v5 | v5 again | A: eyes and ears as v3 | B: A plus the 6 fixes | D: 17 joints, default start | C: RF-DETR Pose, 17 joints | F: 15 joints | G: 19 joints |
|---|---|---|---|---|---|---|---|
| 22 | 20 | 20 | 26 | 2 | 1 | 12 | 10 |

- Neither the face labels nor the six fixes help.
- C and D learned from B's pictures and side labels and hardly swap. So the labels alone do not cause it.
- The swaps come with the extra joints or with our own starting weights. Which of the two is not known. v3 had both and swapped 1, so the seven-clip data plays a part too.
