# One body fitted to all of the model's 2D joints (fit_kick)

'ours' = scene/kick.json, fitted to by-eye marks; it is NOT ground truth. Neither it nor any mark is used in the fit; both are read only afterwards. (Upstream, the picture crops sent to the model were cut around our body, so the chain as a whole is not fully independent of it.) Cells: median (p90).

## Verdict (written after looking at sheet.jpg; describes the run of 2026-12-21)

- Bones and the 23-32 m/s artefacts are fixed. The boot at -6 is fixed, on data (side + front agree; live rejected).
- The boot at -4 and -2 is still WRONG. In the front picture the blurred boot is plainly visible and the fit is not on it. At -4 one view (side) is kept, so depth comes from the prior. At -2 live and front agree with each other on a wrong place, and the rule rejected the side ankle, which by the marks was the right one (3 px).
- So the peak speed (ankle 13.7, toe 15.4 at -2..0) is not a measurement: its interval starts at the wrong -2 position. The formal sd in section 3 does not cover this.
- The jerk prior lands closer to ours and to the marks at -6..-2, but was not adopted: the hidden-foot test, which uses no reference, does not favour it, and choosing it for its score here would be tuning on the answer.

## 1. Bone lengths

Spread over the 31 moments (sd, % of the length); constancy after the fit is imposed, not discovered. Lengths themselves have no outside prior.

| bone | tri sd | fit sd | ours sd | tri mean cm | fit mean cm | ours mean cm |
|---|---|---|---|---|---|---|
| upper_arm | 8.4% | 0.1% | 4.2% | 27.7 | 27.7 | 26.9 |
| forearm | 15.9% | 0.2% | 4.0% | 25.6 | 24.9 | 24.9 |
| thigh | 7.4% | 0.1% | 2.3% | 40.9 | 41.1 | 39.3 |
| shank | 11.4% | 0.1% | 4.0% | 39.5 | 39.4 | 35.2 |
| foot | 11.8% | 0.1% | 5.8% | 19.6 | 19.1 | 20.0 |
| shoulder_width | 9.0% | 0.9% | 17.9% | 32.9 | 33.5 | 30.9 |
| hip_width | 9.3% | 1.8% | 5.4% | 15.6 | 15.1 | 14.9 |
| head-neck | 8.6% | 3.6% | 3.3% | 13.4 | 13.4 | 14.3 |
| spine (neck-hip mid) | 5.7% | 0.7% | 0.7% | 55.5 | 56.9 | 60.1 |

Fitted shared lengths, cm: left_shoulder-left_elbow 27.8, right_shoulder-right_elbow 27.7, left_elbow-left_wrist 25.0, right_elbow-right_wrist 24.8, left_hip-left_knee 40.9, right_hip-right_knee 41.3, left_knee-left_ankle 39.8, right_knee-right_ankle 39.0, left_ankle-left_toe 19.0, right_ankle-right_toe 19.2, head-neck 13.4, neck-left_shoulder 17.3, neck-right_shoulder 17.2, neck-left_hip 56.9, neck-right_hip 57.8, left_shoulder-right_shoulder 33.5, left_hip-right_hip 15.1

## 2. Distance to ours, cm

| group | tri | fit |
|---|---|---|
| head_neck | 4.0 (7.5) | 3.9 (5.2) |
| shoulders | 5.1 (8.9) | 4.5 (8.5) |
| elbows | 5.8 (17.6) | 6.3 (15.7) |
| wrists | 5.4 (22.9) | 5.8 (23.7) |
| hips | 5.0 (9.6) | 4.4 (7.9) |
| knees | 6.1 (12.7) | 5.8 (10.7) |
| ankles | 5.5 (19.5) | 5.1 (11.3) |
| toes | 8.7 (21.6) | 9.5 (20.1) |
| arms (sho+elb+wri) | 5.3 (17.7) | 5.1 (16.0) |
| legs/feet (knee+ank+toe) | 6.9 (17.3) | 6.4 (14.2) |
| all 16 joints | 5.4 (15.7) | 5.1 (13.6) |
| all joints, upright | 3.9 (13.0) | 3.6 (12.9) |
| all joints, airborne_inverted | 5.6 (16.3) | 5.2 (13.2) |
| all joints, ground | 7.6 (20.6) | 7.2 (18.2) |

Kicking foot, each moment (cm from ours): 

| offset | ankle tri | ankle fit | toe tri | toe fit | knee tri | knee fit |
|---|---|---|---|---|---|---|
| -10 | 4 | 4 | 5 | 5 | 5 | 3 |
| -8 | 6 | 6 | 4 | 3 | 6 | 6 |
| -6 | 58 | 6 | 84 | 13 | 11 | 10 |
| -4 | 70 | 16 | 101 | 43 | 9 | 7 |
| -2 | 22 | 25 | 37 | 38 | 14 | 7 |
| +0 | 5 | 6 | 9 | 10 | 3 | 5 |
| +2 | 21 | 15 | 32 | 29 | 8 | 12 |
| +4 | 7 | 4 | 16 | 15 | 8 | 8 |
| +6 | 13 | 8 | 16 | 14 | 7 | 7 |
| +8 | 20 | 15 | 16 | 14 | 8 | 8 |
| +10 | 5 | 5 | 8 | 8 | 17 | 7 |

## 3. Kicking foot speed, m/s

| interval | ankle tri | ankle fit | ankle ours | toe tri | toe fit | toe ours | fit sd ankle / toe |
|---|---|---|---|---|---|---|---|
| -12..-10 | 5.9 | 6.2 | 6.1 | 5.7 | 5.9 | 5.4 | 1.1 / 1.2 |
| -10..-8 | 8.0 | 8.0 | 8.3 | 8.7 | 8.7 | 8.8 | 1.0 / 1.3 |
| -8..-6 | 23.0 | 8.8 | 8.7 | 30.5 | 11.4 | 12.0 | 1.0 / 1.3 |
| -6..-4 | 22.3 | 9.4 | 9.5 | 31.9 | 13.5 | 13.2 | 1.3 / 1.4 |
| -4..-2 | 16.7 | 7.6 | 9.7 | 21.1 | 10.9 | 13.8 | 1.0 / 1.3 |
| -2..+0 | 12.3 | 13.7 | 9.9 | 16.2 | 15.4 | 14.0 | 0.8 / 1.0 |
| +0..+2 | 5.2 | 3.1 | 4.5 | 9.2 | 8.0 | 6.0 | 0.9 / 1.4 |
| +2..+4 | 5.1 | 5.7 | 3.4 | 6.1 | 5.4 | 4.6 | 1.1 / 1.0 |
| +4..+6 | 3.7 | 2.9 | 3.0 | 4.8 | 3.6 | 4.1 | 0.8 / 1.0 |
| +6..+8 | 4.0 | 3.6 | 3.2 | 3.5 | 3.8 | 4.0 | 0.9 / 1.0 |
| +8..+10 | 4.2 | 3.7 | 3.3 | 5.1 | 4.4 | 4.5 | 1.2 / 1.4 |

Peak within 6 frames of contact:

| body | ankle | toe |
|---|---|---|
| tri | 22.3 @ -5 | 31.9 @ -5 |
| fit | 13.7 @ -1 | 15.4 @ -1 |
| ours | 9.9 @ -1 | 14.0 @ -1 |

ankle: peak over posterior draws 5/50/95 %: 12.4 / 13.7 / 15.1 (this assumes the kept 2D is right)

toe: peak over posterior draws 5/50/95 %: 14.3 / 15.6 / 17.3 (this assumes the kept 2D is right)

### Is the foot at -6..-2 data or prior?

'without' = same fit with every foot observation at -6, -4, -2 deleted: only the other moments, the knee, the bone lengths and smoothness place it.

| joint, offset | kept views | error of each view's 2D from the fit, px (loo sd) | sd of fit cm | sd without cm | fit moved from 'without' cm | 'without' to ours cm | fit to ours cm |
|---|---|---|---|---|---|---|---|
| ankle -8 | live+side+front | live 2 (0.6), side 2 (0.8), front 1 (0.3) | 4.3 | - | - | - | 6 |
| ankle -6 | side+front | live 39 (11.0) REJECTED, side 2 (0.7), front 1 (0.4) | 4.6 | 16.6 | 12 | 8 | 6 |
| ankle -4 | side | live 26 (5.8) REJECTED, side 1 (0.8), front 38 (5.7) REJECTED | 6.6 | 21.1 | 28 | 13 | 16 |
| ankle -2 | live+front | live 4 (1.7), side 16 (4.5) REJECTED, front 6 (1.3) | 4.7 | 16.7 | 37 | 13 | 25 |
| ankle +0 | live+side+front | live 5 (1.9), side 4 (1.6), front 12 (2.3) | 4.5 | - | - | - | 6 |
| ankle +2 | side+front | live 12 (4.4) REJECTED, side 7 (2.6), front 11 (2.3) | 5.3 | - | - | - | 15 |
| toe -8 | live+side+front | live 3 (1.1), side 2 (0.8), front 4 (1.2) | 4.8 | - | - | - | 3 |
| toe -6 | side+front | live 50 (11.7) REJECTED, side 3 (1.8), front 10 (2.3) | 5.7 | 25.5 | 14 | 21 | 13 |
| toe -4 | side | live 24 (5.7) REJECTED, side 1 (0.9), front 37 (5.4) REJECTED | 7.6 | 31.5 | 26 | 34 | 43 |
| toe -2 | live+side+front | live 7 (2.5), side 9 (3.8), front 6 (1.5) | 5.7 | 25.5 | 32 | 31 | 38 |
| toe +0 | live+side+front | live 6 (2.0), side 3 (1.3), front 16 (2.9) | 5.7 | - | - | - | 10 |
| toe +2 | side+front | live 20 (5.3) REJECTED, side 2 (1.0), front 4 (1.1) | 5.4 | - | - | - | 29 |

## 4. Against the by-eye boot marks (foot_dense.json), px

Placed by eye by an AI agent; blurred boots have 1 sd of 3-9 px. ours was FITTED to these marks, so its column is not independent. 'without' as in section 3. Median / max.

| marks | n | model2d | tri | fit | without | ours |
|---|---|---|---|---|---|---|
| ankle+toe -6..-2 | 18 | 30 / 67 | 36 / 143 | 14 / 58 | 15 / 52 | 4 / 10 |
| ankle+toe -6 | 6 | 11 / 60 | 43 / 66 | 7 / 10 | 13 / 25 | 5 / 6 |
| ankle+toe -4 | 6 | 39 / 67 | 47 / 143 | 16 / 58 | 19 / 49 | 3 / 4 |
| ankle+toe -2 | 6 | 30 / 50 | 24 / 51 | 26 / 53 | 16 / 52 | 6 / 10 |
| ankle+toe -6..-2 live | 6 | 42 / 60 | 42 / 59 | 21 / 29 | 12 / 21 | 3 / 7 |
| ankle+toe -6..-2 side | 6 | 9 / 13 | 13 / 66 | 11 / 14 | 14 / 19 | 4 / 7 |
| ankle+toe -6..-2 front | 6 | 34 / 67 | 41 / 143 | 25 / 58 | 24 / 52 | 5 / 10 |
| ankle+toe, other marked moments | 34 | 6 / 30 | 6 / 29 | 6 / 24 | 5 / 24 | 3 / 12 |
| knee, all | 26 | 6 / 20 | 6 / 19 | 6 / 15 | 6 / 15 | 4 / 10 |

| offset | view | joint | model2d | tri | fit | without | ours | model 2D kept? |
|---|---|---|---|---|---|---|---|---|
| -6 | front | right_ankle | 3 | 4 | 5 | 12 | 6 | yes |
| -6 | front | right_toe | 15 | 16 | 8 | 25 | 6 | yes |
| -6 | live | right_ankle | 42 | 42 | 6 | 3 | 4 | rejected |
| -6 | live | right_toe | 60 | 59 | 10 | 13 | 0 | rejected |
| -6 | side | right_ankle | 3 | 44 | 3 | 7 | 1 | yes |
| -6 | side | right_toe | 7 | 66 | 10 | 14 | 6 | yes |
| -4 | front | right_ankle | 37 | 98 | 15 | 22 | 3 | rejected |
| -4 | front | right_toe | 67 | 143 | 58 | 49 | 3 | rejected |
| -4 | live | right_ankle | 42 | 41 | 17 | 8 | 4 | rejected |
| -4 | live | right_toe | 53 | 53 | 29 | 21 | 2 | rejected |
| -4 | side | right_ankle | 11 | 12 | 10 | 10 | 3 | yes |
| -4 | side | right_toe | 13 | 13 | 14 | 18 | 4 | yes |
| -2 | front | right_ankle | 31 | 32 | 34 | 15 | 4 | yes |
| -2 | front | right_toe | 50 | 51 | 53 | 52 | 10 | yes |
| -2 | live | right_ankle | 28 | 20 | 25 | 10 | 7 | yes |
| -2 | live | right_toe | 32 | 28 | 28 | 16 | 2 | yes |
| -2 | side | right_ankle | 3 | 8 | 13 | 14 | 5 | rejected |
| -2 | side | right_toe | 11 | 12 | 11 | 19 | 7 | yes |

## 5. Hip height

Max, m: tri 1.02 @ +0, fit 1.01 @ +0, ours 1.05 @ +2. fit minus ours: median -1 cm, worst 7 cm.

| offset | -30 | -26 | -22 | -18 | -14 | -10 | -6 | -2 | +2 | +6 | +10 | +14 | +18 | +22 | +26 | +30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tri | 0.66 | 0.66 | 0.64 | 0.68 | 0.79 | 0.92 | 0.98 | 0.98 | 1.01 | 0.89 | 0.76 | 0.69 | 0.52 | 0.33 | 0.14 | 0.08 |
| fit | 0.66 | 0.66 | 0.64 | 0.68 | 0.80 | 0.92 | 0.98 | 0.99 | 1.00 | 0.92 | 0.80 | 0.69 | 0.53 | 0.34 | 0.15 | 0.08 |
| ours | 0.65 | 0.65 | 0.64 | 0.69 | 0.82 | 0.95 | 1.02 | 1.03 | 1.05 | 0.98 | 0.84 | 0.69 | 0.52 | 0.31 | 0.12 | 0.11 |

Lowest joint in the fit: -2 cm (no ground constraint used); ours 0 cm.

## 6. Rejected observations

64 of 1488 (4.3%); per view: live 50, side 4, front 10. Kept residuals: per-axis rms 0.71 of the assumed sd.

- head: +18 live (17 px, 5.0 sd), +20 live (33 px, 9.3 sd), +22 live (16 px, 4.5 sd)
- neck: +20 live (16 px, 4.6 sd)
- right_shoulder: +18 live (14 px, 4.3 sd), +20 live (34 px, 9.5 sd), +22 live (14 px, 4.1 sd)
- left_elbow: -18 live (17 px, 7.0 sd), +20 live (50 px, 15.0 sd), +24 live (14 px, 5.1 sd), +30 live (17 px, 4.8 sd)
- right_elbow: +18 live (29 px, 8.1 sd), +20 live (29 px, 10.0 sd), +22 live (18 px, 5.3 sd)
- left_wrist: -18 live (32 px, 8.8 sd), +20 live (33 px, 12.1 sd), +22 live (16 px, 4.1 sd), +24 live (25 px, 6.0 sd), +30 live (16 px, 4.3 sd)
- right_wrist: +14 live (25 px, 6.7 sd), +18 live (27 px, 7.4 sd), +20 live (46 px, 11.8 sd), +22 live (12 px, 4.3 sd), +30 front (61 px, 7.8 sd)
- left_hip: +20 live (41 px, 12.3 sd)
- right_hip: +20 live (29 px, 8.7 sd)
- left_knee: +2 side (23 px, 6.2 sd), +8 live (28 px, 8.3 sd), +10 live (26 px, 7.3 sd), +14 live (36 px, 10.8 sd), +20 live (31 px, 9.1 sd)
- left_ankle: +2 side (34 px, 8.5 sd), +2 front (23 px, 4.7 sd), +4 live (17 px, 7.1 sd), +6 live (28 px, 9.6 sd), +8 live (13 px, 4.2 sd), +10 front (28 px, 4.1 sd), +14 live (36 px, 11.5 sd), +18 front (39 px, 6.3 sd), +20 live (45 px, 11.7 sd)
- right_ankle: -6 live (39 px, 11.0 sd), -4 live (26 px, 5.8 sd), -4 front (38 px, 5.7 sd), -2 side (16 px, 4.5 sd), +2 live (12 px, 4.4 sd), +10 front (106 px, 16.0 sd), +14 live (37 px, 10.1 sd), +30 live (21 px, 5.6 sd)
- left_toe: +2 side (39 px, 9.7 sd), +2 front (45 px, 5.9 sd), +4 live (33 px, 8.7 sd), +6 live (44 px, 11.0 sd), +8 live (17 px, 4.7 sd), +10 live (18 px, 4.8 sd), +14 live (51 px, 14.5 sd), +18 front (35 px, 5.8 sd), +20 live (32 px, 10.0 sd)
- right_toe: -6 live (50 px, 11.7 sd), -4 live (24 px, 5.7 sd), -4 front (37 px, 5.4 sd), +2 live (20 px, 5.3 sd), +10 front (125 px, 16.2 sd), +14 live (41 px, 10.1 sd), +30 live (26 px, 6.2 sd)

## 7. Sensitivity

Smoothness: allowed acceleration (1 sd) is 200 m/s^2 for ankles, 250 toes, 100 knees/elbows, 50 trunk. A boot at 14 m/s on a 0.9 m arc needs 14^2/0.9 = 218 m/s^2 just to turn, and 0 to 14 m/s in 8 frames another 105, so a real kick costs about 1 sd. x3 looser = 600, x1/3 = 67.

| fit | peak ankle | peak toe | median dist to ours, all cm | ankle+toe -6..-2 to ours cm | marks -6..-2 px | foot at -6..-2 moved from main fit cm | rejected |
|---|---|---|---|---|---|---|---|
| **main** | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| smooth x1/3 (stiffer) | 10.1 @ -3 | 12.7 @ -5 | 5.1 | 17 | 9 / 47 | 11 | 75 |
| smooth x3 (looser) | 16.6 @ -5 | 24.9 @ -5 | 5.2 | 33 | 16 / 132 | 19 | 61 |
| jerk instead of acceleration | 10.2 @ -3 | 13.7 @ -3 | 5.0 | 10 | 8 / 34 | 14 | 73 |
| 2D noise 2 % | 15.0 @ -1 | 18.6 @ -1 | 5.0 | 22 | 15 / 63 | 3 | 114 |
| 2D noise 4 % | 12.1 @ -1 | 15.1 @ -5 | 5.2 | 19 | 14 / 55 | 3 | 42 |
| without live | 9.5 @ -5 | 13.7 @ -5 | 5.2 | 15 | 12 / 59 | 4 | 9 |
| without side | 13.2 @ -1 | 16.1 @ -1 | 6.9 | 36 | 26 / 62 | 18 | 48 |
| without front | 12.0 @ -1 | 15.8 @ -3 | 9.8 | 60 | 34 / 134 | 45 | 41 |
| no foot 2D at all at -6..-2 | 11.4 @ -5 | 14.6 @ -5 | 5.1 | 17 | 15 / 52 | 25 | 57 |
| foot start scrambled by 30 cm, #1 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #2 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #3 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #4 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #5 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #6 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #7 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |
| foot start scrambled by 30 cm, #8 | 13.7 @ -1 | 15.4 @ -1 | 5.1 | 21 | 14 / 58 | 0 | 64 |

Main fit from the two starting points, robust cost before rejection: {'tri': np.float64(2575.6072371748564), 'bridged': np.float64(2575.6072371748583)}.

Hidden-foot test (uses no reference): ankle and toe of one leg hidden in all views for 3 neighbouring moments where the 2D is good, then predicted. Error = distance to the full fit, cm; and to the hidden 2D, % of his height.

| smoothness | n | all, cm | where the joint moves > 6 m/s, cm | hidden 2D, % height |
|---|---|---|---|---|
| x1/3 | 288 | 5.2 (15.9) | 6.0 (22.6) (n=101) | 4.1 (10.4) |
| x1 | 288 | 4.6 (13.5) | 4.6 (19.8) (n=101) | 3.9 (9.5) |
| x3 | 288 | 4.7 (13.8) | 4.8 (19.4) (n=101) | 4.0 (9.6) |
| jerk x1 | 288 | 5.2 (16.1) | 4.9 (24.0) (n=101) | 4.0 (11.0) |
