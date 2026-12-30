# Kicking foot: is the outline hiding the blurred leg from the body model? (issue #15)

18 pictures (offsets -8, -6, -4, -2, 0, +2 x live, side, front), 5 new variants each = 90 calls, $1.80 estimated at $0.02 per call (`cost.log`). One clip, one run per picture.

## Verdict

**Not shown.** The outline does leave the boot out in 4 of the 9 bad pictures, but covering the boot with the mask did not bring the model's foot onto it (one call per picture and variant). The cause is not isolated: blur, the pose, the crop and call-to-call chance were not separated.

- **Outline omits the boot in 4 of 9**: live -6 (toe mark 14 px outside) and front -6, -4, -2 (ankle 28-37 px, toe 51-62 px outside). In side -6 and side -2 it only clips the boot (4 and 2 px). In live -4, live -2 and side -4 the marks are inside or within 1 px.
- **Omitted but right**: front -6. With the original mask the ankle is 3 px and the toe 15 px from the marks, although the boot is far outside the mask. So the mask does not blind the model completely.
- **Included but wrong**: live -4 and live -2. The boot is inside the original outline and the model still misses by 28-53 px.
- **Oracle test**: D includes the boot in all 9 (its tube follows the hand-marked leg). On the 4 pictures where the original outline omits the boot, the median error is 40 px for D and 40 for A (B 53, C 34, E 28, F 44). Over all 9 it is 29 against 30, but 5 of those already had the boot inside or only clipped.
- Best is **E** (motion streak) in the **front view only**: -4 goes from 37/67 to 14/32 px (ankle/toe), -2 only from 31/50 to 25/48. Still not on the boot. D, with the same boot inside, gives 29/56 at -4, so part of E's gain may be chance; nothing was sent twice, so call-to-call noise is unknown.

## What the pictures show (sheet.jpg)

- live -6: every variant lays the right leg along the left leg, onto the wrong boot (about 42 / 61 px off).
- live -4, -2: the boot is folded over his own trunk or in front of the defender. The model draws the shin out over the defender, whatever the mask.
- side: within 19 px in every variant (median 9); the foot points the wrong way at -4.
- front -4, -2: a grey smear, detached from the body because the dark sock vanishes against the dark board. The model draws a foreshortened leg that stops near the knee. E stretches it part of the way at -4.
- F (no mask): in live, Pulisic is not among the returned people at -4, -2, 0 and +2 (4 of 6); the goalkeeper or defender comes back. Side and front return him in all 12. The 4 are left out of F's numbers. On the 7 bad pictures that remain F is at 15 px and A at 14; on the 7 controls both are at 10. So where he was returned, F's error is about the same as A's.

## 3D: read with care

- -6 toe drops from 84 to 10-13 cm in B-E, but the 2D barely changed (at most 5 px in any view). The three views disagree and the outlier rule now drops live instead of side for the toe. The ankle did not flip and stays about 60 cm off. This is a fragile rule, not a better foot. F flips it the other way (ankle 4, toe 85).
- -4: E 49 / 30 cm against A 70 / 101. E does best on the toe; C and D do better on the ankle (22, 25) but keep the toe about 98 cm off.
- -2: every variant stays 14-30 cm (ankle) and 33-47 cm (toe) off.

## Side effects

- B: at front -2 the kicking foot gets worse (31/50 to 61/78 px) and the left leg breaks (52 px worse); left leg also 35 px worse at live +2.
- C, D: other joints unchanged on median (within 0.1 px); worst single picture +1 and +5 px.
- E: arms +0.4 px on median, worst +8 px. Controls slightly worse in live (4/1 to 13/10 px at 0).
- side +2 has its legs labelled the wrong way round in every variant, A included.
- F: returns the wrong person in 4 of 6 live pictures. In the other 14 its other joints are close to A's (+0.3 px on median, worst +1), but the left foot is 42 px worse in one.

## Variants

- A: existing answers in `../out_kick`. B, C: outline dilated by 5% / 15% of his standing height in pixels (scale taken from our body).
- D: outline + tube of radius 10% of height round both legs of the hand-marked body. It uses the answer, so it is a test, not a method.
- E: outline + capsule on the strongest fast-moving blob near it, plus a joining capsule. Joints of ours are not used, only his pixel height for scale. **It worked in front -6, -4, -2 only.** In live -6, -4, -2 it caught the goalkeeper's arm and in the side view other players or a pitch line, so E is not a real test of the streak idea there. Its rules were tuned by looking at the masks (with the marks drawn on them), before any answer was seen.
- F: no mask; crop = a square with side 1.5 x the longer side of the outline's box, centred on it. The person with the most joints inside the outline is taken; below half he counts as the wrong person (the shares found are at most 0.19 or at least 0.75). F changes the crop and the mask together, so it says little about the mask alone.

## Caveats

18 pictures, 9 of them bad, neighbouring moments of one kick. Marks are by eye (3-9 px on blurred boots), and the hand-marked body was fitted to them. No repeat calls. Crops for A-E were cut around our body.

## Suggested next step

Do not change the mask in the chain on this evidence. For -6..-2 the foot needs another source, for example the boot smear itself as a 2D observation: the motion finder in E lands on it in the front view, where the model is worst. That needs its own test.

## Tables

### Model's right ankle / toe to the by-eye marks, px (* = legs labelled the wrong way round against the hand-marked body)

| picture | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| live -8 | 5 / 5 | 5 / 4 | 5 / 4 | 5 / 4 | 4 / 5 | 5 / 4 |
| side -8 | 6 / 2 | 6 / 2 | 7 / 2 | 6 / 3 | 6 / 2 | 6 / 3 |
| front -8 | 6 / 12 | 5 / 12 | 6 / 12 | 6 / 12 | 6 / 12 | 6 / 12 |
| live -6 | 42 / 60 | 44 / 63 | 44 / 61 | 43 / 61 | 42 / 61 | 43 / 61 |
| side -6 | 3 / 7 | 4 / 8 | 5 / 6 | 4 / 6 | 6 / 7 | 3 / 7 |
| front -6 | 3 / 15 | 3 / 14 | 3 / 12 | 5 / 10 | 5 / 10 | 3 / 15 |
| live -4 | 42 / 53 | 43 / 55 | 49 / 59 | 49 / 59 | 40 / 53 | wrong person |
| side -4 | 11 / 13 | 12 / 15 | 14 / 19 | 13 / 19 | 14 / 18 | 12 / 14 |
| front -4 | 37 / 67 | 34 / 63 | 22 / 46 | 29 / 56 | 14 / 32 | 29 / 56 |
| live -2 | 28 / 32 | 27 / 31 | 25 / 29 | 29 / 33 | 27 / 30 | wrong person |
| side -2 | 3 / 11 | 3 / 11 | 2 / 11 | 2 / 11 | 3 / 11 | 2 / 10 |
| front -2 | 31 / 50 | 61 / 78 | 25 / 55 | 37 / 53 | 25 / 48 | 45 / 66 |
| live +0 | 4 / 1 | 5 / 2 | 4 / 2 | 6 / 3 | 13 / 10 | wrong person |
| side +0 | 3 / 7 | 3 / 7 | 3 / 7 | 3 / 6 | 2 / 8 | 2 / 8 |
| front +0 | 14 / 13 | 18 / 16 | 9 / 11 | 11 / 10 | 11 / 13 | 15 / 14 |
| live +2 | 1 / 4 | 1 / 4 | 2 / 5 | 2 / 6 | 4 / 5 | wrong person |
| side +2 | 66 / 65* | 69 / 69* | 95 / 109* | 73 / 76* | 95 / 110* | 79 / 87* |
| front +2 | 30 / 23 | 28 / 19 | 27 / 19 | 44 / 39 | 32 / 24 | 32 / 25 |

### Medians over ankle+toe, px to marks (pictures where the target player was not returned are left out and counted)

| set | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| -6,-4,-2 live | 42 (max 60) | 44 (max 63) | 46 (max 61) | 46 (max 61) | 41 (max 61) | 52 (max 61); 2 of 3 wrong person |
| -6,-4,-2 side | 9 (max 13) | 9 (max 15) | 8 (max 19) | 9 (max 19) | 9 (max 18) | 9 (max 14) |
| -6,-4,-2 front | 34 (max 67) | 48 (max 78) | 23 (max 55) | 33 (max 56) | 19 (max 48) | 37 (max 66) |
| -6,-4,-2 all | 30 (max 67) | 29 (max 78) | 23 (max 61) | 29 (max 61) | 22 (max 61) | 15 (max 66); 2 of 9 wrong person |
| -6,-4,-2 all, only pictures where F returned him | 14 (max 67) | 15 (max 78) | 17 (max 61) | 16 (max 61) | 14 (max 61) | 15 (max 66) |
| controls live | 4 (max 5) | 4 (max 5) | 4 (max 5) | 5 (max 6) | 5 (max 13) | 5 (max 5); 2 of 3 wrong person |
| controls side | 7 (max 66) | 7 (max 69) | 7 (max 109) | 6 (max 76) | 7 (max 110) | 7 (max 87) |
| controls front | 14 (max 30) | 17 (max 28) | 12 (max 27) | 11 (max 44) | 12 (max 32) | 15 (max 32) |
| controls all | 6 (max 66) | 6 (max 69) | 6 (max 109) | 6 (max 76) | 9 (max 110) | 10 (max 87); 2 of 9 wrong person |
| controls all, only pictures where F returned him | 10 (max 66) | 9 (max 69) | 8 (max 109) | 8 (max 76) | 9 (max 110) | 10 (max 87) |
| 4 pictures whose boot the outline omits | 40 (max 67) | 53 (max 78) | 34 (max 61) | 40 (max 61) | 28 (max 61) | 44 (max 66) |

### Triangulated right ankle / toe to the hand-marked body, cm

| offset | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| -8 | 6 / 4 | 6 / 3 | 6 / 3 | 5 / 4 | 6 / 4 | 6 / 4 |
| -6 | 58 / 84 | 62 / 13 | 61 / 12 | 61 / 10 | 60 / 12 | 4 / 85 |
| -4 | 70 / 101 | 69 / 102 | 22 / 98 | 25 / 99 | 49 / 30 | 23 / 42 |
| -2 | 22 / 37 | 27 / 41 | 18 / 38 | 14 / 33 | 15 / 33 | 30 / 47 |
| +0 | 5 / 9 | 7 / 6 | 5 / 10 | 7 / 7 | 8 / 9 | 13 / 16 |
| +2 | 21 / 32 | 18 / 29 | 17 / 24 | 31 / 28 | 15 / 23 | 23 / 36 |

### Triangulated foot reprojected, px to marks (live, side, front; ankle/toe; - = view not used)

| offset | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| -8 | 4/6, 5/5, 7/11 | 4/6, 6/4, 7/10 | 5/6, 6/4, 7/11 | 4/6, 5/4, 7/10 | 4/6, 5/5, 6/11 | 4/6, 6/5, 7/10 |
| -6 | 42/59, 44/66, 4/16 | 44/10, 47/13, 3/13 | 44/9, 46/12, 4/11 | 43/8, 46/11, 5/9 | 42/9, 45/12, 5/9 | 6/60, 2/66, 4/16 |
| -4 | 41/53, 12/13, 98/143 | 42/55, 14/15, 97/144 | 20/57, 11/21, 21/136 | 22/57, 14/20, 28/139 | 40/25, 36/21, 14/31 | -, 10/24, 28/56 |
| -2 | 20/28, 8/12, 32/51 | 23/29, 10/11, 39/58 | 18/27, 3/12, 25/56 | 16/26, 3/13, 19/45 | 17/25, 3/12, 21/48 | -, 14/13, 44/66 |
| +0 | 5/5, 6/9, 4/7 | 5/5, 6/9, 6/5 | 5/5, 6/9, 2/10 | 5/5, 6/8, 4/7 | 8/6, 7/9, 1/10 | -, 13/18, 14/12 |
| +2 | 17/26, 16/22, 29/22 | 14/24, 14/20, 25/18 | 13/20, 13/16, 23/12 | 23/24, 22/18, 43/22 | 11/18, 10/16, 21/8 | -, 18/26, 31/24 |

### Side effects: 13 joints other than the right knee/ankle/toe

| measure | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| median px to hand body, all 13 (median over 18, F over 14; paired change from A) | 4.5 (+0.0, worst +0) | 5.1 (+0.3, worst +3) | 4.3 (-0.1, worst +1) | 4.4 (+0.0, worst +5) | 5.0 (+0.1, worst +3) | 4.8 (+0.3, worst +1) |
| arms px (median over 18, F over 14; paired change from A) | 4.7 (+0.0, worst +0) | 4.8 (+0.2, worst +3) | 4.3 (-0.1, worst +1) | 4.7 (-0.1, worst +4) | 5.6 (+0.4, worst +8) | 5.1 (+0.3, worst +2) |
| left ankle+toe px (median over 18, F over 14; paired change from A) | 5.7 (+0.0, worst +0) | 5.8 (+0.3, worst +52) | 6.0 (-0.0, worst +5) | 5.1 (+0.2, worst +4) | 6.6 (-0.1, worst +16) | 5.5 (+0.1, worst +42) |
| 3D cm, 13 joints, median of 6 moments | 5.4 | 5.6 | 5.4 | 6.0 | 5.6 | 5.7 |

F, people returned and share of joints inside the outline: live_-008: {'n': 3, 'inside_outline': [0.12, 0.94, 0.06], 'wrong_person': False, 'same_as_centre_pick': True}; live_-006: {'n': 3, 'inside_outline': [0.12, 1.0, 0.06], 'wrong_person': False, 'same_as_centre_pick': True}; live_-004: {'n': 1, 'inside_outline': [0.12], 'wrong_person': True, 'same_as_centre_pick': True}; live_-002: {'n': 1, 'inside_outline': [0.06], 'wrong_person': True, 'same_as_centre_pick': True}; live_+000: {'n': 3, 'inside_outline': [0.12, 0.12, 0.12], 'wrong_person': True, 'same_as_centre_pick': False}; live_+002: {'n': 2, 'inside_outline': [0.12, 0.19], 'wrong_person': True, 'same_as_centre_pick': True}; side_-008: {'n': 3, 'inside_outline': [0.06, 1.0, 0.12], 'wrong_person': False, 'same_as_centre_pick': True}; side_-006: {'n': 3, 'inside_outline': [0.06, 0.94, 0.06], 'wrong_person': False, 'same_as_centre_pick': True}; side_-004: {'n': 3, 'inside_outline': [0.06, 0.94, 0.06], 'wrong_person': False, 'same_as_centre_pick': True}; side_-002: {'n': 3, 'inside_outline': [0.06, 0.94, 0.06], 'wrong_person': False, 'same_as_centre_pick': True}; side_+000: {'n': 3, 'inside_outline': [0.0, 1.0, 0.12], 'wrong_person': False, 'same_as_centre_pick': True}; side_+002: {'n': 3, 'inside_outline': [0.0, 0.81, 0.19], 'wrong_person': False, 'same_as_centre_pick': True}; front_-008: {'n': 1, 'inside_outline': [0.94], 'wrong_person': False, 'same_as_centre_pick': True}; front_-006: {'n': 1, 'inside_outline': [0.88], 'wrong_person': False, 'same_as_centre_pick': True}; front_-004: {'n': 1, 'inside_outline': [0.81], 'wrong_person': False, 'same_as_centre_pick': True}; front_-002: {'n': 1, 'inside_outline': [0.75], 'wrong_person': False, 'same_as_centre_pick': True}; front_+000: {'n': 1, 'inside_outline': [0.88], 'wrong_person': False, 'same_as_centre_pick': True}; front_+002: {'n': 1, 'inside_outline': [1.0], 'wrong_person': False, 'same_as_centre_pick': True}

Dropped views / flips at -6..-2: A-6: {'right_ankle': 'side', 'right_toe': 'side'} {'legs': [], 'arms': []} []; A-4: {'right_ankle': 'front', 'right_toe': 'front'} {'legs': [], 'arms': []} []; A-2: {} {'legs': [], 'arms': []} []; B-6: {'right_ankle': 'side', 'right_toe': 'live'} {'legs': [], 'arms': []} []; B-4: {'right_ankle': 'front', 'right_toe': 'front'} {'legs': [], 'arms': []} []; B-2: {'left_ankle': 'front', 'left_toe': 'front'} {'legs': [], 'arms': []} []; C-6: {'right_ankle': 'side', 'right_toe': 'live'} {'legs': [], 'arms': []} []; C-4: {'right_knee': 'live', 'right_ankle': 'live', 'right_toe': 'front'} {'legs': [], 'arms': []} []; C-2: {} {'legs': [], 'arms': []} []; D-6: {'right_ankle': 'side', 'right_toe': 'live'} {'legs': [], 'arms': []} []; D-4: {'right_knee': 'live', 'right_ankle': 'live', 'right_toe': 'front'} {'legs': [], 'arms': []} []; D-2: {} {'legs': [], 'arms': []} []; E-6: {'right_ankle': 'side', 'right_toe': 'live'} {'legs': [], 'arms': []} []; E-4: {'right_ankle': 'side', 'right_toe': 'live'} {'legs': [], 'arms': []} []; E-2: {} {'legs': [], 'arms': []} []; F-6: {'right_ankle': 'live', 'right_toe': 'side'} {'legs': [], 'arms': []} []; F-4: {} {'legs': [], 'arms': []} ['live']; F-2: {} {'legs': [], 'arms': []} ['live']