# Ronaldo's overhead kick: one body fitted to SAM 3D Body in five shots

Automatic chain. No joint was marked by hand for the fit, but one point per shot was placed by eye: his hip, which tells the tracker which player he is. No hand-made reference body exists, so everything here is self-consistency, physics, and 20 by-eye marks at contact. '%' = per cent of his standing height in that picture (1.87 m). Cells: median (p90). Written by tri_fit.py.

Variant run: cameras 'stored', 5 shots. The verdict and the comparison are in ../fit/summary.md.

Cameras: `pipeline/ronaldo/cameras.json`.

Pictures used in the fit: **197** of 210 answered (the others have a camera rated 'fail').

Answers read: 210; missing: 0; unreadable: 0; unusable answers: 0; more than one person: 0; torso further than 35 % of his height from the outline: 0.

## 1. Pictures and errors in the fit

| shot | pictures answered | used (camera not 'fail') | of which weak | error of ALL joints, % | same, px | constant shift left (right, down) % | joints rejected | pictures with legs / arms relabelled |
|---|---|---|---|---|---|---|---|---|
| live | 25 | 25 | 0 | 2.3 (20.3) | 4.0 (36.8) | +0.6, +0.0 | 66 of 400 (16%) | 4 / 2 |
| high_wide | 25 | 25 | 2 | 2.5 (17.1) | 4.5 (30.9) | +0.1, +1.4 | 52 of 400 (13%) | 9 / 0 |
| behind | 25 | 24 | 5 | 2.6 (15.2) | 4.1 (22.9) | +0.7, +0.6 | 41 of 384 (11%) | 2 / 2 |
| side_slow | 62 | 62 | 1 | 1.5 (3.7) | 5.3 (14.3) | +0.3, -0.2 | 0 of 992 (0%) | 0 / 0 |
| pitch_level | 73 | 61 | 30 | 3.9 (6.8) | 8.1 (14.3) | -1.3, -2.8 | 8 of 976 (1%) | 4 / 0 |

By joint group, % of height, rejected ones included:

| shot | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 1.8 (5.4) | 2.1 (11.1) | 2.3 (18.6) | 1.7 (5.3) | 2.5 (25.0) | 4.5 (27.6) | 5.2 (58.4) |
| high_wide | 1.9 (3.5) | 2.0 (3.9) | 2.6 (8.7) | 2.2 (4.0) | 3.3 (15.3) | 4.5 (24.2) | 7.9 (31.6) |
| behind | 1.5 (4.4) | 2.0 (6.4) | 2.1 (8.8) | 2.8 (6.9) | 3.1 (20.6) | 6.8 (50.6) | 3.1 (9.1) |
| side_slow | 0.8 (1.7) | 1.0 (2.4) | 1.2 (3.4) | 1.3 (3.1) | 2.1 (3.6) | 1.8 (3.3) | 3.2 (5.5) |
| pitch_level | 4.0 (5.5) | 4.0 (5.9) | 3.5 (5.5) | 3.9 (5.6) | 3.6 (7.6) | 5.3 (12.3) | 4.0 (8.2) |

## 2. Leave one shot out

The body is fitted to the other shots, then compared with the model's 2D joints in the shot it never saw. Left and right are FIXED beforehand: exactly as the model named them. 'Best of both' takes, per picture, whichever way round fits better after seeing the answer; it is what earlier versions reported, and it is optimistic, most of all for the feet. The camera of the unseen shot is part of the error. 'Clock' = the best single time shift for that shot; 'median picture shift' = the error left after taking off the median offset in the picture (what a slightly wrong camera would look like). Mean = errors capped at 30 %.

| shot left out | error, left/right fixed, % | optimistic: best of both, % | within 0.1 s of contact | mean, as is | mean, best clock shift | that shift, ms | mean, median picture shift taken off | that shift (right, down) % | median if the other clocks are freed |
|---|---|---|---|---|---|---|---|---|---|
| live | 4.0 (24.3) | 3.8 (22.7) | 3.6 | 8.3 | 8.2 | -4 | 8.0 | +1.7, +0.1 | 4.1 |
| high_wide | 4.1 (28.4) | 3.6 (19.2) | 3.0 | 8.7 | 8.7 | -4 | 8.2 | +0.1, +2.0 | 3.8 |
| behind | 4.4 (17.4) | 4.3 (17.0) | 6.5 | 7.4 | 7.3 | -8 | 7.1 | +1.9, +0.9 | 4.1 |
| side_slow | 2.7 (11.4) | 2.6 (9.7) | 2.0 | 4.9 | 4.9 | +0 | 4.8 | +0.6, -0.3 | 2.8 |
| pitch_level | 5.2 (10.2) | 5.1 (9.4) | 5.1 | 6.3 | 5.6 | +16 | 4.9 | -2.0, -3.6 | 5.3 |

By joint group, left/right fixed:

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.8 (6.1) | 2.7 (9.5) | 3.4 (20.0) | 2.9 (8.1) | 5.4 (24.6) | 11.9 (32.3) | 12.6 (62.8) |
| high_wide | 2.4 (4.5) | 2.7 (5.3) | 4.0 (10.5) | 3.1 (5.3) | 11.0 (29.0) | 19.2 (49.4) | 22.9 (63.0) |
| behind | 2.6 (5.5) | 3.1 (12.8) | 4.1 (21.9) | 3.9 (7.2) | 5.1 (26.4) | 15.5 (50.3) | 6.3 (16.1) |
| side_slow | 1.1 (3.5) | 1.5 (3.9) | 2.1 (5.7) | 1.8 (5.8) | 3.6 (19.3) | 5.7 (45.7) | 9.5 (33.7) |
| pitch_level | 4.9 (6.7) | 5.2 (7.4) | 4.5 (7.6) | 5.0 (6.8) | 5.4 (12.1) | 8.1 (33.5) | 5.6 (13.8) |

The same, optimistic (best of both):

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.8 (6.1) | 2.7 (12.0) | 3.4 (20.0) | 2.9 (7.5) | 5.3 (25.2) | 9.9 (44.4) | 10.7 (58.7) |
| high_wide | 2.4 (4.5) | 2.7 (5.3) | 4.0 (10.5) | 2.9 (5.3) | 5.1 (16.1) | 7.8 (24.2) | 9.5 (32.2) |
| behind | 2.6 (5.5) | 3.0 (7.7) | 4.0 (10.4) | 3.9 (6.7) | 5.3 (20.8) | 14.0 (50.3) | 6.1 (16.1) |
| side_slow | 1.1 (3.5) | 1.5 (3.9) | 2.1 (5.7) | 1.8 (6.2) | 3.4 (10.4) | 5.7 (15.9) | 8.4 (16.6) |
| pitch_level | 4.9 (6.7) | 5.2 (7.4) | 4.5 (7.6) | 5.0 (6.8) | 5.3 (9.9) | 7.6 (15.9) | 5.4 (11.9) |

## 3. Freeing the clocks

Shift added to each shot's real time (live is the reference and stays at 0).

| fit | live | high_wide | behind | side_slow | pitch_level | error all joints, % | mean capped, % | rejected |
|---|---|---|---|---|---|---|---|---|
| clocks fixed (this fit) | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | 2.6 (7.3) | 4.07 | 5.3% |
| clocks free, +-1 frame | +0.0 | -0.3 | -4.7 | +0.3 | +13.3* | 2.3 (7.5) | 3.91 | 5.5% |
| clocks free, +-60 ms | +0.0 | -0.0 | -4.4 | +0.5 | +15.5 | 2.3 (7.5) | 3.91 | 5.5% |

Milliseconds; * = stopped by its limit (one frame = 40 ms real time for the shots at normal speed, 13.3 ms for the two slow replays).

Formal sd of the free shifts, ms: high_wide 1.3, behind 1.6, side_slow 1.3, pitch_level 1.5. Can this test see a clock error at all? live is the reference, so this section says nothing about live's own clock. One shot's times were made wrong on purpose and all clocks freed (limit 60 ms): high_wide put 20 ms early, correction found +20.0 (without the sabotage -0.0); behind put 20 ms early, correction found +14.0 (without the sabotage -4.4); side_slow put 13 ms early, correction found +13.8 (without the sabotage +0.5); pitch_level put 13 ms early, correction found +28.7 (without the sabotage +15.5).

## 4. Bones, hips, flight

Fitted lengths, cm (left / right are tied to about 1 cm, so their agreement is imposed; the lengths themselves have no outside prior):

| bone | left | right | expected for 1.87 m |
|---|---|---|---|
| upper arm | 29.6 | 29.2 | 28-33 |
| forearm | 26.4 | 25.7 | 25-29 |
| thigh | 43.2 | 43.2 | 42-47 |
| shank | 40.5 | 40.0 | 42-47 |
| ankle to toe | 20.5 | 20.4 | 18-22 |
| shoulder width / hip width | 33.8 | 12.7 | 33-40 / 15-20 |

Expected ranges: joint-centre lengths from Drillis-Contini style proportions, widened; from memory, a sanity check only.

Largest departure of any limb bone from its shared length at any knot: 0.2 cm.

Hip midpoint height: start 0.72 m, contact 1.42 m, **max 1.43 m at +15 ms**, end 0.25 m. Lowest joint anywhere: 2 cm at +460 ms (no ground constraint).

| time, ms | -440 | -340 | -240 | -140 | -40 | +60 | +160 | +260 | +360 | +460 |
|---|---|---|---|---|---|---|---|---|---|---|
| hip height, m | 0.73 | 0.89 | 1.15 | 1.32 | 1.40 | 1.41 | 1.27 | 1.02 | 0.66 | 0.25 |
| head height, m | 1.39 | 1.54 | 1.72 | 1.79 | 1.72 | 1.60 | 1.48 | 1.18 | 0.80 | 0.56 |
| right ankle height, m | 0.13 | 0.14 | 0.39 | 0.94 | 1.71 | 2.26 | 2.07 | 1.77 | 1.33 | 0.82 |
| left ankle height, m | 0.21 | 0.61 | 1.16 | 1.48 | 1.31 | 0.99 | 1.02 | 1.17 | 1.25 | 0.81 |

Standing toe (right, -430..-330 ms, should be about 2-4 cm up): **9.7 cm**, its ankle 13.8 cm.

Landing hand: mean wrist height over +330..+400 ms is **left 7 cm, right 50 cm**. Wrists at +300, +340, +380, +420, +460 ms: left 24, 11, 4, 4, 3; right 102, 66, 41, 12, 2 cm.

Free fall, a check the fit is not told about: while every joint, hands included, is more than 25 cm up, the centre of mass should accelerate at -9.8 m/s2. adopted: -9.9 over -255..+295 ms; clocks free, +-1 frame: -9.8 over -255..+300 ms; clocks free, +-60 ms: -9.8 over -255..+300 ms; smooth x1/3 (stiffer): -10.1 over -255..+295 ms; smooth x3 (looser): -9.9 over -260..+300 ms; 2D noise 5 %: -10.1 over -260..+295 ms.

Ball at contact, from the ball's own flight (never used in the body fit): [11.78, -2.16, 2.32]. Distance from the ball's centre to the line right ankle - right toe at t = 0: **9 cm** (about 11-18 cm if the boot touches the ball). Fits without one shot: live 8, high_wide 9, behind 14, side_slow 7, pitch_level 9 cm.

## 5. Kicking foot

| fit | peak ankle speed within 0.1 s of contact, m/s | peak toe speed | ankle at contact | toe at contact |
|---|---|---|---|---|
| adopted | 11.7 @ -45 ms | 15.2 @ -40 ms | 8.1 | 10.5 |
| clocks free, +-1 frame | 11.7 @ -40 ms | 15.3 @ -35 ms | 8.3 | 10.6 |
| clocks free, +-60 ms | 11.7 @ -40 ms | 15.3 @ -35 ms | 8.3 | 10.7 |
| smooth x1/3 (stiffer) | 10.8 @ -55 ms | 13.3 @ -50 ms | 7.8 | 9.6 |
| smooth x3 (looser) | 12.4 @ -40 ms | 16.9 @ -40 ms | 8.1 | 10.8 |
| 2D noise 5 % | 10.5 @ -40 ms | 13.9 @ -35 ms | 8.0 | 10.2 |
| without live | 12.1 @ -50 ms | 15.4 @ -45 ms | 8.2 | 10.2 |
| without high_wide | 11.6 @ -100 ms | 14.4 @ -100 ms | 8.3 | 10.9 |
| without behind | 11.5 @ -45 ms | 15.1 @ -45 ms | 7.8 | 10.3 |
| without side_slow | 11.0 @ -30 ms | 14.6 @ -35 ms | 8.0 | 9.7 |
| without pitch_level | 11.8 @ -45 ms | 15.3 @ -40 ms | 8.3 | 10.6 |

Which pictures near contact really hold the right foot (error of the model's 2D from the fit, %; R = rejected, so the picture does not place the foot):

| picture | t, ms | camera | right knee | right ankle | right toe |
|---|---|---|---|---|---|
| live_429 | -62 | good | 1.1 | 0.3 | 0.4 |
| live_430 | -22 | good | 0.7 | 1.2 | 1.3 |
| live_431 | +18 | good | 0.5 | 0.0 | 1.3 |
| live_432 | +58 | good | 24.9 R | 50.6 R | 58.0 R |
| high_wide_1174 | -64 | good | 3.2 | 3.7 | 4.6 |
| high_wide_1175 | -24 | good | 1.4 | 1.7 | 2.4 |
| high_wide_1176 | +16 | weak | 0.0 | 1.5 | 3.1 |
| high_wide_1177 | +56 | good | 1.4 | 1.3 | 1.2 |
| behind_1457 | -48 | good | 38.9 R | 58.7 R | 63.3 R |
| behind_1458 | -8 | weak | 2.2 | 5.8 | 9.7 |
| behind_1459 | +32 | good | 2.8 | 3.0 | 4.5 |
| behind_1460 | +72 | good | 1.7 | 2.6 | 3.5 |
| side_slow_2698 | -73 | good | 0.4 | 1.4 | 3.0 |
| side_slow_2699 | -59 | good | 1.2 | 0.8 | 1.8 |
| side_slow_2700 | -46 | good | 1.9 | 0.8 | 1.3 |
| side_slow_2701 | -33 | good | 1.0 | 1.4 | 3.5 |
| side_slow_2702 | -20 | good | 1.1 | 2.4 | 4.2 |
| side_slow_2703 | -6 | good | 1.3 | 1.7 | 2.4 |
| side_slow_2704 | +7 | good | 0.5 | 0.9 | 2.7 |
| side_slow_2705 | +20 | good | 0.7 | 1.7 | 1.4 |
| side_slow_2706 | +34 | good | 1.0 | 1.6 | 1.8 |
| side_slow_2707 | +47 | good | 0.9 | 1.6 | 1.9 |
| side_slow_2708 | +60 | good | 1.5 | 1.6 | 2.3 |
| side_slow_2709 | +74 | good | 1.8 | 1.3 | 1.8 |
| pitch_level_3155 | -63 | weak | 4.4 | 5.0 | 4.3 |
| pitch_level_3156 | -50 | weak | 3.3 | 5.2 | 3.7 |
| pitch_level_3157 | -36 | weak | 3.4 | 3.5 | 2.2 |
| pitch_level_3160 | +4 | weak | 3.3 | 1.8 | 4.4 |
| pitch_level_3161 | +17 | weak | 4.5 | 3.7 | 4.0 |
| pitch_level_3162 | +30 | weak | 4.6 | 4.0 | 4.0 |
| pitch_level_3163 | +44 | weak | 4.3 | 4.4 | 4.4 |
| pitch_level_3164 | +57 | good | 3.7 | 4.2 | 4.2 |
| pitch_level_3165 | +70 | good | 3.7 | 3.8 | 3.7 |
| pitch_level_3166 | +84 | good | 3.9 | 3.2 | 4.0 |

Shots with a kept right-foot observation (ankle / toe) in each 20 ms slot around contact, and the fit's own formal sd (too small: it does not know about camera errors):

| slot centre, ms | ankle | toe | sd ankle, cm | sd toe, cm |
|---|---|---|---|---|
| -100 | live, side_slow, pitch_level | live, side_slow, pitch_level | 5.5 | 6.3 |
| -80 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.3 | 6.1 |
| -60 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 5.6 | 6.5 |
| -40 | side_slow, pitch_level | side_slow, pitch_level | 6.0 | 7.1 |
| -20 | live, high_wide, side_slow | live, high_wide, side_slow | 5.6 | 6.6 |
| +0 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.7 | 6.8 |
| +20 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 5.3 | 6.1 |
| +40 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.5 | 6.3 |
| +60 | high_wide, side_slow, pitch_level | high_wide, side_slow, pitch_level | 5.5 | 6.1 |
| +80 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.5 | 6.2 |
| +100 | high_wide, side_slow, pitch_level | high_wide, side_slow, pitch_level | 5.3 | 6.1 |

## 6. Against the by-eye marks at contact

Not used in the fit, except that the hip mark seeded phase A's tracking (it chose the person, not the pose). Marks are good to 3-6 px (8 in side_slow). Pixels, and % of his height. The marked frames are up to 26 ms apart in real time.

| shot, frame | t, ms | head | hip | kicking ankle | other ankle |
|---|---|---|---|---|---|
| live 431 | +18 | 20 px, 11.5 % | 8 px, 4.4 % | 21 px, 11.9 % | 12 px, 6.8 % |
| high_wide 1176 | +16 | 21 px, 11.4 % | 11 px, 6.1 % | 21 px, 11.8 % | 35 px, 19.3 % |
| behind 1458 | -8 | 18 px, 12.1 % | 17 px, 11.3 % | 15 px, 10.1 % | 39 px, 26.0 % |
| side_slow 2704 | +7 | 16 px, 3.9 % | 0 px, 0.1 % | 18 px, 4.4 % | 30 px, 7.3 % |
| pitch_level 3160 | +4 | 11 px, 5.4 % | 5 px, 2.7 % | 28 px, 13.7 % | 11 px, 5.4 % |

All marks: median 8.7 %, worst 26.0 %.

## 7. Rejected joints

- live: head 1, neck 1, left_shoulder 2, right_shoulder 2, left_elbow 7, right_elbow 2, left_wrist 7, right_wrist 3, left_hip 2, right_hip 1, left_knee 4, right_knee 6, left_ankle 7, right_ankle 7, left_toe 7, right_toe 7
- high_wide: left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, left_knee 6, right_knee 5, left_ankle 6, right_ankle 10, left_toe 6, right_toe 10
- behind: head 1, neck 1, left_shoulder 3, left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, right_hip 1, left_knee 4, right_knee 3, left_ankle 7, right_ankle 2, left_toe 8, right_toe 2
- side_slow: none
- pitch_level: left_ankle 3, left_toe 5
