# Ronaldo's overhead kick: one body fitted to SAM 3D Body in six shots

Automatic chain. No joint was marked by hand for the fit, but one point per shot was placed by eye: his hip, which tells the tracker which player he is. No hand-made reference body exists, so everything here is self-consistency, physics, and 20 by-eye marks at contact. '%' = per cent of his standing height in that picture (1.87 m). Cells: median (p90). Written by tri_fit.py.

Variant run: cameras 'v2', 6 shots. The verdict and the comparison are in ../fit/summary.md.

Cameras: `pipeline/ronaldo/cam2/cameras_v2.json`; pitch_level has a lens offset of 0.50 m (applied picture by picture, agrees with its pivot to 0.1 mm).

Pictures used in the fit: **234** of 235 answered (the others have a camera rated 'fail').

Answers read: 235; missing: 0; unreadable: 0; unusable answers: 0; more than one person: 0; torso further than 35 % of his height from the outline: 0.

## 1. Pictures and errors in the fit

| shot | pictures answered | used (camera not 'fail') | of which weak | error of ALL joints, % | same, px | constant shift left (right, down) % | joints rejected | pictures with legs / arms relabelled |
|---|---|---|---|---|---|---|---|---|
| live | 25 | 25 | 0 | 2.4 (20.3) | 4.1 (36.9) | +0.8, -0.3 | 66 of 400 (16%) | 4 / 1 |
| high_wide | 25 | 25 | 2 | 2.3 (16.3) | 4.2 (29.6) | +0.2, +0.9 | 49 of 400 (12%) | 8 / 1 |
| behind | 25 | 24 | 5 | 2.6 (14.6) | 4.0 (22.2) | +0.7, -0.1 | 42 of 384 (11%) | 1 / 2 |
| side_slow | 62 | 62 | 1 | 1.5 (3.8) | 5.9 (14.7) | +0.4, -0.7 | 0 of 992 (0%) | 0 / 0 |
| pitch_level | 73 | 73 | 7 | 2.0 (4.6) | 4.1 (9.6) | -0.3, +0.2 | 11 of 1168 (1%) | 4 / 0 |
| tight | 25 | 25 | 25 | 4.8 (20.0) | 28.7 (121.8) | -1.4, -1.3 | 29 of 339 (9%) | 0 / 3 |

By joint group, % of height, rejected ones included:

| shot | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 1.8 (5.8) | 2.1 (9.4) | 2.5 (18.5) | 1.6 (4.8) | 2.9 (25.9) | 4.3 (26.6) | 5.3 (59.7) |
| high_wide | 1.5 (2.7) | 1.7 (3.4) | 2.5 (8.8) | 1.9 (3.6) | 3.9 (15.9) | 3.7 (25.2) | 8.4 (32.4) |
| behind | 1.7 (3.9) | 1.9 (5.8) | 2.2 (9.8) | 2.9 (6.2) | 2.8 (21.1) | 8.4 (49.8) | 2.6 (10.2) |
| side_slow | 0.9 (1.9) | 1.3 (2.2) | 1.5 (3.4) | 1.4 (2.6) | 1.9 (3.9) | 2.6 (4.3) | 3.1 (5.4) |
| pitch_level | 1.2 (2.8) | 1.6 (3.3) | 2.2 (4.4) | 1.8 (3.1) | 2.2 (4.8) | 3.2 (8.9) | 2.3 (4.7) |
| tight | 3.6 (7.2) | 3.6 (9.9) | 4.6 (20.2) | 3.6 (6.9) | 5.6 (25.0) | 9.1 (30.7) | 6.5 (82.3) |

## 2. Leave one shot out

The body is fitted to the other shots, then compared with the model's 2D joints in the shot it never saw. Left and right are FIXED beforehand: exactly as the model named them. 'Best of both' takes, per picture, whichever way round fits better after seeing the answer; it is what earlier versions reported, and it is optimistic, most of all for the feet. The camera of the unseen shot is part of the error. 'Clock' = the best single time shift for that shot; 'median picture shift' = the error left after taking off the median offset in the picture (what a slightly wrong camera would look like). Mean = errors capped at 30 %.

| shot left out | error, left/right fixed, % | optimistic: best of both, % | within 0.1 s of contact | mean, as is | mean, best clock shift | that shift, ms | mean, median picture shift taken off | that shift (right, down) % | median if the other clocks are freed |
|---|---|---|---|---|---|---|---|---|---|
| live | 3.9 (23.4) | 3.9 (21.3) | 3.6 | 7.9 | 7.8 | -4 | 7.6 | +1.7, -0.4 | 3.6 |
| high_wide | 3.4 (28.8) | 3.1 (17.4) | 2.8 | 8.3 | 8.3 | -4 | 8.1 | +0.5, +1.2 | 3.4 |
| behind | 3.7 (20.5) | 3.7 (18.0) | 5.5 | 7.2 | 7.1 | -4 | 7.0 | +1.3, -0.1 | 3.6 |
| side_slow | 2.3 (8.0) | 2.3 (7.5) | 1.9 | 4.1 | 4.1 | +0 | 3.8 | +0.8, -1.0 | 2.4 |
| pitch_level | 2.8 (7.3) | 2.8 (6.8) | 2.6 | 4.1 | 4.0 | +4 | 4.1 | -0.5, +0.2 | 2.9 |
| tight | 5.5 (21.1) | 5.4 (21.1) | 6.8 | 8.5 | 7.7 | +16 | 8.2 | -1.5, -1.5 | 5.7 |

By joint group, left/right fixed:

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.5 (6.4) | 3.0 (9.6) | 3.8 (20.3) | 2.0 (7.4) | 5.1 (23.6) | 10.1 (31.6) | 11.0 (64.5) |
| high_wide | 2.0 (3.5) | 2.1 (4.3) | 3.5 (10.3) | 2.9 (4.9) | 10.4 (29.2) | 18.7 (49.0) | 21.5 (64.9) |
| behind | 2.3 (5.0) | 2.6 (12.2) | 3.1 (21.0) | 3.5 (8.7) | 3.9 (27.0) | 13.4 (49.8) | 5.0 (38.3) |
| side_slow | 1.3 (2.8) | 1.7 (3.0) | 2.0 (4.8) | 1.8 (4.4) | 3.0 (17.8) | 4.9 (39.0) | 6.1 (17.6) |
| pitch_level | 1.6 (3.5) | 2.2 (4.2) | 3.1 (5.9) | 2.2 (4.0) | 3.4 (8.8) | 5.6 (30.7) | 3.7 (10.6) |
| tight | 3.9 (7.5) | 4.4 (10.0) | 5.5 (21.5) | 4.0 (7.3) | 6.9 (25.3) | 10.7 (31.3) | 7.5 (82.4) |

The same, optimistic (best of both):

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.5 (6.4) | 3.0 (10.1) | 3.8 (19.7) | 2.3 (6.2) | 4.6 (26.1) | 8.9 (27.0) | 10.7 (59.8) |
| high_wide | 2.0 (3.5) | 2.1 (4.3) | 3.5 (10.3) | 2.6 (4.9) | 4.9 (16.5) | 7.7 (25.1) | 10.0 (34.2) |
| behind | 2.3 (5.0) | 2.5 (7.5) | 3.1 (10.7) | 3.5 (7.3) | 3.9 (22.9) | 13.4 (49.8) | 5.0 (38.3) |
| side_slow | 1.3 (2.8) | 1.7 (3.0) | 2.0 (4.8) | 1.9 (4.9) | 3.0 (9.3) | 4.9 (12.3) | 6.1 (14.2) |
| pitch_level | 1.6 (3.5) | 2.2 (4.2) | 3.1 (5.9) | 2.3 (4.0) | 3.2 (6.9) | 5.3 (12.0) | 3.5 (9.1) |
| tight | 3.9 (7.5) | 4.4 (10.0) | 5.5 (21.5) | 4.0 (7.3) | 6.9 (25.3) | 10.7 (31.3) | 7.5 (82.4) |

## 3. Freeing the clocks

Shift added to each shot's real time (live is the reference and stays at 0).

| fit | live | high_wide | behind | side_slow | pitch_level | tight | error all joints, % | mean capped, % | rejected |
|---|---|---|---|---|---|---|---|---|---|
| clocks fixed (this fit) | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | 2.1 (8.0) | 3.89 | 5.3% |
| clocks free, +-1 frame | +0.0 | +1.2 | -2.5 | +0.8 | +5.6 | +16.4 | 2.0 (7.5) | 3.79 | 5.4% |
| clocks free, +-60 ms | +0.0 | +1.2 | -2.4 | +0.9 | +5.7 | +16.5 | 2.0 (7.5) | 3.79 | 5.4% |
| tight clock alone free, +-2 frames | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +15.5 | 2.0 (7.6) | 3.82 | 5.4% |

Milliseconds; * = stopped by its limit (one frame = 40 ms real time for the shots at normal speed, 13.3 ms for the two slow replays).

Formal sd of the free shifts, ms: high_wide 1.2, behind 1.5, side_slow 1.3, pitch_level 1.2, tight 1.8. Can this test see a clock error at all? live is the reference, so this section says nothing about live's own clock. One shot's times were made wrong on purpose and all clocks freed (limit 60 ms): high_wide put 20 ms early, correction found +21.1 (without the sabotage +1.2); behind put 20 ms early, correction found +17.7 (without the sabotage -2.4); side_slow put 13 ms early, correction found +14.2 (without the sabotage +0.9); pitch_level put 13 ms early, correction found +18.9 (without the sabotage +5.7); tight put 20 ms early, correction found +36.5 (without the sabotage +16.5).

## 4. Bones, hips, flight

Fitted lengths, cm (left / right are tied to about 1 cm, so their agreement is imposed; the lengths themselves have no outside prior):

| bone | left | right | expected for 1.87 m |
|---|---|---|---|
| upper arm | 29.7 | 29.2 | 28-33 |
| forearm | 26.5 | 25.8 | 25-29 |
| thigh | 42.8 | 43.1 | 42-47 |
| shank | 40.6 | 40.1 | 42-47 |
| ankle to toe | 20.4 | 20.4 | 18-22 |
| shoulder width / hip width | 33.7 | 13.5 | 33-40 / 15-20 |

Expected ranges: joint-centre lengths from Drillis-Contini style proportions, widened; from memory, a sanity check only.

Largest departure of any limb bone from its shared length at any knot: 0.2 cm.

Hip midpoint height: start 0.72 m, contact 1.43 m, **max 1.44 m at +15 ms**, end 0.26 m. Lowest joint anywhere: 3 cm at +460 ms (no ground constraint).

| time, ms | -440 | -340 | -240 | -140 | -40 | +60 | +160 | +260 | +360 | +460 |
|---|---|---|---|---|---|---|---|---|---|---|
| hip height, m | 0.74 | 0.89 | 1.15 | 1.32 | 1.41 | 1.42 | 1.29 | 1.04 | 0.67 | 0.26 |
| head height, m | 1.40 | 1.55 | 1.73 | 1.80 | 1.72 | 1.61 | 1.50 | 1.19 | 0.81 | 0.57 |
| right ankle height, m | 0.14 | 0.14 | 0.39 | 0.94 | 1.74 | 2.28 | 2.10 | 1.79 | 1.35 | 0.84 |
| left ankle height, m | 0.22 | 0.62 | 1.14 | 1.48 | 1.31 | 1.00 | 1.06 | 1.18 | 1.26 | 0.82 |

Standing toe (right, -430..-330 ms, should be about 2-4 cm up): **9.9 cm**, its ankle 13.7 cm.

Landing hand: mean wrist height over +330..+400 ms is **left 8 cm, right 51 cm**. Wrists at +300, +340, +380, +420, +460 ms: left 26, 11, 5, 5, 4; right 105, 68, 42, 13, 3 cm.

Free fall, a check the fit is not told about: while every joint, hands included, is more than 25 cm up, the centre of mass should accelerate at -9.8 m/s2. adopted: -9.9 over -250..+300 ms; clocks free, +-1 frame: -9.8 over -250..+300 ms; clocks free, +-60 ms: -9.8 over -250..+300 ms; smooth x1/3 (stiffer): -10.0 over -250..+300 ms; smooth x3 (looser): -9.9 over -260..+300 ms; 2D noise 5 %: -10.1 over -255..+300 ms; tight clock alone free, +-2 frames: -9.8 over -250..+300 ms.

Ball at contact, from the ball's own flight (never used in the body fit): [11.78, -2.16, 2.32]. Distance from the ball's centre to the line right ankle - right toe at t = 0: **6 cm** (about 11-18 cm if the boot touches the ball). Fits without one shot: live 4, high_wide 6, behind 9, side_slow 5, pitch_level 9, tight 6 cm.

## 5. Kicking foot

| fit | peak ankle speed within 0.1 s of contact, m/s | peak toe speed | ankle at contact | toe at contact |
|---|---|---|---|---|
| adopted | 11.1 @ -35 ms | 14.8 @ -35 ms | 8.2 | 10.3 |
| clocks free, +-1 frame | 11.5 @ -45 ms | 14.9 @ -35 ms | 8.4 | 10.7 |
| clocks free, +-60 ms | 11.5 @ -45 ms | 14.9 @ -35 ms | 8.4 | 10.7 |
| smooth x1/3 (stiffer) | 10.9 @ -55 ms | 13.2 @ -50 ms | 7.8 | 9.7 |
| smooth x3 (looser) | 12.8 @ -45 ms | 17.5 @ -45 ms | 8.1 | 10.8 |
| 2D noise 5 % | 10.9 @ -100 ms | 13.7 @ -35 ms | 8.0 | 10.0 |
| tight clock alone free, +-2 frames | 11.5 @ -50 ms | 14.9 @ -45 ms | 8.2 | 10.3 |
| without live | 11.8 @ -45 ms | 14.8 @ -40 ms | 8.0 | 9.9 |
| without high_wide | 12.3 @ -100 ms | 15.8 @ -100 ms | 8.2 | 10.6 |
| without behind | 11.3 @ -45 ms | 14.8 @ -40 ms | 7.8 | 10.2 |
| without side_slow | 10.9 @ -35 ms | 14.2 @ -35 ms | 8.1 | 9.8 |
| without pitch_level | 11.6 @ -45 ms | 15.1 @ -40 ms | 8.3 | 10.6 |
| without tight | 11.2 @ -40 ms | 14.8 @ -40 ms | 8.1 | 10.3 |

Which pictures near contact really hold the right foot (error of the model's 2D from the fit, %; R = rejected, so the picture does not place the foot):

| picture | t, ms | camera | right knee | right ankle | right toe |
|---|---|---|---|---|---|
| live_429 | -62 | good | 2.3 | 2.1 | 2.6 |
| live_430 | -22 | good | 1.1 | 2.1 | 2.2 |
| live_431 | +18 | good | 0.9 | 0.9 | 1.7 |
| live_432 | +58 | good | 25.8 R | 51.8 R | 59.1 R |
| high_wide_1174 | -64 | good | 2.4 | 5.8 | 7.3 |
| high_wide_1175 | -24 | good | 1.5 | 0.9 | 1.7 |
| high_wide_1176 | +16 | weak | 0.5 | 1.9 | 3.5 |
| high_wide_1177 | +56 | good | 1.0 | 1.9 | 1.7 |
| behind_1457 | -48 | good | 38.4 R | 59.7 R | 63.4 R |
| behind_1458 | -8 | weak | 2.4 | 5.1 | 8.5 |
| behind_1459 | +32 | good | 2.3 | 2.2 | 3.7 |
| behind_1460 | +72 | good | 0.8 | 1.6 | 2.2 |
| side_slow_2698 | -73 | good | 0.5 | 2.4 | 2.0 |
| side_slow_2699 | -59 | good | 0.9 | 1.7 | 2.5 |
| side_slow_2700 | -46 | good | 1.8 | 1.0 | 1.9 |
| side_slow_2701 | -33 | good | 1.2 | 1.7 | 4.5 |
| side_slow_2702 | -20 | good | 1.4 | 2.5 | 5.1 |
| side_slow_2703 | -6 | good | 1.5 | 1.4 | 2.4 |
| side_slow_2704 | +7 | good | 0.9 | 0.1 | 1.7 |
| side_slow_2705 | +20 | good | 0.7 | 2.1 | 1.1 |
| side_slow_2706 | +34 | good | 1.1 | 2.1 | 1.2 |
| side_slow_2707 | +47 | good | 0.9 | 2.1 | 1.0 |
| side_slow_2708 | +60 | good | 1.1 | 1.7 | 0.9 |
| side_slow_2709 | +74 | good | 1.4 | 1.6 | 0.3 |
| pitch_level_3154 | -76 | good | 2.1 | 4.7 | 5.5 |
| pitch_level_3155 | -63 | good | 0.3 | 0.3 | 0.3 |
| pitch_level_3156 | -50 | good | 1.5 | 4.6 | 4.8 |
| pitch_level_3157 | -36 | good | 1.9 | 3.6 | 3.3 |
| pitch_level_3158 | -23 | good | 2.5 | 5.4 | 6.3 |
| pitch_level_3159 | -10 | good | 1.9 | 3.6 | 3.7 |
| pitch_level_3160 | +4 | good | 2.4 | 3.0 | 2.9 |
| pitch_level_3161 | +17 | good | 1.6 | 1.0 | 1.1 |
| pitch_level_3162 | +30 | good | 1.6 | 1.7 | 1.6 |
| pitch_level_3163 | +44 | good | 1.4 | 1.3 | 1.4 |
| pitch_level_3164 | +57 | good | 1.8 | 1.2 | 1.2 |
| pitch_level_3165 | +70 | good | 1.9 | 1.3 | 1.7 |
| pitch_level_3166 | +84 | good | 3.3 | 2.1 | 1.7 |
| tight_1734 | -80 | weak | nan R | 4.7 | 5.6 |
| tight_1735 | -40 | weak | nan R | 6.5 | nan R |
| tight_1736 | +0 | weak | 3.8 | nan R | nan R |
| tight_1737 | +40 | weak | 46.6 R | 77.8 R | 95.5 R |
| tight_1738 | +80 | weak | 54.6 R | 84.5 R | 103.1 R |

Shots with a kept right-foot observation (ankle / toe) in each 20 ms slot around contact, and the fit's own formal sd (too small: it does not know about camera errors):

| slot centre, ms | ankle | toe | sd ankle, cm | sd toe, cm |
|---|---|---|---|---|
| -100 | live, side_slow, pitch_level | live, side_slow, pitch_level | 5.1 | 6.0 |
| -80 | behind, side_slow, pitch_level, tight | behind, side_slow, pitch_level, tight | 5.0 | 5.8 |
| -60 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 5.0 | 5.8 |
| -40 | side_slow, pitch_level, tight | side_slow, pitch_level | 5.2 | 6.2 |
| -20 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 4.8 | 5.7 |
| +0 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.2 | 6.1 |
| +20 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 4.9 | 5.6 |
| +40 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.2 | 5.9 |
| +60 | high_wide, side_slow, pitch_level | high_wide, side_slow, pitch_level | 5.4 | 5.9 |
| +80 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.4 | 6.1 |
| +100 | high_wide, side_slow, pitch_level | high_wide, side_slow, pitch_level | 5.3 | 6.0 |

## 6. Against the by-eye marks at contact

Not used in the fit, except that the hip mark seeded phase A's tracking (it chose the person, not the pose). Marks are good to 3-6 px (8 in side_slow). Pixels, and % of his height. The marked frames are up to 26 ms apart in real time.

| shot, frame | t, ms | head | hip | kicking ankle | other ankle |
|---|---|---|---|---|---|
| live 431 | +18 | 21 px, 11.8 % | 8 px, 4.8 % | 20 px, 11.6 % | 9 px, 5.2 % |
| high_wide 1176 | +16 | 21 px, 11.4 % | 12 px, 6.6 % | 20 px, 11.1 % | 33 px, 18.2 % |
| behind 1458 | -8 | 18 px, 11.7 % | 17 px, 11.0 % | 15 px, 9.8 % | 38 px, 24.9 % |
| side_slow 2704 | +7 | 16 px, 3.9 % | 2 px, 0.5 % | 15 px, 3.7 % | 28 px, 6.9 % |
| pitch_level 3160 | +4 | 16 px, 8.1 % | 12 px, 5.8 % | 30 px, 15.0 % | 8 px, 4.0 % |

All marks: median 9.0 %, worst 24.9 %.

## 7. Rejected joints

- live: head 1, neck 1, left_shoulder 2, right_shoulder 2, left_elbow 7, right_elbow 3, left_wrist 7, right_wrist 4, left_hip 2, left_knee 3, right_knee 6, left_ankle 7, right_ankle 7, left_toe 7, right_toe 7
- high_wide: left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, left_knee 3, right_knee 5, left_ankle 6, right_ankle 10, left_toe 6, right_toe 10
- behind: head 1, neck 1, left_shoulder 2, left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, right_hip 1, left_knee 4, right_knee 2, left_ankle 9, right_ankle 2, left_toe 9, right_toe 2
- side_slow: none
- pitch_level: left_knee 1, left_ankle 5, left_toe 5
- tight: left_elbow 2, left_wrist 3, right_wrist 3, left_knee 1, right_knee 4, left_ankle 3, right_ankle 5, left_toe 3, right_toe 5
