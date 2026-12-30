# Ronaldo's overhead kick: one body fitted to SAM 3D Body in five shots

Automatic chain. No joint was marked by hand for the fit, but one point per shot was placed by eye: his hip, which tells the tracker which player he is. No hand-made reference body exists, so everything here is self-consistency, physics, and 20 by-eye marks at contact. '%' = per cent of his standing height in that picture (1.87 m). Cells: median (p90). Written by tri_fit.py.

## Verdict (written after looking at sheet.jpg, 2026-12-21; printed only while this run's key numbers stay the same)

- It is clearly an overhead kick: left leg up first, then the scissor, right boot at the ball, back to the ground on the LEFT hand, with the right hand following about 0.1 s later. The skeleton lies on him in most tiles of the sheet.
- Trunk, head and hips are the solid part. The legs are weaker: knees, ankles and toes carry most of the large errors when a shot is left out. With left and right fixed beforehand, high wide's ankles and toes miss by 20 % of his height (typical), because the model often swaps his legs there; choosing the better way round afterwards hides that.
- Live after contact and behind before contact often have the wrong leg pose (he is hidden by a defender, or seen end-on and blurred). Those joints were rejected; the slow side view, with nothing rejected, holds the legs there. The body therefore leans heavily on one shot.
- The re-marked pitch level cameras halve that shot's left-out error, use 12 more of its pictures and remove its constant offset. The camera was the main cause of the misfit, not the clock.
- Timing: freed clocks move by less than 3 ms for high wide, behind and side slow, and by 5.6 ms for pitch level, although the same test recovers a deliberate error. So wrong timing is not what limits those four. Live is the reference clock and is not tested.
- Still wrong: the standing toe floats at about 9 cm, and the ball's centre is only 6 cm from the ankle-toe line at contact, closer than a boot allows (about 11-18 cm).

Cameras: `pipeline/ronaldo/cam2/cameras_v2.json`; pitch_level has a lens offset of 0.50 m (applied picture by picture, agrees with its pivot to 0.1 mm).

Pictures used in the fit: **209** of 210 answered (the others have a camera rated 'fail').

Answers read: 210; missing: 0; unreadable: 0; unusable answers: 0; more than one person: 0; torso further than 35 % of his height from the outline: 0.

## 1. Pictures and errors in the fit

| shot | pictures answered | used (camera not 'fail') | of which weak | error of ALL joints, % | same, px | constant shift left (right, down) % | joints rejected | pictures with legs / arms relabelled |
|---|---|---|---|---|---|---|---|---|
| live | 25 | 25 | 0 | 2.5 (20.9) | 4.4 (38.0) | +0.7, -0.4 | 65 of 400 (16%) | 4 / 2 |
| high_wide | 25 | 25 | 2 | 2.2 (15.9) | 4.0 (28.8) | +0.0, +0.8 | 48 of 400 (12%) | 8 / 1 |
| behind | 25 | 24 | 5 | 2.5 (14.6) | 3.8 (22.2) | +0.8, -0.2 | 40 of 384 (10%) | 1 / 2 |
| side_slow | 62 | 62 | 1 | 1.6 (3.5) | 6.0 (13.7) | +0.5, -0.8 | 0 of 992 (0%) | 0 / 0 |
| pitch_level | 73 | 73 | 7 | 2.0 (4.6) | 4.0 (9.6) | -0.3, +0.0 | 11 of 1168 (1%) | 4 / 0 |

By joint group, % of height, rejected ones included:

| shot | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 1.7 (6.2) | 2.1 (9.8) | 2.5 (18.8) | 1.7 (4.9) | 2.8 (26.1) | 4.5 (27.2) | 6.2 (59.7) |
| high_wide | 1.5 (2.6) | 1.7 (3.3) | 2.6 (8.2) | 1.8 (3.7) | 3.6 (15.5) | 4.0 (24.3) | 8.1 (32.3) |
| behind | 1.7 (3.9) | 1.9 (5.9) | 2.1 (9.6) | 3.0 (6.2) | 2.6 (21.1) | 7.3 (49.8) | 2.9 (10.5) |
| side_slow | 1.0 (2.0) | 1.3 (2.0) | 1.4 (3.3) | 1.4 (2.6) | 2.0 (3.4) | 2.5 (3.9) | 2.9 (5.2) |
| pitch_level | 1.2 (2.8) | 1.6 (3.2) | 2.1 (4.6) | 1.7 (3.0) | 2.2 (4.7) | 3.3 (9.0) | 2.2 (4.8) |

## 2. Leave one shot out

The body is fitted to the other shots, then compared with the model's 2D joints in the shot it never saw. Left and right are FIXED beforehand: exactly as the model named them. 'Best of both' takes, per picture, whichever way round fits better after seeing the answer; it is what earlier versions reported, and it is optimistic, most of all for the feet. The camera of the unseen shot is part of the error. 'Clock' = the best single time shift for that shot; 'median picture shift' = the error left after taking off the median offset in the picture (what a slightly wrong camera would look like). Mean = errors capped at 30 %.

| shot left out | error, left/right fixed, % | optimistic: best of both, % | within 0.1 s of contact | mean, as is | mean, best clock shift | that shift, ms | mean, median picture shift taken off | that shift (right, down) % | median if the other clocks are freed |
|---|---|---|---|---|---|---|---|---|---|
| live | 4.1 (24.2) | 4.1 (22.0) | 3.5 | 8.2 | 8.1 | -4 | 7.9 | +1.8, -0.6 | 4.0 |
| high_wide | 3.4 (28.5) | 3.1 (17.8) | 2.6 | 8.3 | 8.3 | -4 | 8.1 | +0.2, +1.2 | 3.5 |
| behind | 3.9 (19.5) | 3.9 (17.1) | 5.4 | 7.2 | 7.1 | -4 | 7.0 | +1.5, -0.2 | 3.8 |
| side_slow | 2.3 (7.9) | 2.3 (7.6) | 2.0 | 4.3 | 4.3 | +0 | 3.9 | +0.8, -1.1 | 2.4 |
| pitch_level | 2.7 (7.5) | 2.7 (6.8) | 2.5 | 4.1 | 3.9 | +4 | 4.0 | -0.5, -0.0 | 2.8 |

By joint group, left/right fixed:

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.5 (7.0) | 2.9 (10.3) | 3.5 (20.8) | 2.2 (7.2) | 6.0 (24.4) | 11.3 (31.8) | 13.0 (64.6) |
| high_wide | 1.9 (3.4) | 2.2 (4.2) | 3.5 (11.1) | 2.6 (4.8) | 10.4 (29.3) | 18.3 (49.4) | 21.5 (65.2) |
| behind | 2.6 (5.0) | 2.5 (12.1) | 3.5 (21.2) | 4.0 (8.7) | 4.0 (27.2) | 16.4 (49.8) | 5.1 (15.0) |
| side_slow | 1.5 (2.9) | 1.8 (2.7) | 2.0 (4.7) | 2.1 (4.5) | 3.0 (17.8) | 5.1 (47.0) | 6.4 (19.8) |
| pitch_level | 1.6 (3.6) | 2.1 (4.3) | 2.9 (5.9) | 2.2 (4.0) | 3.6 (9.0) | 5.5 (31.3) | 3.5 (11.1) |

The same, optimistic (best of both):

| shot left out | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| live | 2.5 (7.0) | 2.9 (10.6) | 3.5 (20.1) | 2.2 (6.1) | 5.2 (26.4) | 9.9 (27.5) | 10.9 (60.1) |
| high_wide | 1.9 (3.4) | 2.2 (4.2) | 3.5 (11.1) | 2.6 (5.1) | 4.4 (16.5) | 7.9 (24.1) | 10.4 (32.6) |
| behind | 2.6 (5.0) | 2.5 (7.7) | 3.3 (10.5) | 4.2 (7.8) | 4.3 (21.2) | 15.9 (49.8) | 4.7 (12.0) |
| side_slow | 1.5 (2.9) | 1.8 (2.7) | 2.0 (4.7) | 2.0 (4.6) | 3.0 (9.1) | 5.0 (16.6) | 6.4 (12.9) |
| pitch_level | 1.6 (3.6) | 2.1 (4.3) | 2.9 (5.9) | 2.3 (4.0) | 3.4 (7.1) | 5.1 (12.1) | 3.2 (9.3) |

## 3. Freeing the clocks

Shift added to each shot's real time (live is the reference and stays at 0).

| fit | live | high_wide | behind | side_slow | pitch_level | error all joints, % | mean capped, % | rejected |
|---|---|---|---|---|---|---|---|---|
| clocks fixed (this fit) | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | 1.9 (6.2) | 3.45 | 4.9% |
| clocks free, +-1 frame | +0.0 | +1.8 | -2.5 | +0.6 | +5.6 | 1.9 (6.3) | 3.42 | 4.8% |
| clocks free, +-60 ms | +0.0 | +1.8 | -2.4 | +0.6 | +5.6 | 1.9 (6.3) | 3.42 | 4.8% |

Milliseconds; * = stopped by its limit (one frame = 40 ms real time for the shots at normal speed, 13.3 ms for the two slow replays).

Formal sd of the free shifts, ms: high_wide 1.2, behind 1.5, side_slow 1.3, pitch_level 1.2. Can this test see a clock error at all? live is the reference, so this section says nothing about live's own clock. One shot's times were made wrong on purpose and all clocks freed (limit 60 ms): high_wide put 20 ms early, correction found +21.1 (without the sabotage +1.8); behind put 20 ms early, correction found +18.3 (without the sabotage -2.4); side_slow put 13 ms early, correction found +13.9 (without the sabotage +0.6); pitch_level put 13 ms early, correction found +18.9 (without the sabotage +5.6).

## 4. Bones, hips, flight

Fitted lengths, cm (left / right are tied to about 1 cm, so their agreement is imposed; the lengths themselves have no outside prior):

| bone | left | right | expected for 1.87 m |
|---|---|---|---|
| upper arm | 29.9 | 29.2 | 28-33 |
| forearm | 26.8 | 26.0 | 25-29 |
| thigh | 43.2 | 43.4 | 42-47 |
| shank | 40.6 | 40.1 | 42-47 |
| ankle to toe | 20.5 | 20.5 | 18-22 |
| shoulder width / hip width | 33.9 | 13.5 | 33-40 / 15-20 |

Expected ranges: joint-centre lengths from Drillis-Contini style proportions, widened; from memory, a sanity check only.

Largest departure of any limb bone from its shared length at any knot: 0.2 cm.

Hip midpoint height: start 0.72 m, contact 1.44 m, **max 1.44 m at +15 ms**, end 0.27 m. Lowest joint anywhere: 3 cm at +460 ms (no ground constraint).

| time, ms | -440 | -340 | -240 | -140 | -40 | +60 | +160 | +260 | +360 | +460 |
|---|---|---|---|---|---|---|---|---|---|---|
| hip height, m | 0.73 | 0.89 | 1.15 | 1.32 | 1.41 | 1.43 | 1.29 | 1.04 | 0.68 | 0.27 |
| head height, m | 1.40 | 1.55 | 1.73 | 1.80 | 1.72 | 1.62 | 1.50 | 1.20 | 0.81 | 0.57 |
| right ankle height, m | 0.13 | 0.13 | 0.39 | 0.93 | 1.74 | 2.29 | 2.10 | 1.80 | 1.35 | 0.84 |
| left ankle height, m | 0.21 | 0.62 | 1.16 | 1.48 | 1.32 | 1.02 | 1.05 | 1.17 | 1.27 | 0.85 |

Standing toe (right, -430..-330 ms, should be about 2-4 cm up): **8.9 cm**, its ankle 13.1 cm.

Landing hand: mean wrist height over +330..+400 ms is **left 8 cm, right 52 cm**. Wrists at +300, +340, +380, +420, +460 ms: left 26, 12, 5, 5, 5; right 105, 68, 42, 13, 3 cm.

Free fall, a check the fit is not told about: while every joint, hands included, is more than 25 cm up, the centre of mass should accelerate at -9.8 m/s2. adopted: -9.9 over -250..+300 ms; clocks free, +-1 frame: -9.9 over -250..+300 ms; clocks free, +-60 ms: -9.9 over -250..+300 ms; smooth x1/3 (stiffer): -10.1 over -245..+300 ms; smooth x3 (looser): -9.9 over -255..+300 ms; 2D noise 5 %: -10.1 over -250..+300 ms.

Ball at contact, from the ball's own flight (never used in the body fit): [11.78, -2.16, 2.32]. Distance from the ball's centre to the line right ankle - right toe at t = 0: **6 cm** (about 11-18 cm if the boot touches the ball). Fits without one shot: live 4, high_wide 6, behind 9, side_slow 5, pitch_level 9 cm.

## 5. Kicking foot

| fit | peak ankle speed within 0.1 s of contact, m/s | peak toe speed | ankle at contact | toe at contact |
|---|---|---|---|---|
| adopted | 11.2 @ -40 ms | 14.8 @ -40 ms | 8.1 | 10.3 |
| clocks free, +-1 frame | 11.6 @ -45 ms | 15.0 @ -35 ms | 8.3 | 10.7 |
| clocks free, +-60 ms | 11.6 @ -45 ms | 15.0 @ -35 ms | 8.3 | 10.7 |
| smooth x1/3 (stiffer) | 10.3 @ -55 ms | 12.6 @ -45 ms | 7.7 | 9.7 |
| smooth x3 (looser) | 12.9 @ -45 ms | 17.6 @ -45 ms | 8.1 | 10.7 |
| 2D noise 5 % | 10.6 @ -40 ms | 13.9 @ -40 ms | 8.0 | 10.1 |
| without live | 11.5 @ -40 ms | 14.7 @ -40 ms | 8.0 | 10.0 |
| without high_wide | 11.7 @ -100 ms | 14.2 @ -100 ms | 8.1 | 10.6 |
| without behind | 11.5 @ -45 ms | 15.0 @ -40 ms | 7.9 | 10.3 |
| without side_slow | 10.8 @ -35 ms | 14.3 @ -40 ms | 8.0 | 9.9 |
| without pitch_level | 11.8 @ -45 ms | 15.3 @ -40 ms | 8.3 | 10.6 |

Which pictures near contact really hold the right foot (error of the model's 2D from the fit, %; R = rejected, so the picture does not place the foot):

| picture | t, ms | camera | right knee | right ankle | right toe |
|---|---|---|---|---|---|
| live_429 | -62 | good | 2.5 | 2.0 | 2.4 |
| live_430 | -22 | good | 1.3 | 2.1 | 2.3 |
| live_431 | +18 | good | 1.1 | 1.0 | 1.8 |
| live_432 | +58 | good | 26.0 R | 51.9 R | 59.2 R |
| high_wide_1174 | -64 | good | 2.3 | 5.5 | 6.9 |
| high_wide_1175 | -24 | good | 1.6 | 1.0 | 1.9 |
| high_wide_1176 | +16 | weak | 0.7 | 2.0 | 3.6 |
| high_wide_1177 | +56 | good | 1.0 | 2.1 | 1.8 |
| behind_1457 | -48 | good | 38.4 R | 59.7 R | 63.5 R |
| behind_1458 | -8 | weak | 2.4 | 5.0 | 8.4 |
| behind_1459 | +32 | good | 2.1 | 2.1 | 3.6 |
| behind_1460 | +72 | good | 0.7 | 1.4 | 2.1 |
| side_slow_2698 | -73 | good | 0.5 | 2.2 | 1.7 |
| side_slow_2699 | -59 | good | 1.0 | 1.7 | 2.3 |
| side_slow_2700 | -46 | good | 1.9 | 1.0 | 1.8 |
| side_slow_2701 | -33 | good | 1.3 | 1.7 | 4.4 |
| side_slow_2702 | -20 | good | 1.5 | 2.6 | 5.0 |
| side_slow_2703 | -6 | good | 1.7 | 1.4 | 2.3 |
| side_slow_2704 | +7 | good | 1.0 | 0.1 | 1.6 |
| side_slow_2705 | +20 | good | 0.7 | 2.1 | 1.1 |
| side_slow_2706 | +34 | good | 1.1 | 2.0 | 1.1 |
| side_slow_2707 | +47 | good | 1.0 | 2.1 | 1.0 |
| side_slow_2708 | +60 | good | 1.1 | 1.6 | 0.8 |
| side_slow_2709 | +74 | good | 1.4 | 1.5 | 0.1 |
| pitch_level_3154 | -76 | good | 2.1 | 4.9 | 5.9 |
| pitch_level_3155 | -63 | good | 0.4 | 0.2 | 0.4 |
| pitch_level_3156 | -50 | good | 1.4 | 4.6 | 4.9 |
| pitch_level_3157 | -36 | good | 1.8 | 3.5 | 3.2 |
| pitch_level_3158 | -23 | good | 2.4 | 5.4 | 6.2 |
| pitch_level_3159 | -10 | good | 1.9 | 3.5 | 3.6 |
| pitch_level_3160 | +4 | good | 2.3 | 3.0 | 2.8 |
| pitch_level_3161 | +17 | good | 1.5 | 1.0 | 1.0 |
| pitch_level_3162 | +30 | good | 1.5 | 1.6 | 1.6 |
| pitch_level_3163 | +44 | good | 1.3 | 1.2 | 1.3 |
| pitch_level_3164 | +57 | good | 1.7 | 1.0 | 1.1 |
| pitch_level_3165 | +70 | good | 1.8 | 1.1 | 1.6 |
| pitch_level_3166 | +84 | good | 3.2 | 1.9 | 1.6 |

Shots with a kept right-foot observation (ankle / toe) in each 20 ms slot around contact, and the fit's own formal sd (too small: it does not know about camera errors):

| slot centre, ms | ankle | toe | sd ankle, cm | sd toe, cm |
|---|---|---|---|---|
| -100 | live, side_slow, pitch_level | live, side_slow, pitch_level | 5.2 | 6.1 |
| -80 | behind, side_slow, pitch_level | behind, side_slow, pitch_level | 5.1 | 6.0 |
| -60 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 5.1 | 5.9 |
| -40 | side_slow, pitch_level | side_slow, pitch_level | 5.3 | 6.2 |
| -20 | live, high_wide, side_slow, pitch_level | live, high_wide, side_slow, pitch_level | 4.9 | 5.7 |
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
| live 431 | +18 | 20 px, 11.5 % | 9 px, 5.1 % | 20 px, 11.6 % | 12 px, 6.8 % |
| high_wide 1176 | +16 | 20 px, 11.2 % | 11 px, 6.2 % | 20 px, 11.1 % | 35 px, 19.3 % |
| behind 1458 | -8 | 18 px, 11.8 % | 17 px, 11.1 % | 15 px, 9.6 % | 39 px, 25.5 % |
| side_slow 2704 | +7 | 17 px, 4.2 % | 3 px, 0.6 % | 15 px, 3.6 % | 29 px, 7.0 % |
| pitch_level 3160 | +4 | 16 px, 8.0 % | 11 px, 5.7 % | 30 px, 15.1 % | 8 px, 4.0 % |

All marks: median 8.8 %, worst 25.5 %.

## 7. Rejected joints

- live: head 1, neck 1, left_shoulder 2, right_shoulder 2, left_elbow 7, right_elbow 3, left_wrist 7, right_wrist 3, left_hip 2, left_knee 3, right_knee 6, left_ankle 7, right_ankle 7, left_toe 7, right_toe 7
- high_wide: left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, left_knee 3, right_knee 5, left_ankle 6, right_ankle 9, left_toe 6, right_toe 10
- behind: head 1, neck 1, left_shoulder 2, left_elbow 3, right_elbow 1, left_wrist 3, right_wrist 2, right_hip 1, left_knee 4, right_knee 2, left_ankle 7, right_ankle 2, left_toe 9, right_toe 2
- side_slow: none
- pitch_level: left_knee 1, left_ankle 5, left_toe 5

## 8. Stored cameras against the new ones

Same code, same five shots; only pitch_level's cameras differ.

| | stored (`fit_stored_cams/`) | **v2, lens offset (this fit)** |
|---|---|---|
| pictures used / answered | 197 / 210 | 209 / 210 |
| live left out, % | 4.0 (24.3) | 4.1 (24.1) |
| live left out, best of both (optimistic), % | 3.8 (22.7) | 4.1 (22.0) |
| live left out, ankles and toes, left/right fixed, % | 12.3 (49.4) | 12.2 (50.3) |
| live left out, within 0.1 s of contact, % | 3.6 | 3.5 |
| live joints rejected | 66 of 400 | 65 of 400 |
| high_wide left out, % | 4.1 (28.4) | 3.4 (28.5) |
| high_wide left out, best of both (optimistic), % | 3.6 (19.1) | 3.0 (17.8) |
| high_wide left out, ankles and toes, left/right fixed, % | 20.1 (58.0) | 19.9 (58.4) |
| high_wide left out, within 0.1 s of contact, % | 3.0 | 2.6 |
| high_wide joints rejected | 52 of 400 | 48 of 400 |
| behind left out, % | 4.4 (17.4) | 3.9 (19.5) |
| behind left out, best of both (optimistic), % | 4.3 (17.0) | 3.9 (17.1) |
| behind left out, ankles and toes, left/right fixed, % | 9.6 (35.3) | 10.0 (35.7) |
| behind left out, within 0.1 s of contact, % | 6.5 | 5.4 |
| behind joints rejected | 41 of 384 | 40 of 384 |
| side_slow left out, % | 2.7 (11.4) | 2.3 (7.9) |
| side_slow left out, best of both (optimistic), % | 2.6 (9.8) | 2.3 (7.6) |
| side_slow left out, ankles and toes, left/right fixed, % | 7.1 (41.5) | 5.5 (34.6) |
| side_slow left out, within 0.1 s of contact, % | 2.0 | 2.0 |
| side_slow joints rejected | 0 of 992 | 0 of 992 |
| pitch_level left out, % | 5.2 (10.2) | 2.7 (7.5) |
| pitch_level left out, best of both (optimistic), % | 5.2 (9.4) | 2.7 (6.8) |
| pitch_level left out, ankles and toes, left/right fixed, % | 6.9 (21.8) | 4.4 (14.5) |
| pitch_level left out, within 0.1 s of contact, % | 5.1 | 2.5 |
| pitch_level joints rejected | 8 of 976 | 11 of 1168 |
| high_wide free clock (+-60 ms), ms | -0.0 | +1.8 |
| behind free clock (+-60 ms), ms | -4.4 | -2.4 |
| side_slow free clock (+-60 ms), ms | +0.5 | +0.6 |
| pitch_level free clock (+-60 ms), ms | +15.5 | +5.6 |
| ball centre to ankle-toe line at contact, cm | 9.0 | 6.0 |
| standing toe height, cm | 9.7 | 8.9 |
| free fall, m/s2 | -9.9 | -9.9 |
| by-eye marks at contact, median % | 8.7 | 8.8 |
| wrists +330..+400 ms, left / right, cm | 7 / 50 | 8 / 52 |

## 9. Adding the tight shot (variant)

| | **five shots (this fit)** | six shots (`fit_six/`) |
|---|---|---|
| pictures used / answered | 209 / 210 | 234 / 235 |
| live left out, % | 4.1 (24.1) | 3.9 (23.4) |
| live left out, best of both (optimistic), % | 4.1 (22.0) | 3.9 (21.3) |
| live left out, ankles and toes, left/right fixed, % | 12.2 (50.3) | 10.7 (51.9) |
| live left out, within 0.1 s of contact, % | 3.5 | 3.6 |
| live joints rejected | 65 of 400 | 66 of 400 |
| high_wide left out, % | 3.4 (28.5) | 3.4 (28.8) |
| high_wide left out, best of both (optimistic), % | 3.0 (17.8) | 3.1 (17.4) |
| high_wide left out, ankles and toes, left/right fixed, % | 19.9 (58.4) | 19.8 (58.0) |
| high_wide left out, within 0.1 s of contact, % | 2.6 | 2.8 |
| high_wide joints rejected | 48 of 400 | 49 of 400 |
| behind left out, % | 3.9 (19.5) | 3.7 (20.5) |
| behind left out, best of both (optimistic), % | 3.9 (17.1) | 3.7 (18.1) |
| behind left out, ankles and toes, left/right fixed, % | 10.0 (35.7) | 10.3 (46.8) |
| behind left out, within 0.1 s of contact, % | 5.4 | 5.5 |
| behind joints rejected | 40 of 384 | 42 of 384 |
| side_slow left out, % | 2.3 (7.9) | 2.2 (8.0) |
| side_slow left out, best of both (optimistic), % | 2.3 (7.6) | 2.3 (7.5) |
| side_slow left out, ankles and toes, left/right fixed, % | 5.5 (34.6) | 5.7 (29.5) |
| side_slow left out, within 0.1 s of contact, % | 2.0 | 1.9 |
| side_slow joints rejected | 0 of 992 | 0 of 992 |
| pitch_level left out, % | 2.7 (7.5) | 2.8 (7.3) |
| pitch_level left out, best of both (optimistic), % | 2.7 (6.8) | 2.8 (6.8) |
| pitch_level left out, ankles and toes, left/right fixed, % | 4.4 (14.5) | 4.6 (13.3) |
| pitch_level left out, within 0.1 s of contact, % | 2.5 | 2.6 |
| pitch_level joints rejected | 11 of 1168 | 11 of 1168 |
| tight left out, % | - | 5.5 (21.1) |
| tight left out, best of both (optimistic), % | - | 5.4 (21.1) |
| tight left out, ankles and toes, left/right fixed, % | - | 9.1 (57.9) |
| tight left out, within 0.1 s of contact, % | - | 6.8 |
| tight joints rejected | - | 29 of 339 |
| high_wide free clock (+-60 ms), ms | +1.8 | +1.2 |
| behind free clock (+-60 ms), ms | -2.4 | -2.4 |
| side_slow free clock (+-60 ms), ms | +0.6 | +0.9 |
| pitch_level free clock (+-60 ms), ms | +5.6 | +5.7 |
| tight free clock (+-60 ms), ms | - | +16.5 |
| ball centre to ankle-toe line at contact, cm | 6.0 | 6.3 |
| standing toe height, cm | 8.9 | 9.9 |
| free fall, m/s2 | -9.9 | -9.9 |
| by-eye marks at contact, median % | 8.8 | 9.0 |
| wrists +330..+400 ms, left / right, cm | 8 / 52 | 8 / 51 |

How far the sixth shot moves the body, cm, median (largest):

| time | head+neck | shoulders | elbows+wrists | hips | knees | left ankle+toe | right ankle+toe |
|---|---|---|---|---|---|---|---|
| before contact, -460..-120 ms | 0.1 (1.2) | 0.2 (1.3) | 0.3 (2.0) | 0.6 (1.6) | 0.6 (2.1) | 0.8 (2.8) | 1.8 (7.8) |
| contact, -100..+100 ms | 0.6 (1.0) | 0.8 (2.1) | 1.2 (3.8) | 0.7 (1.2) | 0.4 (3.7) | 1.7 (6.4) | 0.4 (2.4) |
| after, +120..+460 ms | 0.7 (1.3) | 0.8 (1.3) | 0.6 (1.3) | 0.6 (0.9) | 1.3 (2.9) | 2.2 (4.0) | 0.9 (3.7) |

Tight shot's own clock freed alone (+-2 frames = 80 ms): +15.5 ms, that is contact at frame 1735.61.

**Chosen: five shots. The six-shot fit is kept as a variant.** The tight shot gives no clear gain:

- It looks at him from 1.6 degrees away from live, so it adds almost no new depth. Live's own left-out error improves a little (4.1 to 3.9 %), as expected from a near copy of its view; the others stay within 0.2 point, and behind's worst feet get worse (90th percentile 36 to 47 %).
- It does not help the kicking foot at contact: the foot is above the picture, or the model puts it on the wrong leg. From contact to +80 ms not one right ankle or toe from this shot is kept.
- The legs near contact move by 0.4 cm (right foot) and 1.7 cm (left foot) at the median. The two outside checks do not improve: standing toe 8.9 to 9.9 cm, ball to boot line 6.0 to 6.3 cm.
- Its own left-out error is the worst of the six (5.5 %, best clock shift +16 ms). Its cameras are all 'weak', and its contact frame was itself found by laying the earlier five-shot body on it, so this error is not fully independent.

## 10. Not yet redone

`experiments/checks/accuracy/summary.md` still says that its own refit differs from the saved `body.json` by up to 0.6 cm. That was the body saved before the camera file was last rebuilt; `experiments/checks/accuracy/reproduce.py` and `report.py` need a re-run to say so. `v2/ronaldo.json` is a copy of `body.json`: run `python3 v2/import_ronaldo.py` after every change of this fit.
