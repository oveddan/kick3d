# How accurate are the two 3D bodies? Evidence without ground truth

Issue #16. Cells are median (90th percentile) in cm unless said otherwise. Nothing here is measured against a true position: there is none for either clip. Ronaldo numbers are for the current `pipeline/ronaldo/auto/tri_fit.py` defaults (re-marked cameras `cameras_v2.json`, five shots, 209 of 210 pictures); `reproduce.py` refits it and differs from the saved `pipeline/ronaldo/auto/fit/body.json` by at most 0.0 cm at any joint and moment. Every script computes both clips (the word `keep-pulisic` reuses his cached numbers). Regenerate: `reproduce.py`, `disjoint.py`, `sensitivity.py`, `synthetic.py`, `synthetic.py splits`, `physical.py`, then `figures.py` and `report.py` (all `uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python experiments/checks/accuracy/<name>`).

## What changed from the first run (Ronaldo)

First run (`first_run.json`): stored cameras, 197 pictures, an earlier version of the fit, which can no longer be rerun. cm unless said otherwise; median (90th percentile). The sensitivity rows were an rms over the draws then and are a standard deviation now; the difference is below 0.05 cm per px.

| quantity | first run | now |
|---|---|---|
| disjoint cameras, 2 shots against the other 3, 10 splits: all joints | 11.5 (42.2) | 8.4 (41.5) |
| disjoint cameras, 2 shots against the other 3, 10 splits: trunk | 8.2 (17.9) | 5.8 (11.8) |
| disjoint cameras, 2 shots against the other 3, 10 splits: toes | 26.3 (94.6) | 24.5 (99.5) |
| disjoint cameras, 2 against 2, with the slow side shot: all joints | 14.7 (48.9) | 10.2 (48.0) |
| disjoint cameras, 2 against 2, with the slow side shot: trunk | 10.6 (21.3) | 6.5 (14.4) |
| disjoint cameras, 2 against 2, with the slow side shot: toes | 32.1 (102.0) | 30.1 (101.3) |
| disjoint cameras, 2 against 2, without the slow side shot: all joints | 15.3 (59.8) | 12.4 (59.2) |
| disjoint cameras, 2 against 2, without the slow side shot: trunk | 10.8 (20.8) | 7.2 (16.6) |
| disjoint cameras, 2 against 2, without the slow side shot: toes | 43.9 (104.4) | 44.8 (107.9) |
| sensitivity, fit, all joints, cm sd per px (all cameras at once) | 1.15 | 1.17 |
| sensitivity, per-moment triangulation, cm sd per px | 1.41 | 1.34 |
| synthetic recovered error, all joints | 4.3 (9.3) | 4.1 (8.9) |
| synthetic, kicking ankle within 0.1 s of contact | 5.6 (11.3) | 5.6 (11.2) |
| synthetic, kicking toe within 0.1 s of contact | 7.4 (13.9) | 6.8 (13.3) |
| peak ankle speed bias, smoothing alone, m/s | -0.4 | -0.5 |
| peak toe speed bias, smoothing alone, m/s | -0.6 | -0.7 |
| peak ankle speed bias, all errors, m/s | -0.1 | -0.1 |
| peak toe speed bias, all errors, m/s | -0.5 | -0.7 |
| peak ankle speed bias, all errors, faster truth, m/s | -1.1 | -1.7 |
| peak toe speed bias, all errors, faster truth, m/s | -2.2 | -2.7 |
| standing toe height, fit | 9.5 | 9.0 |
| standing toe height, per moment, kept 2D | 17.2 | 12.4 |
| ball centre to boot line at contact, fit | 9.0 | 6.1 |
| ball centre to boot line at contact, per moment, kept 2D | 8.3 | 7.5 |
| synthetic test, head/shoulders/hips: scaled error | 3.9 (7.6) | 3.1 (5.7) |
| synthetic test, head/shoulders/hips: synthetic recovery error | 3.3 (6.0) | 3.1 (5.7) |
| synthetic test, elbows/wrists: scaled error | 4.5 (11.2) | 4.3 (11.0) |
| synthetic test, elbows/wrists: synthetic recovery error | 4.5 (8.4) | 4.3 (8.1) |
| synthetic test, knees: scaled error | 6.0 (14.0) | 5.4 (13.7) |
| synthetic test, knees: synthetic recovery error | 4.6 (8.6) | 4.4 (8.2) |
| synthetic test, ankles: scaled error | 8.2 (24.3) | 8.4 (24.2) |
| synthetic test, ankles: synthetic recovery error | 6.2 (12.8) | 5.9 (12.4) |
| synthetic test, toes: scaled error | 9.8 (29.3) | 9.6 (29.6) |
| synthetic test, toes: synthetic recovery error | 7.3 (14.9) | 6.9 (14.1) |
| synthetic test, all: scaled error | 5.0 (14.7) | 4.1 (15.0) |
| synthetic test, all: synthetic recovery error | 4.3 (9.3) | 4.1 (8.9) |

## How large could the error be?

**Synthetic recovery error**: the fitted body is declared true, filmed again with errors we chose, and fitted again. It says how well the chain undoes those errors. It is not a bound in either direction: errors we left out would make the true error larger, noise we made too large would make it smaller. **Scaled error**: the same, multiplied by how much more the real clip's camera sets disagree than the synthetic copy's do (never scaled down; the 90th percentile at least as much as the median). That is a rule of thumb: it assumes the error of the full fit grows in step with the disagreement between subsets. The 90th percentiles of knees, ankles and toes are scaled by subsets whose legs partly came out swapped, so read them as a pessimistic scenario, not as a frequency.

### Ronaldo, five shots

| joints | synthetic recovery error | scaled error (rule of thumb) | scale used, median / p90 | of which cameras, 1 px rms (sd) | 3 px rms (sd) |
|---|---|---|---|---|---|
| head/shoulders/hips | 3.1 (5.7) | 3.1 (5.7) | 1.00 / 1.00 | 1.1 | 3.4 |
| elbows/wrists | 4.3 (8.1) | 4.3 (11.0) | 1.00 / 1.37 | 1.2 | 3.5 |
| knees | 4.4 (8.2) | 5.4 (13.7) | 1.23 / 1.68 | 1.2 | 3.5 |
| ankles | 5.9 (12.4) | 8.4 (24.2) | 1.42 / 1.95 | 1.2 | 3.7 |
| toes | 6.9 (14.1) | 9.6 (29.6) | 1.39 / 2.09 | 1.3 | 3.8 |
| all | 4.1 (8.9) | 4.1 (15.0) | 1.00 / 1.68 | 1.2 | 3.5 |

In one sentence: In a simulation built on the fitted body itself, the five-shot chain recovers his trunk to 3 cm (6), scaled 3 (6) and his toes to 7 cm (14), scaled 10 (30); median (90th percentile). The scaled numbers rest on a rule of thumb, nothing was compared with a true position, and mistakes that all views share are not in it.

### Pulisic, three shots

| joints | synthetic recovery error | scaled error (rule of thumb) | scale used, median / p90 | of which cameras, 1 px rms (sd) | 3 px rms (sd) |
|---|---|---|---|---|---|
| head/shoulders/hips | 2.4 (4.1) | 5.5 (9.5) | 2.33 / 2.33 | 1.8 | 5.4 |
| elbows/wrists | 3.2 (6.8) | 5.4 (11.6) | 1.69 / 1.69 | 1.8 | 5.4 |
| knees | 3.2 (6.1) | 6.0 (11.4) | 1.86 / 1.86 | 1.8 | 5.4 |
| ankles | 3.7 (8.8) | 6.4 (15.1) | 1.71 / 1.71 | 1.9 | 5.5 |
| toes | 4.7 (10.0) | 6.8 (14.5) | 1.45 / 1.45 | 1.9 | 5.5 |
| all | 3.0 (6.6) | 5.7 (12.5) | 1.91 / 1.91 | 1.8 | 5.4 |

In one sentence: In the same kind of simulation the three-shot chain recovers his trunk to 2 cm (4), scaled 6 (10) and his toes to 5 cm (10), scaled 7 (14); median (90th percentile). The scale comes from camera pairs that share a camera. Just before contact the automatic kicking foot lies 16-43 cm from the hand-marked body, so the averages do not describe that moment.

These are averages over the whole clip. For Pulisic the scale is weaker evidence, because any two of his camera pairs share a camera and so hide that camera's error. His pairs disagree about twice as much as the synthetic copy's: something is missing from the simulation, and these tests do not say what (camera position, a steady 2D offset and the noise model are all candidates).

**Not covered:**

- mistakes the body model makes in every view at once: a joint placed consistently off the anatomical centre, or two views agreeing on a wrong blurred foot. Pulisic's kicking foot is a known case: 16-25 cm (ankle) and 38-43 cm (toe) from the hand-marked body at -4 and -2 frames, with only one to three views kept (`experiments/body/baseline/sam3d/fit_kick/summary.md`);
- camera position error (only pan, tilt and zoom were perturbed) and lens error, including pitch_level's lens offset, itself known only to 0.38-0.69 m (`pipeline/ronaldo/cam2/summary.md`);
- the assumed 105 x 68 m pitch (for Ronaldo the width is checked to about 0.5 m, the length is not verified) and a pitch that is not flat;
- real motion faster than the spline and smoothness prior allow, beyond the one faster 'truth' tried below;
- for Pulisic, left/right mistakes: the synthetic copy starts with them solved.

## 1. Disjoint cameras (Ronaldo)

Each body is built from nothing (start, left/right, outlier rejection) from its own shots only; compared at the same 40 moments in every row, -460 to +320 ms, where every shot has pictures. All 10 splits could be fitted.

| comparison | head/shoulders/hips | elbows/wrists | knees | ankles | toes | all |
|---|---|---|---|---|---|---|
| two shots against the other three, 10 splits | 5.8 (11.8) | 7.6 (26.4) | 12.1 (46.4) | 21.3 (80.5) | 24.5 (99.5) | 8.4 (41.5) |
| the same, synthetic copy (60 runs) | 6.1 (11.9) | 9.1 (19.3) | 9.9 (27.6) | 15.0 (41.3) | 17.6 (47.5) | 8.8 (24.8) |
| slow side shot in the pair | 5.6 (10.0) | 7.2 (20.7) | 11.4 (44.4) | 17.0 (70.3) | 20.9 (85.8) | 8.0 (31.4) |
| slow side shot in the three | 5.9 (13.4) | 7.9 (30.1) | 12.8 (48.0) | 24.0 (84.8) | 27.5 (104.7) | 8.7 (46.6) |
| two against two, 12 splits using the slow side shot | 6.5 (14.4) | 9.8 (33.5) | 14.9 (50.4) | 25.1 (83.0) | 30.1 (101.3) | 10.2 (48.0) |
| two against two, 3 splits without it | 7.2 (16.6) | 11.2 (44.9) | 18.1 (50.8) | 38.0 (89.9) | 44.8 (107.9) | 12.4 (59.2) |

How far each subset lands from the five-shot body (not independent of it: the subset's own shots are in both). Compared at equal size: two shots with the slow side shot 4.8 (18.4) for all joints, 10.3 (34.8) for toes, without it 5.3 (41.8) for all joints, 16.9 (95.5) for toes; three shots with it 2.7 (10.4) for all joints, 5.7 (23.1) for toes, without it 3.0 (18.8) for all joints, 8.8 (69.3) for toes. So the five-shot legs depend strongly on that shot (the other four were not tested this way).

| pair | angle between its views | widest angle in the three | head/shoulders/hips | elbows/wrists | knees | ankles | toes | all | kicking foot, +-0.1 s | constant shift x, y, z |
|---|---|---|---|---|---|---|---|---|---|---|
| side_slow+pitch_level | 22° | 85° | 6.5 (10.0) | 9.7 (23.1) | 13.8 (47.0) | 20.2 (70.3) | 27.0 (84.0) | 9.7 (37.3) | 11.2 (27.9) | +5, -0, -0 |
| live+high_wide | 28° | 68° | 8.0 (19.6) | 13.3 (59.4) | 18.8 (59.3) | 37.7 (75.8) | 45.2 (96.1) | 14.2 (63.0) | 15.3 (26.5) | -2, -5, +1 |
| high_wide+side_slow | 40° | 84° | 3.9 (7.3) | 6.1 (12.3) | 8.1 (42.0) | 14.1 (67.1) | 17.7 (78.7) | 6.6 (28.3) | 13.5 (18.4) | +1, +1, -0 |
| behind+pitch_level | 46° | 67° | 5.8 (9.2) | 7.6 (17.2) | 11.8 (48.1) | 19.7 (87.9) | 22.7 (113.3) | 7.8 (38.4) | 17.1 (22.7) | +3, +3, +0 |
| high_wide+pitch_level | 56° | 68° | 4.9 (9.2) | 6.5 (11.5) | 9.0 (41.6) | 15.5 (74.7) | 16.6 (93.5) | 7.1 (28.6) | 7.6 (12.3) | -1, -1, +2 |
| live+behind | 61° | 56° | 6.0 (11.1) | 9.4 (44.0) | 18.0 (48.1) | 29.6 (105.8) | 39.3 (132.9) | 10.2 (61.8) | 58.8 (97.2) | -4, +3, -1 |
| live+side_slow | 67° | 85° | 5.3 (15.4) | 8.2 (25.6) | 10.1 (51.7) | 15.5 (79.9) | 18.4 (110.7) | 8.1 (30.5) | 9.4 (19.9) | -0, -3, -2 |
| behind+side_slow | 68° | 84° | 6.2 (9.8) | 5.9 (15.9) | 12.4 (34.9) | 17.9 (52.3) | 19.9 (71.4) | 7.4 (29.9) | 15.6 (38.4) | +3, +4, -2 |
| live+pitch_level | 84° | 85° | 5.1 (15.3) | 6.4 (26.6) | 6.8 (33.7) | 15.7 (47.3) | 17.8 (61.5) | 6.8 (28.1) | 5.1 (17.4) | -2, -3, +1 |
| high_wide+behind | 85° | 84° | 6.0 (13.3) | 7.7 (17.5) | 19.4 (53.2) | 34.1 (93.1) | 44.5 (104.8) | 9.6 (51.1) | 7.8 (22.0) | -1, +4, +1 |

- Badly conditioned pairs (lines of sight under 45° apart): side_slow+pitch_level (22°), live+high_wide (28°), high_wide+side_slow (40°); behind+pitch_level (46°) is on the edge.
- Viewing angle: over the 15 two-against-two splits the rank correlation of the narrower angle with the trunk disagreement is now only -0.25 (p 0.36; first run -0.55), so no clear relation is shown: high_wide+side_slow is narrow and agrees best.
- The 90th percentiles of ankles and toes (80-100 cm over the ten splits) are at least partly wrong legs, not wrong depth. In live+high_wide 18%, live+behind 28%, live+side_slow 15%, high_wide+behind 30%, high_wide+pitch_level 15%, behind+pitch_level 15%, side_slow+pitch_level 20% of the moments the two bodies' legs match better with left and right exchanged.
- Pulisic: no disjoint split exists with three cameras. Pairs that share one camera differ by share front: 5.5 (10.8); share side: 8.7 (19.2); share live: 10.7 (21.6); together 8.2 (17.0), against 4.3 (12.5) in the synthetic copy.

## 2. Sensitivity to cameras and clocks

All cameras wrong together, constant over each shot (100 draws): pan and tilt each with this sd in pixels at the picture centre, zoom with this sd at 500 px from it. Standard deviation in cm of the re-solved fit; it scales linearly, so the 1 px rows are cm per px.

**Ronaldo**

| joints, 1 px rms | 3D | pitch x | pitch y | height z | along live | along high_wide | along behind | along side_slow | along pitch_level |
|---|---|---|---|---|---|---|---|---|---|
| head/shoulders/hips | 1.12 | 0.65 | 0.77 | 0.48 | 0.59 | 0.74 | 0.65 | 0.83 | 0.83 |
| elbows/wrists | 1.16 | 0.68 | 0.80 | 0.50 | 0.60 | 0.76 | 0.66 | 0.87 | 0.86 |
| knees | 1.17 | 0.68 | 0.82 | 0.49 | 0.62 | 0.79 | 0.66 | 0.89 | 0.88 |
| ankles | 1.24 | 0.72 | 0.88 | 0.51 | 0.65 | 0.84 | 0.69 | 0.96 | 0.94 |
| toes | 1.28 | 0.75 | 0.90 | 0.52 | 0.67 | 0.85 | 0.72 | 0.99 | 0.97 |
| all | 1.17 | 0.68 | 0.81 | 0.50 | 0.61 | 0.78 | 0.67 | 0.89 | 0.87 |
| all, 3 px rms | 3.51 | 2.05 | 2.45 | 1.48 | 1.84 | 2.35 | 2.00 | 2.67 | 2.63 |

Per-moment triangulation instead of the fit: 1.34 cm per px. If the error is new in every picture instead of constant: 0.76. Most of it moves the whole body: relative to his own trunk only 0.2 (0.6) cm per px is left.

**Pulisic**

| joints, 1 px rms | 3D | pitch x | pitch y | height z | along live | along side | along front |
|---|---|---|---|---|---|---|---|
| head/shoulders/hips | 1.81 | 1.27 | 1.07 | 0.70 | 1.18 | 1.08 | 1.26 |
| elbows/wrists | 1.82 | 1.28 | 1.06 | 0.73 | 1.17 | 1.06 | 1.27 |
| knees | 1.80 | 1.27 | 1.06 | 0.70 | 1.18 | 1.07 | 1.26 |
| ankles | 1.85 | 1.28 | 1.12 | 0.74 | 1.22 | 1.13 | 1.27 |
| toes | 1.86 | 1.27 | 1.12 | 0.77 | 1.22 | 1.13 | 1.26 |
| all | 1.82 | 1.27 | 1.08 | 0.72 | 1.19 | 1.09 | 1.27 |
| all, 3 px rms | 5.42 | 3.82 | 3.18 | 2.16 | 3.56 | 3.21 | 3.79 |

Per-moment triangulation instead of the fit: 1.82 cm per px. If the error is new in every picture instead of constant: 1.31. Most of it moves the whole body: relative to his own trunk only 0.1 (0.5) cm per px is left.

One camera at a time, median (p90) shift of all joints, re-solved fit. Pan, tilt, zoom by 1 px (3 px is three times as much); clock by half and one frame of that shot (one frame is 40 ms of real time in live, high_wide and behind, 13 ms in the two slow replays, 17 ms for Pulisic). A zoom step is 1 px at the player's distance from the picture centre, at least 100 px. In the last column, toes only.

| clip, shot | pan 1 px | tilt 1 px | zoom 1 px | clock 1/2 frame | clock 1 frame | clock 1 frame, toes |
|---|---|---|---|---|---|---|
| ronaldo, live | 0.5 (0.7) | 0.2 (0.3) | 0.3 (0.7) | 1.5 (4.0) | 2.7 (6.7) | 3.5 (10.0) |
| ronaldo, high_wide | 0.4 (0.5) | 0.2 (0.3) | 0.3 (0.6) | 1.6 (3.2) | 2.7 (5.0) | 3.0 (7.6) |
| ronaldo, behind | 0.5 (0.8) | 0.2 (0.4) | 0.3 (0.9) | 1.0 (3.0) | 1.7 (5.2) | 3.0 (9.1) |
| ronaldo, side_slow | 0.2 (0.3) | 0.1 (0.2) | 0.2 (0.3) | 0.5 (1.6) | 1.0 (3.1) | 1.9 (6.0) |
| ronaldo, pitch_level | 0.4 (0.5) | 0.2 (0.3) | 0.4 (0.9) | 0.6 (1.4) | 1.3 (2.8) | 2.0 (4.6) |
| pulisic, live | 0.6 (0.6) | 0.4 (0.5) | 0.6 (0.6) | 0.6 (1.2) | 1.1 (2.3) | 1.4 (3.0) |
| pulisic, side | 0.9 (1.1) | 0.4 (0.6) | 0.4 (0.8) | 0.8 (2.1) | 1.6 (4.0) | 3.0 (6.2) |
| pulisic, front | 0.7 (0.7) | 0.3 (0.3) | 0.6 (0.8) | 1.5 (2.7) | 2.9 (5.5) | 3.6 (8.0) |

Refitted from nothing (20 key cases, Ronaldo): medians within a few mm of the frozen version, but a one-frame clock error can flip which 2D joints are kept, and then toes move far more (worst case behind clock -1 frame: 5.5 (21.9)).
So 1-3 px of camera error is worth about 1-3.5 cm (Ronaldo) or 2-5 cm (Pulisic), mostly as a shift of the whole body. Two or three cameras alone are more sensitive: in the synthetic copy camera errors by themselves make disjoint sets disagree by 4.8 (7.8), 2D noise by itself by 7.5 (21.8), everything together by 8.8 (24.8).

## 3. Synthetic end to end (Ronaldo)

The adopted body is filmed again by the real cameras at the real times. Fits that broke down: 0 of 300 (they would be missing from the table); in the one-ingredient splits 0. 2D noise: the real residuals of each shot, whole pictures at a time, outliers and swap rates included. Cameras: constant per shot with sd = that shot's median held-out paint error (live 1.28, high_wide 1.34, behind 2.6, side_slow 1.4, pitch_level 2.23 px), plus 0.3 of it per picture (pitch_level: the camera file stores a per-picture median over markings each left out in turn, not the fixed held-out set of the other shots; the per-picture rms of the same residuals would be about 2.9 px). Clocks: uniform within half a frame of each shot.

| trials | head/shoulders/hips | elbows/wrists | knees | ankles | toes | kicking ankle, +-0.1 s | kicking toe, +-0.1 s | peak ankle speed: true, bias +- sd, m/s | peak toe speed: true, bias +- sd, m/s |
|---|---|---|---|---|---|---|---|---|---|
| everything (60) | 3.1 (5.7) | 4.3 (8.1) | 4.4 (8.2) | 5.9 (12.4) | 6.9 (14.1) | 5.6 (11.2) | 6.8 (13.3) | 11.2, -0.1 +- 0.7 | 14.8, -0.7 +- 0.9 |
| 2D noise only (24) | 2.0 (3.7) | 3.0 (5.7) | 3.4 (6.8) | 4.5 (10.1) | 5.6 (12.2) | 3.8 (8.8) | 5.0 (10.8) | 11.2, -0.0 +- 0.6 | 14.8, -0.4 +- 0.7 |
| cameras only (24) | 2.1 (3.4) | 2.1 (3.4) | 2.1 (3.3) | 2.2 (3.5) | 2.2 (3.6) | 2.1 (3.1) | 2.2 (3.6) | 11.2, -0.4 +- 0.1 | 14.8, -0.7 +- 0.1 |
| clocks only (24) | 1.1 (2.4) | 1.7 (3.9) | 1.4 (3.5) | 2.0 (5.5) | 2.2 (6.2) | 2.6 (5.4) | 3.2 (7.0) | 11.2, -0.5 +- 0.3 | 14.8, -0.9 +- 0.4 |
| everything, no clock error (24) | 2.9 (5.3) | 3.8 (7.0) | 4.1 (7.9) | 5.1 (10.9) | 6.1 (12.8) | 4.4 (9.1) | 5.4 (11.2) | 11.2, -0.1 +- 0.6 | 14.8, -0.4 +- 0.7 |
| nothing wrong (1) | 0.4 (0.7) | 0.5 (1.0) | 0.4 (0.9) | 0.5 (1.3) | 0.6 (1.2) | 0.6 (1.1) | 0.8 (1.7) | 11.2, -0.5 +- 0.0 | 14.8, -0.7 +- 0.0 |
| everything, faster truth (30) | 3.2 (5.8) | 4.5 (8.4) | 4.7 (8.6) | 6.3 (13.9) | 7.4 (16.2) | 6.0 (12.1) | 7.2 (14.9) | 12.9, -1.7 +- 0.8 | 17.6, -2.7 +- 0.9 |
| nothing wrong, faster truth (1) | 0.7 (1.5) | 1.1 (2.5) | 1.0 (2.4) | 1.3 (3.3) | 1.8 (4.5) | 0.9 (2.4) | 1.8 (3.7) | 12.9, -1.7 +- 0.0 | 17.6, -2.5 +- 0.0 |
| everything + blur 1/50 (mean) (24) | 3.2 (5.7) | 4.4 (8.0) | 4.6 (8.3) | 5.9 (12.6) | 6.9 (14.4) | 5.7 (11.5) | 7.2 (13.8) | 11.2, -0.1 +- 0.9 | 14.8, -0.6 +- 1.0 |
| blur alone 1/50 (mean) (1) | 0.4 (0.7) | 0.5 (1.0) | 0.4 (0.9) | 0.6 (1.5) | 0.6 (1.6) | 0.7 (1.4) | 1.0 (1.9) | 11.2, -0.6 +- 0.0 | 14.8, -0.9 +- 0.0 |
| blur alone 1/100 (mean) (1) | 0.4 (0.7) | 0.5 (1.0) | 0.4 (0.9) | 0.5 (1.3) | 0.6 (1.3) | 0.7 (1.2) | 0.9 (1.7) | 11.2, -0.5 +- 0.0 | 14.8, -0.8 +- 0.0 |
| blur alone 1/50 (random) (12) | 0.4 (0.7) | 0.5 (1.0) | 0.5 (1.0) | 1.0 (2.5) | 1.2 (3.1) | 1.4 (3.0) | 1.9 (4.2) | 11.2, -0.4 +- 0.5 | 14.8, -1.0 +- 0.9 |
| blur alone 1/100 (random) (12) | 0.4 (0.7) | 0.5 (1.0) | 0.4 (0.9) | 0.7 (1.6) | 0.8 (2.1) | 0.8 (2.0) | 1.1 (2.8) | 11.2, -0.5 +- 0.4 | 14.8, -0.9 +- 0.6 |
| blur alone 1/50 (late) (1) | 0.5 (0.8) | 0.5 (1.0) | 0.8 (1.7) | 4.0 (7.6) | 4.5 (9.9) | 5.8 (9.4) | 6.4 (12.4) | 11.2, -0.6 +- 0.0 | 14.8, -0.8 +- 0.0 |
| blur alone 1/100 (late) (1) | 0.5 (0.7) | 0.5 (1.0) | 0.6 (1.3) | 2.3 (4.3) | 2.5 (5.9) | 3.5 (5.7) | 3.7 (7.5) | 11.2, -0.5 +- 0.0 | 14.8, -0.7 +- 0.0 |
| **Pulisic**, everything (40) | 2.4 (4.1) | 3.2 (6.8) | 3.2 (6.1) | 3.7 (8.8) | 4.7 (10.0) | 6.7 (12.6) | 8.0 (15.5) | 13.7, -1.0 +- 1.4 | 15.4, -0.3 +- 1.8 |

- Is the noise realistic? Error in the fit, % of height, real then synthetic: live 2.5 (20.9) / 3.0 (19.5), kept 84% / 84%; high_wide 2.2 (15.9) / 2.8 (15.2), kept 88% / 88%; behind 2.5 (14.6) / 3.2 (14.4), kept 90% / 90%; side_slow 1.6 (3.5) / 1.6 (3.5), kept 100% / 100%; pitch_level 2.0 (4.6) / 2.3 (5.0), kept 99% / 99%. The kept shares agree; the synthetic copy is somewhat worse than the real clip in the typical case for live, high_wide, behind and pitch_level, so its noise is, if anything, generous there.
- The synthetic copy reproduces the median disagreement between camera sets (8.8 (24.8) against 8.4 (41.5)) but not its tail, above all in ankles and toes. So the medians for trunk, arms and all joints are not scaled at all and rest on the simulation alone.
- Foot speed: with every error on, the ankle's peak comes out -0.1 and the toe's -0.7 m/s off. The smoothing alone takes -0.7 m/s off the toe's peak. If the real foot is faster than the adopted body (a truth peaking at 17.6 m/s, the looser fit), the toe comes out -2.7 +- 0.9 and the ankle -1.7 +- 0.8 m/s. The true bias depends on how sharp the real motion is, which we do not know.
- Blur (shutter assumed 1/50 or 1/100 s, not known; the two slow replays are capped at 1/75): if the model marks the middle of the streak, blur costs almost nothing. If it always marks one end, the toe is off by 3.7 (7.5) at 1/100 and 6.4 (12.4) at 1/50 near contact, with little effect on speed. Losing the foot altogether in a blurred picture is not simulated beyond the real outliers.

## 4. Unforced checks

Bone lengths from per-moment triangulation, before any bone is held constant. Spread = sd over the moments, in brackets the sd in % of the length. 'Kept' uses the 2D joints the fit accepted, so it is not fully free of the fit; 'all' uses everything, with the fit's left/right.

| bone | Ronaldo, all 2D | Ronaldo, kept | Pulisic, all 2D | Pulisic, kept | Pulisic, hand-marked body |
|---|---|---|---|---|---|
| upper arm | 3.8 (14 %) | 3.4 (12 %) | 3.7 (14 %) | 2.6 (10 %) | 1.1 (4 %) |
| forearm | 4.5 (18 %) | 3.1 (12 %) | 3.0 (12 %) | 4.0 (16 %) | 1.0 (4 %) |
| thigh | 3.7 (10 %) | 2.8 (7 %) | 3.8 (9 %) | 2.8 (7 %) | 0.9 (2 %) |
| shank | 4.3 (12 %) | 3.4 (8 %) | 4.5 (12 %) | 3.2 (8 %) | 1.4 (4 %) |
| foot | 1.7 (10 %) | 2.2 (12 %) | 2.3 (12 %) | 2.3 (12 %) | 1.2 (6 %) |
| shoulder width | 4.3 (13 %) | 2.4 (7 %) | 2.5 (7 %) | 2.5 (8 %) | 5.5 (18 %) |
| hip width | 2.8 (23 %) | 2.1 (17 %) | 1.6 (10 %) | 1.5 (10 %) | 0.8 (6 %) |

Contacts seen in the pictures (chosen by eye), height above z = 0. A planted boot's toe joint should be at roughly 2-4 cm, its ankle at 8-10, a planted hand's wrist at 4-10 (from general anatomy, not measured).

| clip | body | contact | height, cm: mean (range) |
|---|---|---|---|
| ronaldo | fit | planted right toe, -430..-330 ms | 9.0 (6.6 to 10.5) |
| ronaldo | fit | same foot's ankle | 12.8 (12.0 to 13.3) |
| ronaldo | fit | slide of planted toe | 2.9 cm sideways |
| ronaldo | fit | planted hand (left_wrist), +330..+400 ms | 7.9 (5.1 to 11.7) |
| ronaldo | fit | slide of planted hand | 8.0 cm sideways |
| ronaldo | per moment, kept 2D | planted right toe, -430..-330 ms | 12.4 (9.2 to 16.1) |
| ronaldo | per moment, kept 2D | same foot's ankle | 20.5 (18.8 to 22.4) |
| ronaldo | per moment, kept 2D | slide of planted toe | 3.5 cm sideways |
| ronaldo | per moment, kept 2D | planted hand (left_wrist), +330..+400 ms | 13.3 (8.5 to 18.9) |
| ronaldo | per moment, kept 2D | slide of planted hand | 8.9 cm sideways |
| pulisic | fit | planted right toe, -20..-14 | 1.5 (1.2 to 1.7) |
| pulisic | fit | same foot's ankle | 7.6 (6.2 to 10.7) |
| pulisic | fit | slide of planted toe | 0.8 cm sideways |
| pulisic | fit | planted hand (left_wrist), +16..+20 | 7.1 (3.5 to 10.6) |
| pulisic | fit | slide of planted hand | 4.1 cm sideways |
| pulisic | fit | hips and shoulders, on his back, +28..+30 | 10.9 (6.4 to 16.1) |
| pulisic | per moment, kept 2D | planted right toe, -20..-14 | 1.5 (1.3 to 1.7) |
| pulisic | per moment, kept 2D | same foot's ankle | 7.5 (5.9 to 10.8) |
| pulisic | per moment, kept 2D | slide of planted toe | 1.0 cm sideways |
| pulisic | per moment, kept 2D | planted hand (left_wrist), +16..+20 | 7.1 (3.4 to 10.5) |
| pulisic | per moment, kept 2D | slide of planted hand | 4.1 cm sideways |
| pulisic | per moment, kept 2D | hips and shoulders, on his back, +28..+30 | 11.2 (7.4 to 16.0) |
| pulisic | hand-marked body | planted right toe, -20..-14 | 0.2 (0.0 to 0.4) |
| pulisic | hand-marked body | same foot's ankle | 10.3 (8.0 to 15.2) |
| pulisic | hand-marked body | slide of planted toe | 1.2 cm sideways |
| pulisic | hand-marked body | planted hand (left_wrist), +16..+20 | 5.2 (2.3 to 8.4) |
| pulisic | hand-marked body | slide of planted hand | 0.8 cm sideways |
| pulisic | hand-marked body | hips and shoulders, on his back, +28..+30 | 10.6 (8.3 to 15.1) |

- Ronaldo's standing toe joint sits high: 9 cm in the fit, 12 cm before smoothing, against the 2-4 expected. The re-marked pitch_level cameras are usable at that time (none rated 'fail') and the height remains, so failed cameras are not the reason. This is a warning sign, not a measured error: the expected height is general anatomy, and it assumes the model's toe joint is where that anatomy puts it.
- Pulisic's standing foot and landing are within a few cm of the expected heights.
- The hand Ronaldo lands on is the LEFT one, in the fit, in `pipeline/ronaldo/auto/fit/summary.md` and in the side picture.

Boot to ball at contact (ball from its own flight fit). The ball's radius is 11 cm, so centre to ankle-toe line should be about 11-18.

| clip | body | ball centre to boot line | to toe | to ankle |
|---|---|---|---|---|
| ronaldo | fit | 6.1 | 6.1 | 25.0 |
| ronaldo | per moment, kept 2D | 7.5 | 7.5 | 26.6 |
| pulisic | fit | 1.7 | 4.8 | 14.8 |
| pulisic | per moment, kept 2D | 2.0 | 4.8 | 13.8 |
| pulisic | hand-marked body | 5.1 | 11.0 | 11.0 |

All of this is a plausibility check, not a test with a pass mark: the ankle-toe line stands in for the boot, whose shape is not modelled, contact is taken as exactly 0 ms, and the ball's own error is not included. Ronaldo's 6.1 cm is closer than a touching boot should allow (11). Holding the ball where it is and moving only his body by -5 / +5 ms gives 10.0 / 5.7 cm, by -10 / +10 ms 15.4 / 8.2 cm. Pulisic's 1.7 cm has the same problem, more strongly. The check says that foot, ball, contact time or the 11-18 cm expectation is off by several cm, not which.

Figures: `disjoint.jpg`, `sensitivity.jpg`, `synthetic.jpg`. All numbers: `results.json`.
