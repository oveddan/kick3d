# Roboflow's hosted pitch keypoint models as the front end of the automatic camera

**Result: they work on the two live wide shots and almost nowhere else.** With autocam's solver, paint step and accept/refuse rule unchanged, `soccer-field-localization/9` gives an accepted camera in 14 of 70 frames and `football-field-detection-f07vi/15` in 9 of 70. PnLCalib gave 42 of 70 and the classical search 36 of 70 on the same frames. On the frames that PnLCalib also gets accepted, the hosted cameras are about as close to the hand ones: median per-frame mean 1.9 against 1.8 px (14 frames, localization/9) and 1.5 against 1.2 px (9 frames, football/15). The paint step does the precise part: before it, the accepted hosted cameras are 82 to 88 px off at the median.

The hand cameras are **not ground truth**. "Px" is disagreement with them, in 1920 x 1080 pictures. This compares two whole front ends, not keypoints alone: PnLCalib also gives lines, and the hosted points that pass the threshold are all given confidence 1.

## Comparison

Accepted / frames, then median of the per-frame mean px / worst per-frame mean px / worst single point px. Development shots: Pulisic front, Pulisic side, Ronaldo live, Ronaldo side_slow. Other shots: Pulisic live, low, in-goal; Ronaldo high_wide, behind, pitch_level.

| | soccer-field-localization/9 | football-field-detection/15 | PnLCalib MV | classical |
|---|---|---|---|---|
| contact, development shots | 1/4: 0.9 / 0.9 / 2.7 | 1/4: 0.9 / 0.9 / 2.4 | 3/4: 1.3 / 4.9 / 17.3 | 4/4: 3.1 / 8.4 / 23.1 |
| contact, other shots | 1/6: 2.0 / 2.0 / 7.0 | 0/6 | 3/6: 1.8 / 2.1 / 7.6 | 3/6: 1.9 / 2.3 / 7.6 |
| other frames, development shots | 6/24: 0.9 / 3.1 / 9.4 | 5/24: 1.2 / 1.6 / 7.2 | 18/24: 1.6 / 5.1 / 23.6 | 16/24: 1.5 / 21.7 / 71.0 |
| other frames, other shots | 6/36: 2.0 / 2.3 / 7.6 | 3/36: 2.0 / 2.1 / 7.6 | 18/36: 2.0 / 8.3 / 24.8 | 13/36: 1.8 / 2.6 / 8.0 |

The smaller worst-case numbers are not a sign of better cameras: these models only get through on the easy shots.

Accepted frames out of 7 per shot (contact + 6 others):

| shot | soccer-field-localization/9 | football-field-detection/15 | PnLCalib MV | classical |
|---|---|---|---|---|
| Pulisic live | 7 | 3 | 7 | 7 |
| Pulisic front * | 0 | 0 | 5 | 2 |
| Pulisic side * | 0 | 0 | 7 | 7 |
| Pulisic low | 0 | 0 | 3 | 0 |
| Pulisic in-goal | 0 | 0 | 0 | 0 |
| Ronaldo live * | 6 | 6 | 7 | 7 |
| Ronaldo high_wide | 0 | 0 | 5 | 6 |
| Ronaldo behind | 0 | 0 | 6 | 3 |
| Ronaldo side_slow * | 1 | 0 | 2 | 4 |
| Ronaldo pitch_level | 0 | 0 | 0 | 0 |

\* = development shot.

## Raw keypoint error, before any solver

Distance from a detected point to where the hand camera puts that pitch point, all detected points of a group pooled, confidence 0.05 and up. Which goal the ids are read against is picked per frame with the hand camera, which helps every model. Frames with no detection add nothing. PnLCalib is measured the same way on the same 32 places at confidence 0.3 (its error is about the same at other limits, see `results.json`).

| median px | soccer-field-localization/9 | football-field-detection/15 | PnLCalib MV |
|---|---|---|---|
| contact, development shots | 46 | 105 | 5.2 |
| contact, other shots | 163 | 376 | 4.3 |
| other frames, development shots | 144 | 190 | 4.5 |
| other frames, other shots | 159 | 323 | 4.8 |
| Ronaldo live, all 7 frames | 53 | 87 | 6.8 |
| Pulisic live, all 7 frames | 113 | 211 | 7.1 |

These medians leave out points the hand camera puts outside the picture: 93 of 310 for localization/9, 398 of 807 for football/15, 1 of 339 for PnLCalib, over all 70 frames. Counting them would make the hosted medians higher, not lower. Within 30 px of the hand camera: 22 of 310, 10 of 807, 332 of 339. Over all 70 frames the medians are 144, 290 and 4.7 px.

On only the pitch places that both report on the same frame: localization/9 128 px against PnLCalib 4.8 px (203 points), football/15 251 px against 4.4 px (290 points). With near-end ids only, whose mapping was partly checked, it is much the same (125 and 246 px).

- One common failure, above all for football/15, is a pitch drawn at the wrong scale: points as if seen by a wider camera. It does not explain all the error. In Ronaldo high_wide, contact, version 9 puts the penalty box about where the six-yard box is, with confidence 0.95 and 0.97.
- High confidence does not mean a right point, and a stricter threshold does not fix it. Over all 70 frames, points at 0.9 and up are still 83 px (localization/9, down from 144) and 474 px (football/15, up from 290) off at the median. On development shots, higher thresholds gave no more accepted cameras.
- Sending the same picture stretched to 640 x 640, padded to a square, or at 960 x 540 did not fix it (Ronaldo live contact only; 9 calls).

## The three shots autocam refused at contact (low cameras)

| contact frame | soccer-field-localization/9 | football-field-detection/15 |
|---|---|---|
| Pulisic low | 1 point, no camera | no points |
| Pulisic in-goal | no points | 17 points, camera thousands of px off, refused |
| Ronaldo pitch_level | no points | 12 points, camera hundreds of px off, refused |

None of the 21 frames of these three shots is accepted with either model. PnLCalib had 3 (Pulisic low, other frames).

## Which versions exist

Tried 20 down to 1 on Ronaldo live, contact.

- `soccer-field-localization`: 2 to 9 answer; 1 and 10 to 20 return 404.
- `football-field-detection-f07vi`: 1, 7, 8, 10, 12, 13, 14, 15, 17 answer; the rest return 404.

## Keypoint layout

Both return 32 points with the same ids: `class_id` is the position in `SoccerPitchConfiguration.vertices` in github.com/roboflow/sports. Version 1 of football-field-detection names its points differently and was unusable. Only the names were taken from that file: its drawing is a 120 x 70 m pitch, ours is 105 x 68 m. Ids 10 and 11 (box front) are drawn there level with the six-yard box, but the models put them nearer to where the arc meets the box, so that place is used (`schema.py`).

Checked on Ronaldo live, contact, where the hand camera is good: version 9's points 0, 1, 2, 6, 7, 8, 10 and 11 land 6 to 72 px from their claimed places, in the right order (`figs/keypoints_ronaldo_live.jpg`). The far-end and centre-circle ids follow the file and were not confirmed on a picture.

## How version and threshold were chosen

On the 28 frames of the four development shots only. Every answering version was looked at on the 4 development contact frames; seven were run on all 28; four (localization 9 and 8, football 15 and 14) went through the solver at 0.05, 0.3, 0.5 and 0.7. Rule: most accepted frames within 10 px of the hand camera, then lowest median. Both picked 0.05, the lowest value tried: 7 of 28 for localization/9 (5 at the higher thresholds), 6 of 28 for football/15 (5, 3, 0). Nearly all of those are one shot, Ronaldo live, so the choice rests on little. The other 42 frames were sent only to the two chosen versions.

## What this means for running the camera step in a Roboflow Workflow

- The keypoint models are hosted and callable: one request per picture, tested here directly, not inside a Workflow.
- The solver, the paint step and the accept/refuse check are not hosted models. They ran on our machine.
- These two models do not replace PnLCalib on these clips. PnLCalib is not one of the hosted models tested here.

## Limits

- The models give points only, no lines. PnLCalib also gives lines, and autocam's code uses both.
- Two clips, two stadiums. Not a judgement of these models on the wide tactical footage they may have been trained for (training data not checked).
- One run per frame; repeatability was not tested. Pictures were sent as JPEG quality 95.
- Licences and price per call were not checked.

## Practical

352 Roboflow calls: 40 version probes, 9 resize tests, 303 for frames. Cap was 600.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    uv run python experiments/camera/autocam_rf/rf.py run soccer-field-localization 9
    uv run python experiments/camera/autocam_rf/solve.py final soccer-field-localization:9:0.05 football-field-detection-f07vi:15:0.05
    uv run python experiments/camera/autocam_rf/report.py && uv run python experiments/camera/autocam_rf/figs.py

Files: `rf.py` (calls), `schema.py` (layout), `raw.py` (keypoint error), `solve.py`, `report.py`, `figs.py`, `results.json`, `figs/`. `work/` holds the raw answers; it and the pictures are ignored by git.
