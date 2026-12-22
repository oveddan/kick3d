# The fit pulls the foot off a correct 2D answer (issue #32)

Marks: boot tip and ankle by eye in 26 side_slow and 10 pitch_level pictures (`marks_side.json`, `marks_side.jpg`). Errors are mean px in side_slow unless said otherwise (he is about 350 px tall there; 1 px is about 0.5 cm). Alternate marked frames are 'tuning' and 'held out', fixed before any fit was run. Everything here is one clip.

**Read 'held out' as optimistic.** The marks never enter a fit, and the choice rule reads only the tuning half. But both halves were printed together, and group h, which holds the recipe, was thought of after seeing them. The held-out frames also sit 27-40 ms from tuning frames of the same motion. With these marks that cannot be undone; a clean test needs another clip.

## Verdict

- **In side_slow the model's 2D is closer to the marks than the fit.** Toe, tuning / held out: model 11.7 / 11.4 px, current fit 20.2 / 21.5. Ankle: 4.5 / 4.6 against 8.9 / 10.3. The model's feet in the other shots pull the fit away: without the real-time shots' feet the toe error falls to 14.8 / 15.3.
- **Most likely cause: the good view is hardly listened to.** (What brings the foot back is assuming less noise for the feet, in the slow shots or in all five, or letting go sooner of feet that disagree.) The fit assumes a 2D noise of 3 % of his height, times sqrt(3) in the slow replays. For a side_slow foot that is about 18 px, so the 23 px between the fitted right toe and the model's at frame 2693 (40.6 px from the mark, the model 18.3) costs it almost nothing. Nothing in side_slow is ever rejected; it is outvoted.
- **What did not release the foot, at the settings tried:** smoothness loosened to x0.3 or x0.1, soft (2 cm) or free shank and foot bones, choosing the legs' left/right beforehand (each changes the held-out toe by less than 2 px, some for the worse). They could still contribute at other settings or together. Weights from left-out errors make it slightly worse: leaving out the best shot shows the other shots' mistakes, so that rule also marks down side_slow.
- **What does:** trusting the slow shots' feet more (13.3 / 12.9), dropping the three real-time shots' feet (14.8 / 15.3), or rejecting disagreeing feet sooner (16.0 / 16.6). Of single real-time shots, live pulls most (without its feet 17.5 / 18.9).
- **Recipe** (`fit_feet.py`, output `fit/body.json`): ankles and toes in side_slow and pitch_level get a 2D noise of 1 % of his height. One change; all five shots stay. It is a separate script, not the default. The gain is measured in the picture the recipe is told to trust: it shows that the fit now follows the model's 2D there, **not** that the foot is right in 3D.
- **Not free:** the ball check gets worse (centre to ankle-toe line 6.1 to 3.3 cm; a real boot needs 11-18). From -183 to -76 ms it rejects all 9 of pitch_level's right-foot pictures and 6 of 9 left-foot ones (the current fit rejects none). So where the two slow shots disagree it follows side_slow alone, although it is meant to trust both. The formal sd halves (toe 6.2 to 3.2 cm) only because less noise is assumed; do not read it as accuracy.

## Marks

Six frames marked a second time from fresh crops without a grid: median difference 1.3 px for toe and for ankle, largest 3.3 (toe) and 1.5 (ankle), 12 points each. Same marker, same session, so this is repeatability, not accuracy. The marker is an AI model (Claude), not a person. Right toe from 2697 to 2701 is a smear (10 px or worse). Left toe not marked in 2717-2726 (behind the defender). Pitch_level toes skipped where they could not be told from the background (7 right, 6 left kept).
The model's 'toe' is the tip of the big toe inside the boot, the mark is the tip of the boot, so a perfect fit would not reach 0. The size of that effect: with every toe pushed out by 15 % of the foot, held-out toe errors are 9.6 px (model), 18.6 (current fit) and 11.0 (recipe) instead of 11.4, 21.5 and 12.9. The order does not depend on it. The model's toe is typically 0.16 of a foot short of the mark, so most of its 11-12 px is not the boot tip.

## Current fit, model and recipe against the marks, mean px

| | right toe | right ankle | left toe | left ankle |
|---|---|---|---|---|
| model's 2D, tuning / held out | 14.1 / 14.4 | 3.9 / 4.6 | 8.9 / 8.0 | 5.0 / 4.6 |
| current fit | 23.2 / 26.0 | 7.3 / 10.1 | 16.6 / 16.3 | 10.5 / 10.4 |
| recipe | 15.5 / 15.9 | 3.4 / 4.3 | 10.8 / 9.5 | 4.6 / 5.4 |
| pitch_level: model / current / recipe | 9.3 / 8.3 / 5.8 | 3.8 / 6.4 / 6.6 | 19.3 / 13.8 / 10.6 | 18.4 / 8.2 / 6.3 |

In % of his height (median), held out: right toe 8.0 to 3.7, left toe 4.9 to 2.6. The worst stretch is -170 to -80 ms (`feet_error.jpg`). Frame 2693 (held out): right toe 40.6 to 19.0 px, left toe 18.3 to 10.1; the model's own are 18.3 and 11.1.

## Every variant

Mean px; 'tuning / held out'. Left-out error: median (90th percentile), % of height, left/right as the model named them, five shots pooled. 'x0.3' = weight of the prior loosened by making its sd 1/0.3 times larger.

| variant | toe | toe, frames 2692-2697 | ankle | pitch_level toe / ankle | left-out all | left-out without feet | left-out feet | standing toe, cm | ball to boot, cm | peak ankle / toe, m/s | right shank / foot, cm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20.2 / 21.5 | 37.7 / 30.2 | 8.9 / 10.3 | 10.8 / 7.3 | 2.86 (13.8) | 2.41 (7.2) | 6.3 (40) | 8.9 | 6.1 | 11.2 / 14.8 | 40.1 / 20.5 |
| a: smoothness x0.3, feet | 20.2 / 21.7 | 36.5 / 33.0 | 9.0 / 10.2 | 11.3 / 7.5 | 2.86 (14.6) | 2.41 (7.1) | 6.4 (44) | 8.6 | 2.8 | 13.2 / 18.0 | 40.3 / 20.7 |
| a: smoothness x0.1, feet | 19.8 / 22.9 | 29.1 / 35.7 | 9.3 / 10.7 | 11.7 / 7.5 | 2.87 (14.7) | 2.41 (7.1) | 6.4 (41) | 8.3 | 1.5 | 16.7 / 28.8 | 40.8 / 21.0 |
| a: smoothness x0.3, all | 20.0 / 21.5 | 33.7 / 31.6 | 9.0 / 9.8 | 11.1 / 7.3 | 2.98 (14.7) | 2.52 (7.5) | 6.4 (44) | 8.6 | 2.5 | 13.2 / 17.9 | 40.4 / 20.6 |
| a: smoothness x0.1, all | 19.6 / 23.4 | 28.1 / 35.9 | 9.7 / 11.5 | 11.8 / 7.7 | 3.07 (15.3) | 2.64 (8.4) | 6.4 (42) | 8.3 | 2.3 | 18.2 / 29.6 | 40.8 / 20.9 |
| b: shank+foot bones soft (2 cm) | 20.1 / 21.5 | 37.6 / 30.2 | 8.8 / 10.2 | 10.8 / 7.2 | 2.86 (13.8) | 2.40 (7.2) | 6.3 (41) | 8.9 | 6.0 | 11.3 / 14.8 | 40.1 / 20.4 |
| b: shank+foot bones free | 19.9 / 21.4 | 38.0 / 30.2 | 8.3 / 9.8 | 10.7 / 6.9 | 2.87 (14.5) | 2.41 (7.2) | 6.5 (44) | 9.2 | 5.8 | 11.5 / 14.8 | 40.1 / 20.2 |
| c: feet from slow shots only | 14.8 / 15.3 | 29.1 / 24.6 | 5.7 / 6.0 | 10.0 / 6.8 | 2.97 (16.6) | 2.43 (7.1) | 11.0 (41) | 6.7 | 7.3 | 12.5 / 14.6 | 43.7 / 24.6 |
| d: no feet from live | 17.5 / 18.9 | 27.2 / 23.0 | 7.2 / 8.2 | 11.1 / 7.2 | 2.85 (14.4) | 2.42 (7.2) | 6.2 (42) | 6.5 | 4.0 | 12.3 / 15.3 | 41.7 / 21.1 |
| d: no feet from high_wide | 19.8 / 20.4 | 35.3 / 29.1 | 8.8 / 9.6 | 10.3 / 6.9 | 2.88 (13.2) | 2.40 (7.2) | 6.5 (38) | 8.0 | 5.5 | 11.6 / 14.2 | 40.6 / 21.0 |
| d: no feet from behind | 19.3 / 20.6 | 33.9 / 27.4 | 8.3 / 9.5 | 9.8 / 7.0 | 2.80 (14.2) | 2.43 (7.0) | 6.3 (39) | 9.1 | 9.1 | 11.5 / 15.0 | 40.1 / 20.3 |
| e: robust scale of feet x0.5 | 18.0 / 18.9 | 31.1 / 25.4 | 7.4 / 8.2 | 9.5 / 6.9 | 2.77 (13.7) | 2.37 (7.0) | 5.8 (39) | 7.2 | 6.2 | 11.2 / 14.6 | 40.9 / 20.9 |
| e: robust scale x0.33, reject at 2.5 | 16.0 / 16.6 | 25.3 / 21.0 | 6.0 / 6.5 | 8.8 / 6.9 | 2.74 (13.8) | 2.37 (7.1) | 5.5 (40) | 5.9 | 6.2 | 11.9 / 14.9 | 41.9 / 21.0 |
| f: legs' left/right from slow-shot body | 20.0 / 21.4 | 35.2 / 29.1 | 8.7 / 10.1 | 10.7 / 7.2 | (note) | (note) | (note) | 8.9 | 6.0 | 11.2 / 14.8 | 40.2 / 20.5 |
| g: foot weights from left-out errors | 21.8 / 23.1 | 37.9 / 33.4 | 11.0 / 11.9 | 11.5 / 6.9 | 3.00 (13.8) | 2.40 (7.2) | 6.7 (40) | 7.7 | 4.0 | 11.4 / 14.0 | 40.1 / 21.4 |
| g: all weights from left-out errors | 21.8 / 23.2 | 37.8 / 33.4 | 10.9 / 11.8 | 11.4 / 6.8 | 3.07 (13.6) | 2.43 (7.3) | 7.0 (37) | 7.7 | 4.0 | 11.4 / 14.0 | 39.9 / 21.4 |
| h: slow shots' feet at full weight (no sqrt3) | 17.3 / 18.0 | 32.0 / 26.8 | 6.5 / 7.1 | 9.4 / 6.5 | 2.80 (13.4) | 2.42 (7.0) | 5.6 (41) | 6.5 | 4.8 | 11.6 / 15.1 | 41.0 / 21.1 |
| h: slow shots' feet, 2D noise 1.5 % | 14.5 / 14.5 | 22.5 / 18.2 | 4.8 / 4.9 | 8.2 / 6.2 | 2.79 (13.7) | 2.42 (7.0) | 5.6 (42) | 5.9 | 2.8 | 13.6 / 16.0 | 42.6 / 21.6 |
| **h: slow shots' feet, 2D noise 1 %** (recipe) | 13.3 / 12.9 | 17.7 / 16.1 | 4.0 / 4.9 | 8.0 / 6.4 | 2.78 (13.7) | 2.43 (7.0) | 5.7 (42) | 6.0 | 3.3 | 12.5 / 16.0 | 43.0 / 21.7 |
| h: 2D noise 1.5 %, feet in all shots | 14.9 / 14.9 | 22.1 / 18.2 | 4.9 / 5.7 | 8.4 / 6.3 | 2.75 (13.9) | 2.41 (7.0) | 5.6 (42) | 6.0 | 3.2 | 13.2 / 16.0 | 42.3 / 21.2 |
| g+h: left-out weights, slow feet no sqrt3 | 18.6 / 19.6 | 34.9 / 30.6 | 7.9 / 8.7 | 10.3 / 6.3 | 2.87 (13.1) | 2.39 (7.1) | 6.0 (39) | 6.4 | 3.1 | 11.5 / 14.7 | 41.1 / 21.8 |
| g+h: left-out weights, slow feet 1.5 % | 16.5 / 16.7 | 29.7 / 25.4 | 5.9 / 6.4 | 9.9 / 5.8 | 2.84 (13.7) | 2.41 (7.2) | 5.6 (40) | 5.9 | 3.5 | 12.2 / 15.1 | 42.3 / 21.9 |
| g+h: left-out weights, slow feet 1 % | 15.9 / 15.6 | 27.5 / 22.2 | 5.2 / 5.3 | 9.9 / 5.8 | 2.82 (13.7) | 2.42 (7.1) | 5.6 (41) | 5.9 | 5.0 | 14.2 / 16.4 | 43.2 / 21.9 |
| c+h: slow shots only, 1.5 % | 13.7 / 13.3 | 23.4 / 18.1 | 4.4 / 4.3 | 9.0 / 6.4 | 2.88 (14.5) | 2.44 (7.2) | 6.9 (43) | 6.4 | 6.6 | 14.3 / 16.0 | 44.5 / 22.9 |
| a+h: smoothness x0.3 feet, slow feet 1.5 % | 14.6 / 15.5 | 24.1 / 22.8 | 4.8 / 5.7 | 8.2 / 5.9 | 2.77 (13.8) | 2.40 (7.1) | 5.7 (43) | 5.8 | 2.3 | 14.3 / 20.6 | 42.4 / 21.7 |
| a+g+h: smoothness x0.3 feet, left-out weights, slow feet 1.5 % | 16.5 / 17.3 | 29.6 / 29.2 | 5.8 / 6.8 | 9.9 / 5.9 | 2.85 (13.6) | 2.43 (7.2) | 6.0 (42) | 5.9 | 3.8 | 15.2 / 20.3 | 42.4 / 22.2 |
| b+h: soft bones, slow feet 1.5 % | 14.5 / 14.4 | 22.6 / 18.2 | 4.8 / 4.9 | 8.3 / 6.1 | 2.78 (13.7) | 2.40 (7.0) | 5.6 (42) | 5.8 | 2.8 | 13.6 / 16.1 | 42.5 / 21.5 |
| e+h: robust x0.33, reject 2.5, slow feet 1.5 % | 13.5 / 13.3 | 17.9 / 16.0 | 4.0 / 4.2 | 7.6 / 6.6 | 2.71 (13.8) | 2.38 (7.0) | 5.5 (40) | 6.0 | 1.6 | 12.1 / 15.3 | 43.3 / 21.8 |
| f+h: legs' left/right from slow-shot body, slow feet 1 % | 13.4 / 13.0 | 18.5 / 16.5 | 4.0 / 4.1 | 8.0 / 6.3 | (note) | (note) | (note) | 6.0 | 3.4 | 13.2 / 15.6 | 43.3 / 21.7 |
| c+h: slow shots only, 1 % | 13.3 / 12.6 | 20.2 / 17.1 | 4.1 / 4.0 | 8.5 / 6.8 | 2.88 (14.7) | 2.43 (7.2) | 7.0 (42) | 6.3 | 7.3 | 14.0 / 15.8 | 44.6 / 22.4 |
| d+h: no feet from live, slow feet 1 % | 13.3 / 12.9 | 18.9 / 16.9 | 3.9 / 4.1 | 8.2 / 6.5 | 2.78 (13.9) | 2.44 (7.1) | 5.8 (42) | 6.2 | 5.6 | 14.1 / 16.0 | 43.7 / 21.9 |

The model's own 2D has 11.7 / 11.4 (toe), 17.7 / 16.9 (2692-2697), 4.5 / 4.6 (ankle), 13.9 / 11.1 (pitch_level). (note) Without side_slow or pitch_level only one slow shot is left, so 'legs from the slow-shot body' has no such fold. Over the three real-time folds, where it exists: feet 11.1 % (53) for f and 12.2 (53) for f+h, against 12.9 (53) for the baseline on the same three. The left-out feet of 'c: feet from slow shots only' (11.0) moved from 6.0 when a camera file changed by a hair: that row is unstable.

Group h was not in the issue; it was added after seeing that a 14 px miss is under one assumed sd.

## Choice

By tuning frames only: lowest mean toe error; among those within 1.3 px (the repeatability, used as a round tolerance) the ones with fewest changes, and of those the lowest. Three variants tie at 13.3 px; the recipe is the only one of them with a single change. A tolerance anywhere from 0 to over 3 px picks the same one.
Both halves were printed side by side for every variant, and four combinations were added after that first table: the choice is exploratory. The noise level (1 %) was the smallest value tried and the error was still falling slightly, so 1 % is an end of the range, not a calibrated value.

## Recipe, held out (optimistic, see top)

- Toe 21.5 to 12.9 px: gain 8.6 (95 % interval 6.2 to 11.0), better in 24 of 24 marks, which are only 13 pictures. Ankle 10.3 to 4.9: gain 5.4 (4.3 to 6.2), 22 of 26 marks, 13 pictures.
- pitch_level toe 10.8 to 8.0: gain 2.8 (1.4 to 3.9), 11 of 13 marks, 8 pictures. Ankle gain 0.9 (-0.1 to 2.4), 13 of 20 marks, 10 pictures: no clear gain.
- The intervals resample 120 ms runs of pictures (6-7 runs), so they describe this one motion. They say nothing about other kicks.
- These are neighbouring frames of one motion and the recipe trusts this shot's 2D more, so the held-out half mostly shows that the fit now follows the model in side_slow. It lands near the model's own error there (12.9 against 11.4 px).

## Is the foot right in 3D, or only in this picture?

- **A shot it never saw:** fitted without pitch_level, mean toe error on pitch_level's marks 11.8 to 8.7 px (ankle 9.7 to 8.9; 13 and 20 marks). Without side_slow, on side_slow's marks, 39.4 to 34.2 (ankle 38.8 to 36.7). Small gains, on few marks; without side_slow the foot is still badly wrong.
- **Marks triangulated from the two slow shots** (`marks3d.py`; side_slow's line of sight interpolated to pitch_level's time; 13 toe marks in 8 pictures, 20 ankle marks in 10): toe 13.9 to 9.2 cm mean, ankle 9.6 to 5.9. Without blurred marks 14.1 to 9.4 and 9.6 to 5.5. **This is not an independent check:** it uses the same two views the recipe trusts more, both halves of the marks, views only 21-26 degrees apart (the two lines miss each other by 4 cm, 9 at the 90th percentile), and boot tips against big toes. Dropping the real-time shots' feet altogether gives 13.4 and 7.3. Worse in places: right ankle at -50 ms 8.6 to 13.2 cm (a blurred mark), left toe at +57 ms 13.6 to 18.4.
- **Move:** toes by 7.4 cm median (17.0 p90), 14.4 (31.9) at -160 to -80 ms, more along side_slow's line of sight than across it (5.6 against 4.7). Trunk and head 0.1 cm.
- **It leans more on one shot:** ignoring side_slow's feet moves the toes 10.3 cm (31.6 p90) in the recipe, 4.9 (9.2) in the current fit.
- **2 against 2 disjoint shots,** toes: 30.1 (103) to 29.0 (104) cm with side_slow in one pair; with a slow shot on each side 20.1 (70) to 18.5 (70). No real change: the depth uncertainty of the feet is as large as before.
- **Taken together:** better in the two slow pictures, not shown to be better in 3D. The ball distance and the 2-against-2 test, which do not lean on side_slow's marks, do not support a 3D gain.

## Costs elsewhere

Left-out error of all joints 2.86 to 2.78 % median (90th 13.9 to 13.7); without the feet 2.41 to 2.43: unchanged. Standing toe 8.9 to 6.0 cm (better, should be 2-4). Shank 40 to 43 cm (expected 42-47), foot 20.5 to 21.7 (18-22). Peak ankle speed 11.2 to 12.5 m/s, toe 14.8 to 16.0: still a number that depends on settings. Dropping live's feet as well gives the same toe error with a better ball distance (5.6 cm); worth a look before changing the default.

## Pulisic

Yes for one view, but the damage is different. At -6, -4 and -2 the model's kicking foot in the **side** view was right (ankle 3, 11, 3 px and toe 7, 13, 11 px from the marks; he is about 100 px tall there), while live was 28-60 px off at all three and front was 31-67 px off at -4 and -2 (right at -6: 3 and 15). At -6 the fit rejected live and followed side and front (toe 10 px in side, 8 in front). At -4 it kept only side and stayed on it (ankle 10, toe 14), so depth came from the prior: the toe is still 58 px off in front, 43 cm from our hand-marked body. At -2 live and front agreed on a wrong place and the correct side ankle was **rejected** (3 px became 13; the toe stayed at 11), 25-38 cm off in 3D. So the correct view was overruled only at -2. The Ronaldo recipe cannot be copied: there no slow replay tells in advance which view to trust.

## Caveats

One clip, one marker (a model's eye), no true 3D. The recipe is set to trust both slow replays, a rule that fits this clip; whether slow replays are better in general is untested. The remaining error is mostly the model's own 2D toe.

## Files

`crops.py` (crops for marking), `feetlib.py` (tri_fit with switches), `experiments.py`, `fit_feet.py`, `costs.py`, `marks3d.py`, `report.py` (run in this order; about 15 minutes for all variants). Stored results carry a fingerprint of the cameras, the model's answers, the marks and the code, and the scripts stop or rebuild if any of them changed. `results.json`, `feet_error.jpg`, `overlay.jpg`.
