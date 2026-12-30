# Foot test with new marks on the same kick (issue #37, Ronaldo overhead kick)

**Verdict.** Neither method is shown to beat the default: against the marks, the #33 per-picture confidence fit is 0.9 px closer (90 % interval -2.0 to +0.2) and the #32 recipe 0.3 px closer (-2.0 to +0.5), and both intervals include zero. This is one kick, and the marks come from two vision models, so they are not ground truth.

**Corrected 2026-12-22.** The first version said #33 beats the default (-1.0 px, -2.2 to -0.2). Its marks were half a pixel off, right and down; see 'The half-pixel correction'. No model was called again.

## Result

Median distance in px between the projected 3D foot and the mark (90 % interval, resampling frames). 1 px is about 1.07 cm in live, 1.03 in high_wide, 1.22 in behind.

| | marks (frames) | default | #32 recipe | #33 confidence |
|---|---|---|---|---|
| **all** | 73 (26) | 6.7 (5.6 to 8.7) | 5.8 (4.8 to 6.8) | 5.5 (4.4 to 7.1) |
| **change from default, mark by mark** | | | -0.3 (-2.0 to +0.5) | -0.9 (-2.0 to +0.2) |
| the same, 95 % interval | | | (-2.3 to +0.7) | (-2.1 to +0.3) |
| closer than default | | | 40 of 73 | 45 of 73 |
| ankles | 39 (26) | 4.9 (4.1 to 8.7) | 4.8 (3.8 to 5.9) | 4.3 (3.8 to 5.3) |
| toes | 34 (25) | 7.0 (6.4 to 10.1) | 7.1 (5.8 to 8.1) | 7.3 (6.2 to 7.8) |
| live | 27 (9) | 4.4 (3.5 to 7.9) | 5.9 (3.9 to 7.2) | 4.5 (3.5 to 6.7) |
| high_wide | 26 (9) | 6.5 (5.2 to 10.3) | 5.2 (4.6 to 6.0) | 5.4 (4.2 to 6.6) |
| behind | 20 (8) | 10.0 (6.6 to 14.5) | 7.8 (4.2 to 11.0) | 7.5 (4.4 to 11.6) |

The 'change' row is the median of the differences, which is not the difference of the medians. The rule fixed beforehand: a method beats the default only if the 90 % interval of that row excludes zero.

The rows below are secondary and do not change the verdict:

- **Ankles and toes, each against the default (#33):** ankles -1.6 (-2.0 to -0.2), toes -0.7 (-2.1 to +0.4). Whether the gain differs between ankles and toes was not tested.
- **By mean instead of median, both intervals exclude zero:** #32 -1.4 px (-2.7 to -0.2), #33 -1.5 (-2.4 to -0.7). Errors over 10 px: 25 for the default, 15 for #32, 11 for #33 (counts, not a test).
- **It depends on what 'toe' means.** The mark is the boot tip, the body's joint is the big toe. With the toe pushed out by 15 % of the foot, #33 is -0.5 (-1.8 to +0.4) and #32 +0.2 (-1.3 to +0.8).
- Resampling 80 ms moments instead of frames (the three shots show the same moments): #33 -0.9 (-2.4 to 0.0, just including zero), #32 -0.3 (-2.3 to +0.6).

## The half-pixel correction

- **Models answer from edge to edge.** The prompt puts 0 on the left edge of the crop and 1000 on the right edge, and the crop box is in the same coordinates.
- **Cameras count pixel centres.** They were fitted to paint found with `cv2.remap`, where a whole number is the centre of a pixel (`pipeline/pitchcam/marks.py`, `pipeline/ronaldo/cam2/paint.py`). The crop code subtracts the half pixel; the way back to the frame did not.
- **Fix:** `grid.py` maps each saved answer again, with -0.5 px in x and y. A drawn dot sent through the crop and back now lands within 0.002 px of where it was drawn.
- **Assumption left:** the models really use the grid the prompt describes. The answers cannot prove that.
- The files in `raw/` are unchanged, so their `xy` field still holds the old mapping. `score.py` reads `answer` instead.

## Marks

- 30 frames, every second one, ten per shot, -424 to +352 ms. Gemini 4 Argon and GPT-6.3 Astra each marked every frame twice, in separate calls: 120 answers, $2.75 with the pilot.
- **Kept 73 of 120 joints; 47 dropped:** 38 were called hidden by at least two of the four marks, 9 dropped because the markers disagreed. Rule: at least three marks, from both models, all within 5 % of his height (7 to 9 px).
- **Tie-break between mark sets:** four agreeing marks beat three; between several agreeing sets of three, the tightest is used (smallest largest distance between two marks). The tie-break was in `score.py` but not in the written rules, which say only "largest set". It mattered for 1 of the 18 joints with three agreeing marks (high_wide_1167, left toe), where the choices lie up to 4 px apart.
- **Marking noise, before dropping:** same model twice 0.9 to 1.6 px (median), one model against the other 1.5 (ankle) and 2.0 (toe). The tail is long: one in ten pairs of models is 35 px or more apart. This is agreement, not accuracy.
- **Four kept marks look wrong.** In behind_1451 and behind_1453 both models seem to have put the left foot on his left arm. Agreement did not catch it. They stay in the table. Without them #33 is -1.3 (-2.1 to -0.1), which excludes zero, and #32 -0.5 (-2.3 to +0.2). Leaving them out was decided after seeing the scores, so it does not count as a result.

## How clean is it?

- **Methods were frozen first** (`frozen.json`, with hashes). Refitted with their own code, they match the stored results within 0.01 cm. The rules were written before marking (`frames.json`).
- **None of the 30 frames was marked for tuning in `pipeline/ronaldo/feet` or `feetconf`;** those marks are in side_slow and pitch_level only.
- **Overlap that remains:**
  - 29 of the 30 frames lie within 12 ms of a tuning mark in a slow shot. It is the same kick, so the same foot at the same moment, seen by another camera.
  - `experiments/body/feetconf/mirror.py` looked at the real-time pictures from -420 to +280 ms (without marks) to check its sigma, after jerk had been chosen.
  - SAM 3D Body's own 2D feet in these 30 frames are inputs to all three fits, so this is not a left-out-picture test.
  - live_424 and live_430 were marked by eye earlier in `training/dataset/ronaldo_test`. Neither tuning used them.
- **Two departures after marking started.** One call failed on a call limit and was made later, after a first scoring with 119 answers; the conclusion at that time was the same (#33 -0.95, -2.1 to -0.1, before the half-pixel correction). The sample-size estimate, the 95 % interval and the no-arm row were added after seeing the scores.

## Are 30 frames enough?

Not to settle it. For an 80 % chance that the 90 % interval excludes zero, the numbers here scale to about **80 usable frames for #33 and 1,000 for #32** (about 100 and 1,200 marked, since 26 of 30 were usable).

**This is an extrapolation to other kicks, not a measurement.** The clip has only 75 real-time pictures around the kick, and neighbours are alike, so the extra frames must come from other kicks. The estimate assumes the same effect and spread there, and independent frames. One kick cannot show how much kicks differ.

## Not verified

- No person checked the marks. Hidden feet are not scored, and those may be the hardest.
- 2D error in three views is not 3D accuracy. Camera error is included in every number.
- `frozen.json` has no hashes of the marking and scoring code, the frame list or the marks, so it cannot show that those stayed the same.
- One kick: nothing here says the methods carry over to another clip.

## Files

`freeze.py` -> `bodies.json`, `frozen.json`; `pick.py` -> `frames.json`; `mark.py` (with `grid.py`, answer to frame pixels) -> `raw/`, `cost.log` (`pilot/`: three other frames, to test the prompt); `score.py` -> `results.json`; `figure.py` -> `figs/feet.jpg`.
