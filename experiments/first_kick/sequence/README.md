# Sequence of the bicycle kick: approximate 3D skeleton for the interactive scene

Approximate, not an accuracy study. Frames are contact -36, -32, -28, -24, -20, -16, -12, -8, -6, -4, -2, 0, +2, +4, +6, +8, +12 (17 frames, 60 fps) in the four views (low: not before -12, see below); everything between is a spline.

## Files
- `extract_frames.py`, `cameras.py` (per-frame cameras, pitch-line check), `players.py` (hand-set player boxes), `sheet.py`
- `decide.py`, `decision_truth.json`, `decisions_eval.py`: decision models before marking
- `mark_sequence.py` (the one real run), `rehearse.py` (stubbed rehearsal), `fit.py`, `test_fit.py`, `check_on_frames.py`

## Fixed in advance (decisions step)
- Models: typesafe/jev-1.16 (also asked for a player `box`), google/gemini-decision-2, openai/gpt-6-luna-decisions. One request per crop and model.
- A crop is NOT marked only if at least 2 of the 3 models give P(player present) < 0.1 (that is, "not in it" with probability > 0.9). It is logged in `decisions_skipped.json`.
- Otherwise a leg joint's sigma is multiplied by 1 + mean over models of P(hidden or out_of_frame) (between 1 and 2). Only the 8 leg joints have this question. `fit.py --decisions on|off` switches it.
- If a decisions request fails (HTTP 400 is remembered, other errors retried, all logged in `decisions_errors.log`) marking carries on. Decisions never ask for a key.
- The expected answers (`decision_truth.json`) were labelled by an AI agent by eye from one look at the 28 crops, so they only show gross errors.

## Marks to skeleton
Marks of 3 models x 2 variants are merged per view/frame/joint with the frozen voting rule of `experiments/first_kick/consensus/` (2 voters: mean with larger sigma, strong disagreement kept as two weak marks; 1 voter: larger sigma). One robust fit then uses all frames: shared bone lengths with soft adult priors (1.78 m), smooth motion, feet/hands/body above ground, the ball as its own track with a break at contact and touching the kicking boot at contact, a small time offset per view (live = reference). Marks with a residual above 4 sigma are dropped and listed in the `.report.json` next to the output. Joints with no usable view stay null.

## Motion table (speed, acceleration, and their sd in `kick.json`)
`motion` per frame gives speed (m/s) and acceleration (m/s^2, magnitude) of the fitted curve, with an sd from a few dozen refits with marks perturbed by their sigmas. The sd is multiplied by the factors in `motion_calibration.json`, found on synthetic motion (`test_fit.py`) so that the true value is within 2 sd in at least 90% of cases; acceleration is omitted where even a factor 6 does not get there. On top, every motion sd gets a safety factor 1.5 (`SAFETY` in `fit.py`). At this spacing the synthetic test supports speed and acceleration sds for the kicking leg and ball (coverage 0.97 and 0.91), so they are kept; the ball's acceleration at the strike is still omitted. Kicking-foot speed within 2 frames of contact: median error 0.8 m/s, 90% within 2.5 m/s (synthetic, true speed there about 11 m/s, peak about 20).
What the sd leaves out: error of the interpolation between marked frames, correlated mark errors shared by all models, camera error, timing errors beyond the fitted offsets, and the skeleton model itself. Acceleration is the second derivative of a cubic spline through 4-frame samples; a kick lasts a few frames, so for the kicking leg and the ball it is mostly not recoverable. The ball's acceleration at the strike is omitted (trajectory break).

## Take-off and body speed
- Early frames (-36 to -16) show him standing, loading and running up in live, side and front. The low camera shows only crowd and defenders until about -12, and its pitch lines also fail the check, so the pairs low -36, -32, -28, -24, -20, -16 are never marked or fitted (`NOSHOT` in `seqcommon.py`). Live, side and front are all usable through take-off.
- `body` = the hip midpoint, a stand-in for the centre of mass (not the true centre of mass): position, speed, upward speed, height, with sds from the refits.
- `takeoff` = the last moment before contact at which at least one foot is planted (ankle below 15 cm, toe below 12 cm, ankle moving less than 1.5 m/s on average over +-4 frames), read off the fitted curve; null when no foot is ever planted for a few frames. The fit assumes no flight and allows planted or free feet; only ground level is forbidden. Sanity check only (in the report): the hip midpoint's height from take-off to contact against ballistic flight with g = 9.81; a gap is expected because he rotates.
- Prompt wording before contact: "before ball contact (he may be standing, running or jumping)"; nothing says he is airborne.
