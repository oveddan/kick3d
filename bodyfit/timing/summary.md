# Timing and automatic joints (Pulisic)

**Automatic joints reproduce the same one-sided sideways miss, so it is unlikely to be only a hand-marking effect. Whether the angles are out of step in time is not resolved.**

Joints: SAM 3D Body, every 2nd frame.

## Marks or not (Pulisic)

Sideways miss, predicted minus seen, identical ankle points (n=6), offsets -30, -26, -20:

| Pulisic, px | live | side | front |
|---|---|---|---|
| hand marks | +2.4 | -2.9 | -8.3 |
| automatic joints | +3.2 | -3.8 | -11.0 |
| hand minus automatic position | +0.2 | -0.3 | -1.4 |
| its 90% interval | -0.5 to +0.8 | -0.9 to +0.3 | -2.4 to -0.4 |

The angles' misses are geometrically coupled: three matching signs are not three independent confirmations. Pulisic toes: automatic joints show about 60% of the hand-mark miss.

## Time shift (Pulisic)

Over all Pulisic offsets (-26 to +26), no 2- or 4-frame shift beats zero, for any angle, all joints or ankles.

Preferred shift, frames, all joints, no interpolation (90% range):

| Pulisic | run-up | contact | after |
|---|---|---|---|
| live | -0.8 (-0.8 to -0.7) | -1.0 (-3.3* to -0.2) | -0.0 (-7.6* to +2.0*), 46% |
| side | -0.1 (-0.8 to +0.2) | +0.3 (-0.3 to +1.2) | +0.5 (+0.3 to +4.6*) |
| front | +1.2 (+1.2 to +1.7) | +0.1 (-0.2 to +0.8) | +1.6 (-0.9 to +2.8*), 15% |

Ranges are conditional on the fit having a minimum; percentages give the share without one (unmarked: under 1%). * extrapolated beyond ±2 (±4 in the ±4 column below).

**Is one shift for all phases rejected?** Difference, run-up minus contact, frames (Pulisic):

| Pulisic | ±2 fit | ±4 fit |
|---|---|---|
| front, all joints | +0.5 to +1.7 | +0.2 to +1.4 |
| live, ankles | +1.8 to +11.4* | +1.2 to +4.8* |
| side, ankles | -4.0* to -0.3 | -2.6 to -0.7 |
| front, ankles | +0.3 to +1.8 | -0.2 to +1.8 (not rejected) |

Not rejected: live and side all joints, and every after-minus-contact difference. Treat rejections as weak: the run-up has only 5 offsets, many tests were run, and pose-dependent joint error could also cause them.

Front, Pulisic run-up, all joints: no-interpolation fit +1.2; nearest whole shift (+2) cuts error 18%. Separately, the interpolated optimum (+1.25) cuts 33%.

## Limits (Pulisic)

- Automatic joints are noisy after the run-up.
- Injected shifts: exact made-up joints, 1 frame, recover -1.00; real joints, 2 frames, recover -1.8 to -2.6 (mainly a bookkeeping check).
- Playback speed was not tested.
- Hand and automatic points may share a bias in where an "ankle" is seen from each side.
