# Simple jointed body (Pulisic)

**Not kept: toes improve a little, ankles are unchanged, and no main bar is met.** This tests adding exact bone lengths and joint limits to the control's estimator; it is not proof that a jointed body cannot help.

Hidden feet, control to jointed, joint by joint (Pulisic): median 0.2 cm apart, 90th percentile 1.5 cm, largest 24 cm (a toe in a window test). Shown feet: 0.1, 0.3 and 2.0 cm.

The control's arm and leg bones were nearly rigid (Pulisic): length range over the clip, median 0.56% of the mean, worst 0.84%. Other bones were not: medians of 14% neck to head, 11% hip line, 6-8% neck to shoulders.

## Main table (Pulisic, hidden feet)

Median / 90th percentile, % of his height.

| | method | pooled† | one angle | windows | one moment | to beat† |
|---|---|---|---|---|---|---|
| hand*, ankles | control | 4.4/13.1 | 4.8/9.6 | 4.4/13.3 | 3.6/9.0 |  |
|  | jointed | 4.4/13.2 | 4.8/9.6 | 4.4/13.5 | 3.7/8.3 | **9.8** |
| hand*, toes | control | 8.4/24.4 | 8.4/16.5 | 8.7/25.1 | 5.8/14.3 |  |
|  | jointed | 8.3/22.8 | 8.2/16.6 | 8.5/24.1 | 5.8/14.4 | **18.3** |
| automatic, ankles | control | 5.0/18.4 | 5.7/18.4 | 5.0/18.5 | 3.7/15.2 |  |
|  | jointed | 4.9/18.4 | 5.7/18.3 | 4.9/18.6 | 3.7/15.2 | **13.7** |
| automatic, toes | control | 7.1/26.7 | 7.1/21.6 | 7.2/27.4 | 3.8/16.8 |  |
|  | jointed | 6.8/26.2 | 7.0/21.5 | 7.0/26.7 | 3.8/16.7 | **20.0** |

*Left/right names exchanged in live -12 and side -14. As placed: 4.7/23.5 and 9.0/32.4.
†Case-pooled, mostly window tests (78 of 102, overlapping).

## The gate (Pulisic, every hidden case, unrounded)

| | bar | jointed | |
|---|---|---|---|
| hidden 90th pct, hand*, ankles / toes | 9.8 / 18.3 | 13.2 / 22.8 | fail |
| hidden 90th pct, automatic, ankles / toes | 13.7 / 20.0 | 18.4 / 26.2 | fail |
| shown medians, hand, ankles / toes | 2.90 / 5.18 | 2.77 / 4.89 | pass |
| shown medians, automatic, ankles / toes | 2.38 / 2.52 | 2.30 / 2.37 | pass |
| contact, hand*, ankles | 18.1 | 18.6 | fail |
| contact, hand*, toes | 29.5 | 28.8 | pass |
| contact, automatic, ankles / toes | 20.8 / 31.1 | 21.0 / 31.4 | fail |

The four main bars (the hidden 90th percentiles) ask for a 25% improvement on the control, so missing them means "no material improvement here". Measured change, jointed over control, with exploratory ranges (Pulisic; moments resampled singly, windows overlap): hand* ankles 1.01 (0.99-1.05), toes 0.94 (0.92-1.00); automatic ankles 1.00 (0.99-1.03), toes 0.98 (0.96-1.01).

## Made-up kick: a check of sampling and smoothing, not of real foot speed

Pulisic cameras, 2 px noise, 5 runs. Peak speed is the largest speed between two sampled moments (33 ms apart). The path is hand-made and planar.

| | true | 33 ms knots | 67 ms knots |
|---|---|---|---|
| peak toe speed, m/s | 17.2 | 16.9 | 17.2 |
| same, feet hidden 8 frames at the peak | 17.2 | **12.5** | **14.1** |

With the feet hidden the kicking foot is 13.5 cm off (control: 12.3 m/s, 15.2 cm). The drop from 17.2 to 12.5 m/s does not separate smoothing from missing information.

## The real kick (Pulisic, nothing hidden)

Peak ankle / toe speed, m/s: current 13.7/15.4, control 13.1/14.1, jointed 13.1/14.0, 67 ms knots 9.8/13.6.

At front -4 control and jointed put the ankle in the same place, 38 px from the model's. Their foot points back toward the body, which looks wrong.

## Ankle limit, 60-160° (Pulisic, 103 tests, soft limit)

| | tests outside | test-moments outside | worst excess |
|---|---|---|---|
| control, right / left | 89 / 10 | 3.5% / 0.6% | 49° / 43° |
| jointed, right / left | 89 / 10 | 3.3% / 0.4% | 0.4° / 0.4° |

The jointed body removes the large excursions, not the small ones.

## Why this version may be held back

Untested (Pulisic):
- It reuses the control's choices of which observations to reject, and its noise scales, frozen.
- Its smoothness penalty acts on joint positions, which resists a fast swing of the foot.
- It starts only from the control's fit.
- The foot's direction around the shin is not constrained: a foot pointing backwards satisfies every limit.

## Limits (Pulisic)

- At -4 only side's kicking ankle is used.
- 67 ms knots also fail, with ankles 15% worse than control.
- No setting was changed after seeing results.
- Review fixes changed scoring slightly, not fits or verdict.
