# Hidden-foot test: current fitter and control (Pulisic)

**The control is only slightly better than the current fitter. Learned weights help only a little, and even that is not a clean attribution: the control also gets extra solves and rejection passes.**

Feet were hidden from the fitter in 102 tests, then scored. Every cell: median / 90th percentile error, % of his height in the picture. All methods are scored on the same cases.

## Main table (Pulisic)

| hidden feet | method | pooled† | one angle | windows | one moment | to beat† |
|---|---|---|---|---|---|---|
| hand*, ankles | no body | 9.2/22.7 | 6.6/20.4 | 9.9/23.4 | 4.6/15.7 |  |
|  | current | 4.6/14.7 | 4.7/9.6 | 4.7/15.2 | 3.9/9.8 |  |
|  | control | 4.4/13.1 | 4.8/9.6 | 4.4/13.3 | 3.6/9.0 | **9.8** |
| hand*, toes | no body | 13.0/32.8 | 9.6/38.3 | 14.4/33.2 | 7.6/22.0 |  |
|  | current | 8.2/24.8 | 8.5/16.9 | 8.5/26.6 | 6.0/17.4 |  |
|  | control | 8.4/24.4 | 8.4/16.5 | 8.7/25.1 | 5.8/14.3 | **18.3** |
| automatic, ankles | no body | 9.1/24.3 | 7.4/29.1 | 9.6/24.3 | 4.5/16.1 |  |
|  | current | 5.3/19.7 | 5.6/18.1 | 5.3/20.0 | 4.4/16.0 |  |
|  | control | 5.0/18.4 | 5.7/18.4 | 5.0/18.5 | 3.7/15.2 | **13.7** |
| automatic, toes | no body | 11.4/32.0 | 7.7/34.3 | 12.0/32.0 | 4.6/18.1 |  |
|  | current | 7.3/28.1 | 7.1/22.8 | 7.5/28.5 | 4.3/18.4 |  |
|  | control | 7.1/26.7 | 7.1/21.6 | 7.2/27.4 | 3.8/16.8 | **20.0** |

*Primary hand score: left/right names exchanged in live -12 and side -14, where the marker seems to have mixed them up.

†Case-pooled, mostly window tests: 78 of the 102 tests are overlapping windows (4 to 12 frames, all angles hidden). "To beat" is 75% of the control's pooled 90th percentile, from unrounded numbers on every hidden case.

Hand marks are real truth, but few. Automatic joints come from the model that feeds the fit: self-consistency, not accuracy.

**Sensitivity, marks as placed (Pulisic).** Control: ankles 4.8/23.5, toes 9.0/32.4. Bars would be 17.5 and 24.3.

**Unanswered (Pulisic).** No body: 24 of 5,649 cases, left out for everyone. Current and control: 0.

**Shown feet, median (Pulisic), current then control.** Hand as placed: ankles 2.6, 2.8; toes 5.6, 4.9. Automatic: ankles 2.3, 2.3; toes 2.5, 2.4.

## Control over current (Pulisic)

Ratio of hidden 90th percentiles, with **exploratory** ranges (moments resampled singly; windows overlap): hand* ankles 0.89 (0.83-0.99), toes 0.98 (0.93-1.01); automatic ankles 0.93 (0.89-0.98), toes 0.95 (0.92-0.98).

## Learned weights (Pulisic, nothing hidden)

Noise, % of his height, left/right foot. The current fitter assumes 3.0.

| | live | side | front |
|---|---|---|---|
| ankles | 5.1/4.3 | 2.6/2.6 | 3.1/3.6 |
| toes | 5.9/5.4 | 2.8/2.4 | 3.6/3.6 |

## Left/right names (Pulisic)

Each test now names left and right from its shown joints only. No name changed in 9,579 test-and-picture pairs. The closest exchange gains 5.5 px with the feet hidden; 4.5 is needed. No reference body takes part.

## What changed after the review fixes (Pulisic)

- The fits are identical to before. Scoring everyone on the same cases moved the pooled hand 90th percentiles (as placed): current ankles 23.8 to 24.0, toes 35.3 to 35.5; control ankles 23.3 to 23.5, toes 32.4 to 32.4.
- Pooled automatic: control ankles 18.3 to 18.4, toes 26.7 to 26.7; current 19.7 and 28.1, no change. No body: no change anywhere.
- Names-exchanged marks are now the main hand score. The automatic ankle bar moved from 13.8 to 13.7 (rounding).

## Limits (Pulisic)

- 69 ankle and 60 toe marks are reused across tests.
- The kicking foot at -4 and -2 has no usable mark.
- Steady disagreement between angles stays in every score.
