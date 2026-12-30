# Cut detector benchmark

**PROVISIONAL: old reference lists made while tuning our detector, not the hand-labelled test set. On Nt8198a0acA the reference IS our detector's output, so ours scores 100% there by construction.**

Labels: `pipeline/step1/bench/reference`. Tolerance 2 frames at 25 fps, scaled by fps. Ignored types: none.
Scored videos: Nt8198a0acA, pulisic-bicycle-kick.
Predicted but not labelled (not scored): 4ow3pfN9g88, 6VGnwUTpIVg, PfofPAS4M2I, Y1YgnpYyQfc, nQh0yHggxbQ, yfbTTmvIGG0.
Detectors run with their default settings, plus one rule of ours for `transnetv2`: a run of 2 or fewer frames above the threshold counts as a hard cut at the frame after the run.

## Summary

| detector | video | precision | recall | F1 | TP | FP | FN | cut error (frames) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| ours | Nt8198a0acA | 1.000 | 1.000 | 1.000 | 13 | 0 | 0 | 0.00 | 7.5 |
| ours | pulisic-bicycle-kick | 1.000 | 1.000 | 1.000 | 13 | 0 | 0 | 0.00 | 7.8 |
| ours | ALL | 1.000 | 1.000 | 1.000 | 26 | 0 | 0 | 0.00 | - |
| pyscenedetect_adaptive | Nt8198a0acA | 1.000 | 0.846 | 0.917 | 11 | 0 | 2 | 0.00 | 3.0 |
| pyscenedetect_adaptive | pulisic-bicycle-kick | 0.625 | 0.385 | 0.476 | 5 | 3 | 8 | 0.00 | 3.2 |
| pyscenedetect_adaptive | ALL | 0.842 | 0.615 | 0.711 | 16 | 3 | 10 | 0.00 | - |
| pyscenedetect_content | Nt8198a0acA | 0.722 | 1.000 | 0.839 | 13 | 5 | 0 | 0.00 | 3.0 |
| pyscenedetect_content | pulisic-bicycle-kick | 0.286 | 0.462 | 0.353 | 6 | 15 | 7 | 0.67 | 3.6 |
| pyscenedetect_content | ALL | 0.487 | 0.731 | 0.585 | 19 | 20 | 7 | 0.21 | - |
| transnetv2 | Nt8198a0acA | 1.000 | 0.923 | 0.960 | 12 | 0 | 1 | 0.00 | 30.1 |
| transnetv2 | pulisic-bicycle-kick | 0.917 | 0.846 | 0.880 | 11 | 1 | 2 | 0.00 | 38.9 |
| transnetv2 | ALL | 0.958 | 0.885 | 0.920 | 23 | 1 | 3 | 0.00 | - |

## Recall by labelled type (found/labelled)

False alarms have no labelled type, so precision and F1 exist only overall.

| detector | cut | dissolve |
|---|---|---|
| ours | 20/20 (1.00) | 6/6 (1.00) |
| pyscenedetect_adaptive | 16/20 (0.80) | 0/6 (0.00) |
| pyscenedetect_content | 19/20 (0.95) | 0/6 (0.00) |
| transnetv2 | 17/20 (0.85) | 6/6 (1.00) |

## Misses and false alarms (frame numbers)

### ours

- Nt8198a0acA (tolerance 2)
  - missed: none
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: none
  - false: none

### pyscenedetect_adaptive

- Nt8198a0acA (tolerance 2)
  - missed: 506 (cut), 3099 (cut)
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: 1846 (cut), 1884 (cut), 2804 (dissolve), 3360 (dissolve), 3796 (dissolve), 4225 (dissolve), 4586 (dissolve), 4948 (dissolve)
  - false: 1872, 1890, 4135

### pyscenedetect_content

- Nt8198a0acA (tolerance 2)
  - missed: none
  - false: 660, 2228, 2278, 2304, 2364
- pulisic-bicycle-kick (tolerance 5)
  - missed: 1884 (cut), 2804 (dissolve), 3360 (dissolve), 3796 (dissolve), 4225 (dissolve), 4586 (dissolve), 4948 (dissolve)
  - false: 630, 776, 963, 982, 1034, 1058, 1890, 3563, 3655, 3727, 3776, 4056, 4105, 4254, 4336

### transnetv2

- Nt8198a0acA (tolerance 2)
  - missed: 506 (cut)
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: 1846 (cut), 1884 (cut)
  - false: 1890
