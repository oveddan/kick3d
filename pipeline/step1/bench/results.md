# Cut detector benchmark

Labels: `pipeline/step1/testset`. Tolerance 2 frames at 25 fps, scaled by fps. Ignored types: none.
Scored videos: 4ow3pfN9g88, 6VGnwUTpIVg, Nt8198a0acA, PfofPAS4M2I, Y1YgnpYyQfc, nQh0yHggxbQ, pulisic-bicycle-kick, yfbTTmvIGG0.
Detectors run with their default settings, plus one rule of ours for `transnetv2`: a run of 2 or fewer frames above the threshold counts as a hard cut at the frame after the run.

## Summary

| detector | video | precision | recall | F1 | TP | FP | FN | cut error (frames) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| ours | 4ow3pfN9g88 | 1.000 | 1.000 | 1.000 | 15 | 0 | 0 | 0.00 | 11.6 |
| ours | 6VGnwUTpIVg | 0.708 | 0.773 | 0.739 | 17 | 7 | 5 | - | 2.2 |
| ours | Nt8198a0acA | 1.000 | 1.000 | 1.000 | 13 | 0 | 0 | 0.00 | 7.5 |
| ours | PfofPAS4M2I | 0.900 | 0.818 | 0.857 | 9 | 1 | 2 | 0.00 | 7.0 |
| ours | Y1YgnpYyQfc | 0.960 | 1.000 | 0.980 | 24 | 1 | 0 | 0.00 | 1.1 |
| ours | nQh0yHggxbQ | 1.000 | 0.923 | 0.960 | 12 | 0 | 1 | 0.00 | 12.5 |
| ours | pulisic-bicycle-kick | 0.923 | 1.000 | 0.960 | 12 | 1 | 0 | 0.00 | 7.8 |
| ours | yfbTTmvIGG0 | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 | 0.00 | 6.9 |
| ours | ALL | 0.919 | 0.934 | 0.927 | 114 | 10 | 8 | 0.00 | - |
| pyscenedetect_adaptive | 4ow3pfN9g88 | 1.000 | 0.933 | 0.966 | 14 | 0 | 1 | 0.00 | 6.0 |
| pyscenedetect_adaptive | 6VGnwUTpIVg | 1.000 | 0.045 | 0.087 | 1 | 0 | 21 | - | 3.2 |
| pyscenedetect_adaptive | Nt8198a0acA | 1.000 | 0.846 | 0.917 | 11 | 0 | 2 | 0.00 | 3.0 |
| pyscenedetect_adaptive | PfofPAS4M2I | 1.000 | 0.909 | 0.952 | 10 | 0 | 1 | 0.00 | 4.4 |
| pyscenedetect_adaptive | Y1YgnpYyQfc | 1.000 | 0.667 | 0.800 | 16 | 0 | 8 | 0.00 | 1.6 |
| pyscenedetect_adaptive | nQh0yHggxbQ | 1.000 | 0.769 | 0.870 | 10 | 0 | 3 | 0.00 | 6.7 |
| pyscenedetect_adaptive | pulisic-bicycle-kick | 0.750 | 0.500 | 0.600 | 6 | 2 | 6 | 0.00 | 3.2 |
| pyscenedetect_adaptive | yfbTTmvIGG0 | 1.000 | 0.833 | 0.909 | 10 | 0 | 2 | 0.00 | 2.9 |
| pyscenedetect_adaptive | ALL | 0.975 | 0.639 | 0.772 | 78 | 2 | 44 | 0.00 | - |
| pyscenedetect_content | 4ow3pfN9g88 | 0.667 | 0.933 | 0.778 | 14 | 7 | 1 | 0.00 | 6.2 |
| pyscenedetect_content | 6VGnwUTpIVg | 0.306 | 0.500 | 0.379 | 11 | 25 | 11 | - | 3.2 |
| pyscenedetect_content | Nt8198a0acA | 0.722 | 1.000 | 0.839 | 13 | 5 | 0 | 0.00 | 3.0 |
| pyscenedetect_content | PfofPAS4M2I | 0.714 | 0.909 | 0.800 | 10 | 4 | 1 | 0.00 | 4.3 |
| pyscenedetect_content | Y1YgnpYyQfc | 0.513 | 0.833 | 0.635 | 20 | 19 | 4 | 0.00 | 1.6 |
| pyscenedetect_content | nQh0yHggxbQ | 0.688 | 0.846 | 0.759 | 11 | 5 | 2 | 0.00 | 6.7 |
| pyscenedetect_content | pulisic-bicycle-kick | 0.286 | 0.500 | 0.364 | 6 | 15 | 6 | 0.00 | 3.6 |
| pyscenedetect_content | yfbTTmvIGG0 | 0.423 | 0.917 | 0.579 | 11 | 15 | 1 | 0.09 | 2.8 |
| pyscenedetect_content | ALL | 0.503 | 0.787 | 0.613 | 96 | 95 | 26 | 0.01 | - |
| transnetv2 | 4ow3pfN9g88 | 1.000 | 0.933 | 0.966 | 14 | 0 | 1 | 0.00 | 66.5 |
| transnetv2 | 6VGnwUTpIVg | 0.950 | 0.864 | 0.905 | 19 | 1 | 3 | - | 45.0 |
| transnetv2 | Nt8198a0acA | 1.000 | 0.923 | 0.960 | 12 | 0 | 1 | 0.00 | 30.1 |
| transnetv2 | PfofPAS4M2I | 1.000 | 1.000 | 1.000 | 11 | 0 | 0 | 0.00 | 25.7 |
| transnetv2 | Y1YgnpYyQfc | 1.000 | 1.000 | 1.000 | 24 | 0 | 0 | 0.00 | 29.6 |
| transnetv2 | nQh0yHggxbQ | 1.000 | 1.000 | 1.000 | 13 | 0 | 0 | 0.00 | 49.2 |
| transnetv2 | pulisic-bicycle-kick | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 | 0.00 | 38.9 |
| transnetv2 | yfbTTmvIGG0 | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 | 0.00 | 29.5 |
| transnetv2 | ALL | 0.992 | 0.959 | 0.975 | 117 | 1 | 5 | 0.00 | - |

## Recall by labelled type (found/labelled)

False alarms have no labelled type, so precision and F1 exist only overall.

| detector | cut | dissolve | other | sting |
|---|---|---|---|---|
| ours | 84/87 (0.97) | 25/29 (0.86) | 2/3 (0.67) | 3/3 (1.00) |
| pyscenedetect_adaptive | 75/87 (0.86) | 0/29 (0.00) | 1/3 (0.33) | 2/3 (0.67) |
| pyscenedetect_content | 80/87 (0.92) | 11/29 (0.38) | 2/3 (0.67) | 3/3 (1.00) |
| transnetv2 | 86/87 (0.99) | 26/29 (0.90) | 3/3 (1.00) | 2/3 (0.67) |

## Misses and false alarms (frame numbers)

### ours

- 4ow3pfN9g88 (tolerance 4)
  - missed: none
  - false: none
- 6VGnwUTpIVg (tolerance 2)
  - missed: 0-33 (other), 787-790 (dissolve), 989-992 (dissolve), 3637-3640 (dissolve), 3944-3947 (dissolve)
  - false: 2146 (cut), 2158 (cut), 2189 (cut), 2197 (cut), 2788 (cut), 2864 (cut), 2897 (cut)
- Nt8198a0acA (tolerance 2)
  - missed: none
  - false: none
- PfofPAS4M2I (tolerance 5)
  - missed: 1075 (cut), 1432 (cut)
  - false: 3399 (dissolve)
- Y1YgnpYyQfc (tolerance 2)
  - missed: none
  - false: 452 (cut)
- nQh0yHggxbQ (tolerance 4)
  - missed: 5945 (cut)
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: none
  - false: 1846 (cut)
- yfbTTmvIGG0 (tolerance 5)
  - missed: none
  - false: none

### pyscenedetect_adaptive

- 4ow3pfN9g88 (tolerance 4)
  - missed: 6771-6794 (sting)
  - false: none
- 6VGnwUTpIVg (tolerance 2)
  - missed: 0-33 (other), 194-198 (dissolve), 260-261 (dissolve), 787-790 (dissolve), 989-992 (dissolve), 1069-1072 (dissolve), 1271-1273 (dissolve), 1615-1616 (dissolve), 2031-2033 (dissolve), 2232-2234 (dissolve), 2287-2301 (dissolve), 2567-2569 (dissolve), 2780-2782 (dissolve), 2988-2990 (dissolve), 3458-3459 (dissolve), 3637-3640 (dissolve), 3871-3873 (dissolve), 3944-3947 (dissolve), 3996-3999 (dissolve), 4030-4033 (dissolve), 4121-4122 (dissolve)
  - false: none
- Nt8198a0acA (tolerance 2)
  - missed: 506 (cut), 3099 (cut)
  - false: none
- PfofPAS4M2I (tolerance 5)
  - missed: 2503-2513 (dissolve)
  - false: none
- Y1YgnpYyQfc (tolerance 2)
  - missed: 442 (cut), 487 (cut), 539 (cut), 702 (cut), 1381 (cut), 1834 (cut), 2222-2232 (dissolve), 3036 (cut)
  - false: none
- nQh0yHggxbQ (tolerance 4)
  - missed: 637 (cut), 2060-2073 (dissolve), 3217 (other)
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: 2797-2807 (dissolve), 3349-3361 (dissolve), 3786-3797 (dissolve), 4221-4231 (dissolve), 4582-4595 (dissolve), 4943-4955 (dissolve)
  - false: 1890, 4135
- yfbTTmvIGG0 (tolerance 5)
  - missed: 2030 (cut), 2763 (cut)
  - false: none

### pyscenedetect_content

- 4ow3pfN9g88 (tolerance 4)
  - missed: 3274 (cut)
  - false: 589, 614, 2052, 2122, 3124, 3172, 3264
- 6VGnwUTpIVg (tolerance 2)
  - missed: 0-33 (other), 787-790 (dissolve), 989-992 (dissolve), 1271-1273 (dissolve), 1615-1616 (dissolve), 2287-2301 (dissolve), 2780-2782 (dissolve), 2988-2990 (dissolve), 3944-3947 (dissolve), 3996-3999 (dissolve), 4030-4033 (dissolve)
  - false: 40, 66, 894, 919, 944, 1005, 1022, 1039, 1648, 1680, 1844, 1861, 1914, 1941, 1969, 2754, 2805, 2821, 2995, 3092, 3237, 3265, 3391, 3992, 4076
- Nt8198a0acA (tolerance 2)
  - missed: none
  - false: 660, 2228, 2278, 2304, 2364
- PfofPAS4M2I (tolerance 5)
  - missed: 1075 (cut)
  - false: 2405, 2653, 3122, 3203
- Y1YgnpYyQfc (tolerance 2)
  - missed: 487 (cut), 702 (cut), 1834 (cut), 2222-2232 (dissolve)
  - false: 603, 638, 674, 722, 745, 1309, 1699, 1893, 1971, 2017, 2236, 2261, 2352, 2402, 2588, 2606, 2646, 3086, 3133
- nQh0yHggxbQ (tolerance 4)
  - missed: 2060-2073 (dissolve), 5945 (cut)
  - false: 656, 678, 2620, 2809, 2884
- pulisic-bicycle-kick (tolerance 5)
  - missed: 2797-2807 (dissolve), 3349-3361 (dissolve), 3786-3797 (dissolve), 4221-4231 (dissolve), 4582-4595 (dissolve), 4943-4955 (dissolve)
  - false: 630, 776, 963, 982, 1034, 1058, 1890, 3563, 3655, 3727, 3776, 4056, 4105, 4254, 4336
- yfbTTmvIGG0 (tolerance 5)
  - missed: 2763 (cut)
  - false: 2405, 2454, 2489, 2549, 2618, 2654, 2779, 2799, 2828, 3225, 3308, 3408, 3605, 3637, 4018

### transnetv2

- 4ow3pfN9g88 (tolerance 4)
  - missed: 6771-6794 (sting)
  - false: none
- 6VGnwUTpIVg (tolerance 2)
  - missed: 787-790 (dissolve), 2567-2569 (dissolve), 3458-3459 (dissolve)
  - false: 3230
- Nt8198a0acA (tolerance 2)
  - missed: 506 (cut)
  - false: none
- PfofPAS4M2I (tolerance 5)
  - missed: none
  - false: none
- Y1YgnpYyQfc (tolerance 2)
  - missed: none
  - false: none
- nQh0yHggxbQ (tolerance 4)
  - missed: none
  - false: none
- pulisic-bicycle-kick (tolerance 5)
  - missed: none
  - false: none
- yfbTTmvIGG0 (tolerance 5)
  - missed: none
  - false: none
