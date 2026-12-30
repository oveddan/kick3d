# Tables

Made by `tables.py`.

All distances in cm, middle / 9 in 10. "Answered" is how many views the method did not decline.

## Instants with an answer to compare with

| clip | live runs stored | most instants by 3+ views in a live run | most by 2 | long tracks, instants by 3+ | by 2 |
| --- | --- | --- | --- | --- | --- |
| Serie A | 30 | 9 | 12 | 1149 | 600 |
| Lamine Yamal | 10 | 3 | 7 | 456 | 198 |
| nQh0 | 6 | 11 | 10 | 675 | 91 |
| Pulisic | 6 | 7 | 8 | 609 | 365 |
| Bellingham | 8 | 12 | 7 | 466 | 132 |
| De Bruyne | 10 | 2 | 4 | 0 | 82 |
| Ronaldo | 4 | 5 | 5 | 536 | 113 |
| Vinícius | 2 | 0 | 10 | 0 | 0 |

## The several-view answer's own error: the same frame in two separate tracks

| clip | one | other | pictures | distance | height |
| --- | --- | --- | --- | --- | --- |
| Serie A | whole_move/20261229-114835-8b7c64 | whole_move/fixes_seriea | 350 | 1 / 10 | 0 / 2 |
| Serie A | whole_move/20261229-102425-88c0dd | whole_move/20261229-114835-8b7c64 | 101 | 10 / 19 | 2 / 7 |
| Serie A | whole_move/20261229-102425-88c0dd | whole_move/fixes_seriea | 109 | 10 / 20 | 2 / 7 |
| Lamine Yamal | passer/out_yamal | whole_move/fixes_yamal | 10 | 12 / 14 | 0 / 1 |
| nQh0 | passer/out_modric | whole_move/fixes_modric | 94 | 36 / 65 | 6 / 11 |
| Pulisic | passer/out_pulisic_fitted | whole_move/fixes_pulisic | 66 | 7 / 12 | 1 / 3 |
| Bellingham | passer/out_bellingham_fitted | whole_move/fixes_bellingham | 19 | 10 / 18 | 4 / 5 |

## Summary, long tracks, ball in the air, answers it stands by

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 13 of 120 | 260 | 886 / 1866 | 886 / 1866 | 1 / 4 | 216 / 291 | 4.4 (10) | 14 |
| A physics, drag | 12 of 120 | 229 | 858 / 1643 | 858 / 1643 | 1 / 3 | 119 / 272 | 4.1 (9) | 7 |
| B size | 120 of 120 | 2747 | 670 / 2210 | 670 / 2210 | 2 / 6 | 111 / 442 | 11.3 (25) | 47 |
| A and B together | 11 of 120 | 209 | 785 / 1687 | 785 / 1687 | 1 / 3 | 106 / 242 | 3.8 (9) | 5 |
| yardstick: on the grass | 113 of 120 | 2616 | 990 / 3809 | 990 / 3809 | 2 / 7 | 175 / 438 | 6.5 (15) | 43 |

## Summary, long tracks, ball in the air, every fit, also the declined

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 13 of 120 | 2747 | 2226 / 5361 | 2225 / 5361 | 3 / 28 | 356 / 1034 | 6.3 (14) | 27 |
| A physics, drag | 12 of 120 | 2747 | 2224 / 5408 | 2224 / 5408 | 3 / 20 | 378 / 972 | 5.5 (12) | 15 |
| B size | 120 of 120 | 2747 | 670 / 2210 | 670 / 2210 | 2 / 6 | 111 / 442 | 11.3 (25) | 47 |
| A and B together | 11 of 120 | 2747 | 1774 / 5045 | 1774 / 5041 | 3 / 19 | 271 / 904 | 4.9 (11) | 15 |
| yardstick: on the grass | 113 of 120 | 2616 | 990 / 3809 | 990 / 3809 | 2 / 7 | 175 / 438 | 6.5 (15) | 43 |

## Summary, long tracks, ball on the grass, answers it stands by

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 24 of 50 | 637 | 7 / 17 | 6 / 16 | 2 / 7 | 1 / 2 | 0.4 (1) | 5 |
| A physics, drag | 35 of 50 | 955 | 8 / 18 | 6 / 17 | 2 / 7 | 1 / 2 | 0.4 (1) | 7 |
| B size | 50 of 50 | 1342 | 488 / 1801 | 488 / 1801 | 2 / 6 | 90 / 364 | 16.3 (36) | 58 |
| A and B together | 39 of 50 | 1065 | 8 / 18 | 6 / 17 | 2 / 7 | 1 / 2 | 0.4 (1) | 6 |
| yardstick: on the grass | 50 of 50 | 1342 | 7 / 18 | 7 / 18 | 2 / 6 | 1 / 2 | 0.2 (0) | 4 |

## Summary, long tracks, ball on the grass, every fit, also the declined

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 24 of 50 | 1342 | 148 / 1033938386 | 145 / 1033938341 | 12 / 281401 | 4 / 174512901 | 66.1 (148) | 27 |
| A physics, drag | 35 of 50 | 1342 | 11 / 32680 | 9 / 32680 | 4 / 42 | 1 / 6832 | 0.5 (1) | 8 |
| B size | 50 of 50 | 1342 | 488 / 1801 | 488 / 1801 | 2 / 6 | 90 / 364 | 16.3 (36) | 58 |
| A and B together | 39 of 50 | 1342 | 9 / 30 | 7 / 23 | 3 / 14 | 1 / 2 | 0.5 (1) | 6 |
| yardstick: on the grass | 50 of 50 | 1342 | 7 / 18 | 7 / 18 | 2 / 6 | 1 / 2 | 0.2 (0) | 4 |

## Summary, live runs, the 0.2 s after the shot, ball in the air, answers it stands by

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 44 of 102 | 356 | 105 / 291 | 105 / 291 | 2 / 7 | 31 / 50 | 5.0 (11) | 48 |
| A physics, drag | 43 of 102 | 352 | 104 / 290 | 104 / 290 | 2 / 7 | 31 / 49 | 5.0 (11) | 48 |
| A physics, drag, from the foot | 10 of 102 | 99 | 87 / 283 | 87 / 283 | 6 / 9 | 26 / 63 | 2.9 (6) | 23 |
| B size | 62 of 102 | 372 | 616 / 1383 | 616 / 1383 | 3 / 9 | 107 / 355 | 72.8 (163) | 75 |
| A and B together | 17 of 62 | 144 | 180 / 451 | 180 / 451 | 3 / 8 | 32 / 72 | 7.6 (17) | 50 |
| A and B, from the foot | 9 of 62 | 98 | 76 / 181 | 76 / 181 | 4 / 9 | 24 / 62 | 2.0 (5) | 15 |
| yardstick: on the grass | 95 of 102 | 833 | 236 / 867 | 236 / 867 | 3 / 9 | 44 / 159 | 5.0 (11) | 40 |

## Summary, live runs, the 0.2 s after the shot, ball in the air, every fit, also the declined

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A physics, no drag | 44 of 102 | 878 | 796 / 3647 | 796 / 3647 | 3 / 8 | 99 / 614 | 5.6 (13) | 47 |
| A physics, drag | 43 of 102 | 878 | 864 / 3635 | 864 / 3635 | 3 / 8 | 106 / 621 | 5.6 (13) | 46 |
| A physics, drag, from the foot | 10 of 102 | 878 | 134 / 481 | 134 / 481 | 4 / 9 | 28 / 118 | 3.9 (9) | 46 |
| B size | 62 of 102 | 372 | 616 / 1383 | 616 / 1383 | 3 / 9 | 107 / 355 | 72.8 (163) | 75 |
| A and B together | 17 of 62 | 607 | 246 / 1292 | 245 / 1292 | 4 / 9 | 48 / 326 | 4.5 (10) | 50 |
| A and B, from the foot | 9 of 62 | 607 | 105 / 386 | 105 / 386 | 4 / 9 | 25 / 81 | 3.4 (8) | 38 |
| yardstick: on the grass | 95 of 102 | 833 | 236 / 867 | 236 / 867 | 3 / 9 | 44 / 159 | 5.0 (11) | 40 |

## A physics, drag, ball in the air, 3+ views, one row a clip (every fit)

| clip | runs | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serie A | long | 4 of 34 | 822 | 3125 / 5237 | 3125 / 5237 | 8 / 50 | 511 / 1359 | 5.9 (13) | 23 |
| Serie A | live | 42 of 51 | 417 | 142 / 1225 | 142 / 1225 | 2 / 8 | 36 / 231 | 5.1 (11) | 49 |
| Lamine Yamal | long | 1 of 5 | 146 | 1743 / 3174 | 1743 / 3174 | 5 / 17 | 242 / 2064 | 13.8 (31) | 21 |
| Lamine Yamal | live | 0 of 2 | 16 | 2770 / 67317 | 2770 / 67316 | 6 / 42 | 464 / 20491 | - | - |
| nQh0 | long | 0 of 28 | 602 | 3741 / 6056 | 3741 / 6056 | 3 / 12 | 699 / 1012 | 6.6 (15) | 12 |
| nQh0 | live | 0 of 9 | 108 | 3245 / 3838 | 3245 / 3838 | 2 / 4 | 547 / 708 | 8.5 (19) | 12 |
| Pulisic | long | 2 of 15 | 406 | 2184 / 5004 | 2184 / 5004 | 2 / 20 | 198 / 401 | 5.6 (13) | 15 |
| Pulisic | live | 0 of 4 | 42 | 3829 / 4890 | 3829 / 4890 | 2 / 7 | 303 / 511 | 15.0 (34) | 16 |
| Bellingham | long | 4 of 22 | 466 | 1221 / 3373 | 1221 / 3373 | 2 / 6 | 348 / 721 | 2.3 (5) | 12 |
| Bellingham | live | 1 of 30 | 279 | 1702 / 2680 | 1702 / 2680 | 4 / 8 | 350 / 641 | 5.6 (13) | 45 |
| De Bruyne | live | 0 of 2 | 2 | 104 / 152 | 104 / 152 | 11 / 14 | 25 / 25 | - | - |
| Ronaldo | long | 1 of 16 | 305 | 1688 / 2958 | 1688 / 2958 | 2 / 7 | 222 / 549 | 6.3 (14) | 10 |
| Ronaldo | live | 0 of 4 | 14 | 962 / 3264 | 962 / 3264 | 4 / 7 | 312 / 514 | 8.2 (18) | 15 |

## B size, ball in the air, 3+ views, one row a clip (every fit)

| clip | runs | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serie A | long | 34 of 34 | 822 | 536 / 1327 | 536 / 1327 | 2 / 6 | 104 / 360 | 9.8 (22) | 48 |
| Serie A | live | 26 of 51 | 212 | 637 / 998 | 637 / 998 | 2 / 7 | 107 / 303 | 73.0 (163) | 83 |
| Lamine Yamal | long | 5 of 5 | 146 | 1851 / 4096 | 1851 / 4096 | 5 / 14 | 380 / 1209 | 41.0 (92) | 50 |
| Lamine Yamal | live | 0 of 2 | 4 | 393 / 2728 | 393 / 2728 | 4 / 8 | 67 / 487 | - | - |
| nQh0 | long | 28 of 28 | 602 | 895 / 2016 | 895 / 2016 | 1 / 4 | 162 / 359 | 9.2 (21) | 47 |
| nQh0 | live | 9 of 9 | 57 | 357 / 1073 | 357 / 1073 | 3 / 6 | 73 / 160 | 28.3 (63) | 37 |
| Pulisic | long | 15 of 15 | 406 | 442 / 1933 | 442 / 1933 | 2 / 5 | 32 / 188 | 32.5 (73) | 54 |
| Pulisic | live | 3 of 4 | 15 | 386 / 2496 | 386 / 2496 | 2 / 3 | 34 / 189 | 56.9 (127) | 75 |
| Bellingham | long | 22 of 22 | 466 | 804 / 3108 | 804 / 3108 | 2 / 6 | 166 / 669 | 11.6 (26) | 37 |
| Bellingham | live | 24 of 30 | 83 | 715 / 2274 | 715 / 2274 | 6 / 11 | 156 / 462 | 84.8 (190) | 55 |
| De Bruyne | live | 0 of 2 | 1 | 1855 / 1855 | 1855 / 1855 | 16 / 16 | 264 / 264 | - | - |
| Ronaldo | long | 16 of 16 | 305 | 576 / 2367 | 576 / 2367 | 1 / 4 | 89 / 429 | 7.7 (17) | 36 |
| Ronaldo | live | 0 of 4 | 0 | - | - | - | - | - | - |

## A physics, drag, from the foot, ball in the air, 3+ views, one row a clip (every fit)

| clip | runs | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serie A | live | 4 of 51 | 417 | 160 / 400 | 160 / 400 | 2 / 8 | 33 / 119 | 3.6 (8) | 49 |
| Lamine Yamal | live | 0 of 2 | 16 | 724 / 3368 | 724 / 3368 | 5 / 12 | 124 / 577 | - | - |
| nQh0 | live | 3 of 9 | 108 | 108 / 532 | 108 / 532 | 3 / 6 | 22 / 76 | 1.3 (3) | 17 |
| Pulisic | live | 0 of 4 | 42 | 197 / 884 | 197 / 884 | 2 / 10 | 13 / 156 | 13.9 (31) | 82 |
| Bellingham | live | 3 of 30 | 279 | 117 / 557 | 116 / 557 | 6 / 12 | 22 / 127 | 16.4 (37) | 40 |
| De Bruyne | live | 0 of 2 | 2 | 261 / 416 | 260 / 416 | 10 / 15 | 153 / 267 | - | - |
| Ronaldo | live | 0 of 4 | 14 | 48 / 118 | 48 / 117 | 5 / 9 | 9 / 17 | 4.1 (9) | 11 |

## Only two views: distance from the two-view answer, live runs (every fit)

| clip | method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serie A | A physics, drag | 23 of 31 | 421 | 199 / 1780 | 199 / 1780 | 6 / 17 | 43 / 336 | 5.8 (13) | 45 |
| Serie A | A physics, drag, from the foot | 0 of 31 | 421 | 152 / 449 | 152 / 449 | 6 / 16 | 38 / 89 | 4.1 (9) | 37 |
| Serie A | B size | 20 of 31 | 259 | 658 / 1273 | 658 / 1273 | 5 / 12 | 112 / 301 | 60.5 (135) | 81 |
| Lamine Yamal | A physics, drag | 0 of 30 | 140 | 909 / 11518 | 909 / 11517 | 7 / 31 | 152 / 1916 | 69.0 (154) | 45 |
| Lamine Yamal | A physics, drag, from the foot | 0 of 30 | 140 | 362 / 1788 | 362 / 1788 | 6 / 20 | 68 / 294 | 23.6 (53) | 37 |
| Lamine Yamal | B size | 26 of 30 | 38 | 760 / 3587 | 760 / 3587 | 4 / 15 | 127 / 643 | 35.2 (79) | 86 |
| nQh0 | A physics, drag | 2 of 9 | 84 | 2406 / 3022 | 2406 / 3022 | 3 / 22 | 350 / 630 | 8.4 (19) | 16 |
| nQh0 | A physics, drag, from the foot | 3 of 9 | 84 | 123 / 472 | 123 / 471 | 5 / 30 | 17 / 63 | 3.3 (7) | 23 |
| nQh0 | B size | 9 of 9 | 51 | 339 / 956 | 339 / 956 | 4 / 30 | 69 / 136 | 9.8 (22) | 27 |
| Pulisic | A physics, drag | 2 of 14 | 105 | 3623 / 5307 | 3623 / 5307 | 2 / 12 | 292 / 480 | 4.7 (11) | 21 |
| Pulisic | A physics, drag, from the foot | 0 of 14 | 105 | 123 / 981 | 123 / 981 | 4 / 14 | 7 / 161 | 22.1 (50) | 14 |
| Pulisic | B size | 10 of 14 | 41 | 537 / 2027 | 537 / 2027 | 2 / 8 | 39 / 189 | 58.1 (130) | 98 |
| Bellingham | A physics, drag | 0 of 3 | 38 | 1262 / 2502 | 1262 / 2502 | 4 / 8 | 346 / 633 | 3.3 (7) | 14 |
| Bellingham | A physics, drag, from the foot | 0 of 3 | 38 | 52 / 423 | 51 / 423 | 5 / 10 | 22 / 86 | 0.8 (2) | 10 |
| Bellingham | B size | 3 of 3 | 17 | 1306 / 2280 | 1306 / 2280 | 5 / 17 | 313 / 491 | 85.1 (190) | 56 |
| De Bruyne | A physics, drag | 7 of 19 | 43 | 217 / 7309 | 216 / 7309 | 23 / 48 | 31 / 1117 | 11.4 (26) | 13 |
| De Bruyne | A physics, drag, from the foot | 0 of 19 | 43 | 210 / 1806 | 209 / 1806 | 21 / 32 | 30 / 364 | 12.9 (29) | 13 |
| De Bruyne | B size | 10 of 19 | 14 | 2111 / 2127 | 2110 / 2127 | 11 / 21 | 296 / 301 | - | - |
| Ronaldo | A physics, drag | 0 of 4 | 11 | 2938 / 3084 | 2938 / 3084 | 6 / 9 | 476 / 479 | 12.5 (28) | 16 |
| Ronaldo | A physics, drag, from the foot | 0 of 4 | 11 | 55 / 157 | 55 / 156 | 7 / 9 | 5 / 17 | 4.2 (9) | 12 |
| Ronaldo | B size | 0 of 4 | 0 | - | - | - | - | - | - |
| Vinícius | A physics, drag | 0 of 2 | 21 | 1167 / 3620 | 1167 / 3620 | 1 / 3 | 502 / 529 | 15.4 (34) | 23 |
| Vinícius | A physics, drag, from the foot | 1 of 2 | 21 | 126 / 1251 | 126 / 1251 | 2 / 5 | 45 / 182 | 38.9 (87) | 27 |
| Vinícius | B size | 0 of 2 | 0 | - | - | - | - | - | - |

## By length of the flight (every fit)

| flight | method | views | distance | same fit on made-up flights, plain gravity, 1 px noise |
| --- | --- | --- | --- | --- |
| 0.12 to 0.35 s | A physics, drag | 19 | 1262 / 4487 | - |
| 0.12 to 0.35 s | B size | 19 | 702 / 2605 | - |
| 0.35 to 0.60 s | A physics, drag | 36 | 1579 / 3476 | 284 |
| 0.35 to 0.60 s | B size | 36 | 777 / 3606 | - |
| 0.60 to 0.90 s | A physics, drag | 32 | 1038 / 2232 | 71 |
| 0.60 to 0.90 s | B size | 32 | 545 / 1602 | - |
| over 0.9 s | A physics, drag | 33 | 3458 / 5884 | 8 |
| over 0.9 s | B size | 33 | 760 / 2171 | - |

## Touches and bounces seen from one view

| clip | in the several-view tracks, a view each | found | invented |
| --- | --- | --- | --- |
| Serie A | 0 | 0 | 4 |
| Lamine Yamal | 8 | 4 | 7 |
| nQh0 | 1 | 1 | 1 |
| Pulisic | 9 | 7 | 15 |
| Bellingham | 11 | 11 | 12 |
| De Bruyne | 0 | 0 | 0 |
| Ronaldo | 0 | 0 | 4 |
| Vinícius | 0 | 0 | 0 |

## The model beside the others on the same frames, 3+ views

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C model, plain | 36 of 36 | 214 | 310 / 1567 | 243 / 1364 | 203 / 650 | 40 / 145 | 2.5 (6) | 30 |
| C model, helped | 36 of 36 | 214 | 285 / 611 | 257 / 505 | 69 / 209 | 30 / 85 | 2.7 (6) | 37 |
| A physics, drag | 3 of 22 | 105 | 1656 / 3402 | 1656 / 3402 | 2 / 7 | 304 / 725 | 4.1 (9) | 10 |
| B size | 21 of 22 | 104 | 509 / 2592 | 509 / 2592 | 2 / 7 | 87 / 725 | 11.2 (25) | 48 |
| yardstick: on the grass | 21 of 22 | 103 | 455 / 2036 | 455 / 2036 | 2 / 9 | 131 / 319 | 9.7 (22) | 42 |

## The model beside the others on the same frames, two views only

| method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C model, plain | 16 of 16 | 82 | 344 / 1033 | 220 / 682 | 184 / 665 | 53 / 130 | 2.5 (6) | 20 |
| C model, helped | 16 of 16 | 82 | 184 / 481 | 151 / 459 | 48 / 140 | 37 / 119 | 3.6 (8) | 14 |
| A physics, drag | 2 of 4 | 40 | 1338 / 3278 | 1338 / 3278 | 3 / 21 | 257 / 552 | 10.3 (23) | 11 |
| B size | 2 of 4 | 25 | 1592 / 3861 | 1592 / 3861 | 3 / 8 | 299 / 1215 | - | - |
| yardstick: on the grass | 4 of 4 | 39 | 337 / 2319 | 337 / 2319 | 4 / 21 | 72 / 304 | 1.5 (3) | 18 |

## The model, one row a clip

| clip | method | answered | instants | distance | along the view | across it | height | speed off, m/s (mph) | direction off, deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serie A | C model, plain | 6 of 6 | 36 | 367 / 1109 | 314 / 1018 | 248 / 570 | 115 / 154 | - | - |
| Serie A | C model, helped | 6 of 6 | 36 | 319 / 385 | 315 / 384 | 34 / 75 | 71 / 146 | - | - |
| Lamine Yamal | C model, plain | 8 of 8 | 48 | 573 / 1124 | 373 / 728 | 244 / 670 | 80 / 240 | - | - |
| Lamine Yamal | C model, helped | 8 of 8 | 48 | 396 / 689 | 392 / 681 | 78 / 148 | 40 / 173 | - | - |
| nQh0 | C model, plain | 6 of 6 | 36 | 98 / 473 | 53 / 312 | 84 / 337 | 18 / 46 | 1.3 (3) | 35 |
| nQh0 | C model, helped | 6 of 6 | 36 | 248 / 416 | 213 / 410 | 75 / 196 | 21 / 44 | 1.7 (4) | 37 |
| Pulisic | C model, plain | 6 of 6 | 36 | 308 / 699 | 278 / 636 | 102 / 308 | 11 / 47 | 6.5 (15) | 25 |
| Pulisic | C model, helped | 6 of 6 | 36 | 100 / 462 | 98 / 444 | 42 / 132 | 24 / 37 | 1.7 (4) | 12 |
| Bellingham | C model, plain | 8 of 8 | 48 | 262 / 376 | 164 / 288 | 178 / 257 | 37 / 83 | 3.4 (8) | 27 |
| Bellingham | C model, helped | 8 of 8 | 48 | 147 / 388 | 131 / 383 | 48 / 101 | 44 / 87 | 3.4 (8) | 46 |
| De Bruyne | C model, plain | 6 of 6 | 20 | 197 / 1433 | 63 / 1275 | 189 / 683 | 24 / 72 | 2.0 (5) | 19 |
| De Bruyne | C model, helped | 6 of 6 | 20 | 100 / 229 | 86 / 222 | 33 / 96 | 15 / 26 | 4.1 (9) | 10 |
| Ronaldo | C model, plain | 8 of 8 | 48 | 1103 / 3784 | 952 / 3308 | 427 / 1285 | 62 / 186 | - | - |
| Ronaldo | C model, helped | 8 of 8 | 48 | 451 / 696 | 350 / 561 | 178 / 479 | 43 / 78 | - | - |
| Vinícius | C model, plain | 4 of 4 | 24 | 507 / 1012 | 174 / 299 | 451 / 938 | 53 / 92 | 14.9 (33) | 121 |
| Vinícius | C model, helped | 4 of 4 | 24 | 260 / 503 | 251 / 464 | 48 / 194 | 71 / 96 | 2.2 (5) | 17 |

## The model asked twice: how far its two answers are apart

| method | places | distance | height |
| --- | --- | --- | --- |
| C model, plain | 148 | 94 / 349 | 16 / 81 |
| C model, helped | 148 | 81 / 281 | 10 / 45 |

## Runs held back because two views saw the ball at contact: launch speed, m/s (mph)

| clip | run | two-view answer | A physics, drag | A physics, drag, from the foot | B size |
| --- | --- | --- | --- | --- | --- |
| De Bruyne | early/debruyne/early-1 | 38.6 (86) | shot 0: -; shot 4: 374 (836) declined | shot 0: -; shot 4: 142 (317) declined | shot 0: -; shot 4: - |
| De Bruyne | early/debruyne/early-2 | 32.1 (72) | shot 0: 311 (696) declined; shot 4: 44 (99); shot 9: - | shot 0: 168 (375) declined; shot 4: 30 (67) declined; shot 9: - | shot 0: -; shot 4: -; shot 9: - |
| nQh0 | early/nq/early-1 | 24.6 (55) | shot 0: 18 (41) declined; shot 5: 16 (36) declined; shot 10: 13 (29) declined | shot 0: 27 (61) declined; shot 5: 24 (53); shot 10: 16 (35) declined | shot 0: 57 (128); shot 5: 33 (75); shot 10: 34 (77) |
| nQh0 | early/nq/normal-1 | 23.2 (52) | shot 0: 16 (36) declined; shot 5: 17 (39) declined; shot 10: 12 (28) declined | shot 0: 22 (49) declined; shot 5: 24 (53); shot 10: 22 (49) declined | shot 0: 52 (115); shot 5: 33 (75); shot 10: 64 (143) |
| Serie A | early/seriea/cutoff30-4 | 17.7 (40) | shot 0: 24 (54); shot 8: 19 (42) | shot 0: 20 (45) declined; shot 8: 23 (51) declined | shot 0: 91 (203); shot 8: 18 (39) |
| Serie A | early/seriea/normal-2 | 17.8 (40) | shot 0: 25 (56); shot 8: 28 (62) declined | shot 0: 20 (44) declined; shot 8: 24 (55) declined | shot 0: 91 (203); shot 8: 19 (43) |
| De Bruyne | pershot/debruyne/pershot-0 | 38.4 (86) | shot 0: -; shot 4: 44 (98) | shot 0: -; shot 4: 25 (56) declined | shot 0: -; shot 4: - |
| De Bruyne | pershot/debruyne/pershot-1 | 33.8 (76) | shot 0: 228 (510) declined; shot 4: 49 (109) declined | shot 0: 136 (304) declined; shot 4: 35 (78) declined | shot 0: -; shot 4: - |
| nQh0 | pershot/nq/early-1 | 24.6 (55) | shot 0: 31 (69); shot 5: 17 (37) declined; shot 10: 12 (26) declined | shot 0: 28 (62) declined; shot 5: 24 (54); shot 10: 15 (33) declined | shot 0: 57 (128); shot 5: 33 (75); shot 10: 34 (77) |
| nQh0 | pershot/nq/normal-1 | 23.2 (52) | shot 0: 14 (30) declined; shot 5: 17 (38) declined; shot 10: 13 (28) declined | shot 0: 21 (48) declined; shot 5: 24 (53); shot 10: 22 (49) declined | shot 0: 52 (115); shot 5: 33 (75); shot 10: 64 (143) |
| nQh0 | pershot/nq/pershot-1 | 23.1 (52) | shot 0: 15 (33) declined; shot 5: 17 (39) declined; shot 10: 12 (27) declined | shot 0: 22 (48) declined; shot 5: 24 (53); shot 10: 20 (46) declined | shot 0: 52 (115); shot 5: 33 (75); shot 10: 64 (143) |
| Pulisic | pershot/pulisic/pershot-1 | 19.5 (44) | shot 7: 15 (35) declined; shot 8: 24 (54); shot 9: 39 (87) declined | shot 7: 17 (38) declined; shot 8: 48 (107) declined; shot 9: 42 (95) declined | shot 7: 72 (161); shot 8: 268 (600); shot 9: - |
| Serie A | pershot/seriea/early-1 | 17.6 (39) | shot 0: 24 (54) declined; shot 6: 13 (29) | shot 0: 22 (49) declined; shot 6: 22 (49) declined | shot 0: 91 (203); shot 6: 17 (37) |
| Serie A | pershot/seriea/early-3 | 17.5 (39) | shot 0: 11 (24) declined; shot 6: 13 (29) | shot 0: 20 (44) declined; shot 6: 27 (60) declined | shot 0: 82 (184); shot 6: 21 (47) |
| Serie A | pershot/seriea/normal-1 | 17.3 (39) | shot 0: 25 (56); shot 2: 20 (46) declined; shot 6: 13 (29) | shot 0: 25 (56) declined; shot 2: 22 (48) declined; shot 6: 27 (60) declined | shot 0: 107 (240); shot 2: -; shot 6: 21 (47) |
| Serie A | pershot/seriea/pershot-1 | 17.5 (39) | shot 3: 12 (27); shot 8: 24 (53) declined | shot 3: 13 (30) declined; shot 8: 21 (47) declined | shot 3: -; shot 8: 24 (53) |
| Vinícius | pershot/vinicius/pershot-1 | 31.3 (70) | shot 0: 53 (118) declined; shot 1: 22 (49) declined | shot 0: 105 (235) declined; shot 1: 35 (79) | shot 0: -; shot 1: - |
| Serie A | explorer/20261227-203119-f62b42 | 18.1 (40) | shot 0: 24 (54); shot 2: 17 (38); shot 3: 13 (29); shot 9: 32 (72) | shot 0: 18 (40) declined; shot 2: 22 (50) declined; shot 3: 32 (72) declined; shot 9: 27 (61) declined | shot 0: 184 (411); shot 2: -; shot 3: -; shot 9: - |
| Serie A | explorer/20261227-234324-2f1272 | 17.8 (40) | shot 0: 25 (56); shot 8: 25 (56) declined | shot 0: 20 (44) declined; shot 8: 23 (52) declined | shot 0: 91 (203); shot 8: 19 (43) |
| Serie A | explorer/20261227-234611-0b0498 | 18.0 (40) | shot 0: 24 (55); shot 2: 18 (41); shot 3: 13 (29) | shot 0: 21 (46) declined; shot 2: 21 (46) declined; shot 3: 13 (30) declined | shot 0: 82 (182); shot 2: -; shot 3: - |
| Serie A | explorer/20261228-120550-3db83e | 18.4 (41) | shot 0: 26 (58); shot 2: 24 (54) declined; shot 6: 13 (29) | shot 0: 27 (60) declined; shot 2: 21 (48) declined; shot 6: 15 (33) declined | shot 0: 79 (177); shot 2: -; shot 6: 50 (111) |
| nQh0 | explorer/20261228-190159-78f4a7 | 24.6 (55) | shot 0: 31 (69); shot 5: 16 (35) declined; shot 10: 12 (28) declined | shot 0: 29 (64) declined; shot 5: 24 (54); shot 10: 15 (34) declined | shot 0: 57 (128); shot 5: 33 (75); shot 10: 34 (77) |
| Serie A | explorer/20261229-100733-f384f3-solver | 18.6 (42) | shot 0: 26 (58); shot 2: 18 (41); shot 3: 13 (29) | shot 0: 20 (44) declined; shot 2: 20 (46) declined; shot 3: 14 (31) declined | shot 0: 79 (177); shot 2: -; shot 3: - |
| Serie A | explorer/20261229-112502-bed508 | 17.7 (40) | shot 0: 25 (56); shot 8: 24 (54) declined | shot 0: 20 (45) declined; shot 8: 23 (50) declined | shot 0: 91 (203); shot 8: 18 (39) |
| Serie A | explorer/20261229-114835-8b7c64 | 18.6 (42) | shot 0: 26 (58); shot 2: 18 (41); shot 3: 13 (29) | shot 0: 22 (49) declined; shot 2: 21 (47) declined; shot 3: 12 (26) declined | shot 0: 80 (180); shot 2: -; shot 3: - |
