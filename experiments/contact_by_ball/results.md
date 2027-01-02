# The contact frame from ball and boot, against the model's

Made by `score.py`. Frames count in each view's own pictures. "Typical" is the median. The eval's frames were marked by eye, by an AI. "Right" is within 2 frames of them.

| clip | picked shots | found | uncertain | not found | found: right | the model on those | uncertain: right | the model on those | the model on all | typical frames from the model |
|---|---|---|---|---|---|---|---|---|---|---|
| Serie A | 13 | 10 | 3 | 0 | 9 of 10 | 9 of 10 | 3 of 3 | 3 of 3 | 12 of 13 | 1 |
| Lamine Yamal | 10 | 6 | 3 | 1 | 6 of 6 | 6 of 6 | 0 of 3 | 3 of 3 | 9 of 10 | 0 |
| Bellingham | 11 | 5 | 5 | 1 | 5 of 5 | 4 of 5 | 3 of 5 | 5 of 5 | 9 of 11 | 1 |
| Richarlison | 12 | 6 | 4 | 2 | 4 of 5 | 5 of 5 | 1 of 3 | 2 of 3 | 7 of 9 | 0.5 |
| Pulisic, bicycle kick | 6 | 6 | 0 | 0 | 6 of 6 | 5 of 6 | - | - | 5 of 6 | 2 |
| Pulisic, for Milan | 8 | 6 | 2 | 0 | 6 of 6 | 6 of 6 | 0 of 2 | 0 of 2 | 6 of 8 | 0 |
| Salah, solo goal | 16 | 11 | 3 | 2 | 9 of 11 | 9 of 11 | 2 of 3 | 3 of 3 | 12 of 15 | 0 |
| Sadiki | 11 | 7 | 1 | 3 | 6 of 7 | 7 of 7 | 0 of 1 | 0 of 1 | 7 of 8 | 1 |
| Caicedo, volley | 3 | 3 | 0 | 0 | 1 of 1 | 1 of 1 | - | - | 1 of 1 | 0 |
| Rogers | 2 | 2 | 0 | 0 | 1 of 1 | 1 of 1 | - | - | 1 of 1 | 1 |
| Pulisic, for Milan against Como | 4 | 2 | 2 | 0 | 2 of 2 | 1 of 2 | 0 of 2 | 0 of 2 | 1 of 4 | 4 |
| Pulisic, for Milan, on the break | 4 | 2 | 1 | 1 | 1 of 2 | 1 of 2 | - | - | 1 of 2 | 0.5 |
| **all** | 100 | 66 | 24 | 10 | 56 of 62 | 55 of 62 | 9 of 22 | 16 of 22 | 71 of 88 | 1 |
| **4 clips used for setting limits** | 42 | 27 | 13 | 2 | 26 of 27 | 25 of 27 | 6 of 13 | 11 of 13 | 36 of 42 | 1 |
| **8 clips not used for setting limits** | 58 | 39 | 11 | 8 | 30 of 35 | 30 of 35 | 3 of 9 | 5 of 9 | 35 of 46 | 1 |

The rough frame moved by 0.2 and 0.4 s both ways: the frame stays the same in 57 of 66 found shots. Looked at a second time: the same frame in 22 of 22 found shots, at most 0 apart, with identical detections in 22. Identical detections show that nothing is random, not how the frame would change with others.

## Every picked shot

| clip | shot (page) | model | ball and boot | interval | eval | model off | ball and boot off | verdict | why |
|---|---|---|---|---|---|---|---|---|---|
| Serie A | 1 | 282 | 282 | 281 to 283 | 281 to 283 | 0 | 0 | found | - |
| Serie A | 3 | 1499 | 1497 | 1496 to 1498 | 1496 to 1498 | 1 | 0 | found | - |
| Serie A | 4 | 1792 | 1791 | 1790 to 1792 | 1790 to 1792 | 0 | 0 | found | - |
| Serie A | 5 | 2035 | 2030 | 2028 to 2033 | 2029 to 2037 | 0 | 0 | uncertain | two candidates: also at 2047 |
| Serie A | 6 | 2303 | 2300 | 2297 to 2304 | 2300 to 2302 | 1 | 0 | found | - |
| Serie A | 7 | 2794 | 2793 | 2792 to 2794 | 2792 to 2794 | 0 | 0 | found | - |
| Serie A | 8 | 3149 | 3146 | 3144 to 3147 | 3146 to 3148 | 1 | 0 | uncertain | the ball is hidden just at the change of speed |
| Serie A | 9 | 3604 | 3602 | 3600 to 3603 | 3601 to 3603 | 1 | 0 | found | - |
| Serie A | 10 | 4141 | 4141 | 4140 to 4142 | 4307 to 4313 | -166 | -166 | found | - |
| Serie A | 11 | 4541 | 4540 | 4537 to 4541 | 4540 to 4542 | 0 | 0 | uncertain | the boot is closest 4 pictures from the change of speed |
| Serie A | 12 | 4882 | 4881 | 4880 to 4882 | 4880 to 4882 | 0 | 0 | found | - |
| Serie A | 13 | 5555 | 5554 | 5553 to 5555 | 5554 to 5556 | 0 | 0 | found | - |
| Serie A | 14 | 5948 | 5947 | 5946 to 5949 | 5946 to 5949 | 0 | 0 | found | - |
| Lamine Yamal | 2 | 735 | 729 | 719 to 730 | 733 to 735 | 0 | -4 | uncertain | the ball stays at the boot |
| Lamine Yamal | 4 | 1833 | 1833 | 1830 to 1835 | 1831 to 1833 | 0 | 0 | found | - |
| Lamine Yamal | 5 | 2322 | 2310 | 2309 to 2311 | 2322 to 2324 | 0 | -12 | uncertain | the change of speed is not clear |
| Lamine Yamal | 6 | - | - | - | 2471 to 2475 | - | - | not found | the ball's speed does not change |
| Lamine Yamal | 7 | 3066 | 3066 | 3064 to 3067 | 3066 to 3068 | 0 | 0 | found | - |
| Lamine Yamal | 8 | 3252 | 3252 | 3249 to 3253 | 3251 to 3253 | 0 | 0 | found | - |
| Lamine Yamal | 9 | 3737 | 3745 | 3743 to 3746 | 3736 to 3738 | 0 | 7 | uncertain | two candidates: also at 3737 |
| Lamine Yamal | 10 | 4002 | 4001 | 3999 to 4002 | 3999 to 4001 | 1 | 0 | found | - |
| Lamine Yamal | 11 | 4276 | 4275 | 4274 to 4277 | 4275 to 4277 | 0 | 0 | found | - |
| Lamine Yamal | 12 | 4739 | 4739 | 4738 to 4740 | 4738 to 4740 | 0 | 0 | found | - |
| Bellingham | 2 | 646 | 645 | 638 to 646 | 645 to 647 | 0 | 0 | found | - |
| Bellingham | 3 | 944 | 944 | 943 to 945 | 944 to 946 | 0 | 0 | uncertain | the ball's speed changes 1.6 balls from the nearest boot |
| Bellingham | 4 | 1204 | 1202 | 1201 to 1203 | 1203 to 1205 | 0 | -1 | uncertain | the ball's speed changes 4.3 balls from the nearest boot |
| Bellingham | 5 | 1384 | 1384 | 1383 to 1385 | 1384 to 1386 | 0 | 0 | found | - |
| Bellingham | 6 | - | - | - | 1881 to 1883 | - | - | not found | the ball was not detected near the kicker |
| Bellingham | 7 | 2102 | 2101 | 2100 to 2102 | 2100 to 2102 | 0 | 0 | found | - |
| Bellingham | 8 | 2300 | 2311 | 2310 to 2312 | 2299 to 2301 | 0 | 10 | uncertain | the ball's speed changes 2.7 balls from the nearest boot |
| Bellingham | 9 | 2486 | 2449 | 2448 to 2454 | 2483 to 2485 | 1 | -34 | uncertain | the boot is closest 3 pictures from the change of speed |
| Bellingham | 10 | 2881 | 2875 | 2874 to 2878 | 2875 to 2877 | 4 | 0 | found | - |
| Bellingham | 11 | 3385 | 3384 | 3383 to 3385 | 3384 to 3386 | 0 | 0 | uncertain | the ball's speed changes 4.8 balls from the nearest boot |
| Bellingham | 12 | 3684 | 3683 | 3682 to 3686 | 3682 to 3684 | 0 | 0 | found | - |
| Richarlison | 2 | - | - | - | no kick | - | - | not found | the ball was not detected near the kicker |
| Richarlison | 3 | - | 296 | 294 to 298 | no kick | - | - | uncertain | the change of speed is not clear |
| Richarlison | 4 | 387 | 392 | 391 to 393 | 387 to 389 | 0 | 3 | uncertain | the boot is closest 4 pictures from the change of speed |
| Richarlison | 16 | 1675 | 1683 | 1681 to 1684 | 1674 to 1676 | 0 | 7 | found | - |
| Richarlison | 17 | 1956 | 1956 | 1955 to 1957 | 1956 to 1958 | 0 | 0 | found | - |
| Richarlison | 18 | 2182 | 2182 | 2178 to 2183 | no kick | - | - | found | - |
| Richarlison | 19 | 2339 | 2341 | 2340 to 2345 | 2331 to 2333 | 6 | 8 | uncertain | the ball's speed changes 6.0 balls from the nearest boot |
| Richarlison | 20 | 2487 | 2486 | 2484 to 2487 | 2486 to 2488 | 0 | 0 | found | - |
| Richarlison | 21 | 2618 | 2618 | 2617 to 2619 | 2617 to 2619 | 0 | 0 | uncertain | two candidates: also at 2612 |
| Richarlison | 22 | 2824 | 2824 | 2823 to 2825 | 2823 to 2825 | 0 | 0 | found | - |
| Richarlison | 24 | 3073 | 3072 | 3071 to 3073 | 3071 to 3073 | 0 | 0 | found | - |
| Richarlison | 25 | 3301 | - | - | 3275 to 3293 | 8 | - | not found | the ball's speed does not change |
| Pulisic, bicycle kick | 1 | 275 | 273 | 272 to 274 | 272 to 274 | 1 | 0 | found | - |
| Pulisic, bicycle kick | 8 | 2664 | 2664 | 2663 to 2665 | 2663 to 2665 | 0 | 0 | found | - |
| Pulisic, bicycle kick | 9 | - | 3206 | 3205 to 3207 | 3205 to 3207 | - | 0 | found | - |
| Pulisic, bicycle kick | 10 | 3656 | 3652 | 3651 to 3654 | 3653 to 3655 | 1 | -1 | found | - |
| Pulisic, bicycle kick | 11 | 3914 | 3910 | 3909 to 3913 | 3911 to 3913 | 1 | -1 | found | - |
| Pulisic, bicycle kick | 12 | 4362 | 4362 | 4361 to 4363 | 4360 to 4362 | 0 | 0 | found | - |
| Pulisic, for Milan | 1 | 386 | 386 | 384 to 387 | 385 to 387 | 0 | 0 | found | - |
| Pulisic, for Milan | 6 | 1977 | 1977 | 1976 to 1978 | 1976 to 1978 | 0 | 0 | found | - |
| Pulisic, for Milan | 7 | 2322 | 2358 | 2357 to 2359 | 2303 to 2305 | 17 | 53 | uncertain | 0.7 s from the rough frame |
| Pulisic, for Milan | 8 | 2614 | 2614 | 2612 to 2615 | 2613 to 2615 | 0 | 0 | found | - |
| Pulisic, for Milan | 9 | 3833 | 3833 | 3832 to 3834 | 3833 to 3835 | 0 | 0 | found | - |
| Pulisic, for Milan | 10 | 4480 | 4472 | 4471 to 4475 | 4374 to 4382 | 98 | 90 | uncertain | the change of speed is not clear |
| Pulisic, for Milan | 11 | 5114 | 5114 | 5113 to 5115 | 5114 to 5116 | 0 | 0 | found | - |
| Pulisic, for Milan | 12 | 6488 | 6487 | 6485 to 6488 | 6487 to 6489 | 0 | 0 | found | - |
| Salah, solo goal | 1 | 898 | 830 | 826 to 832 | 898 to 906 | 0 | -68 | uncertain | 1.4 s from the rough frame |
| Salah, solo goal | 2 | 1754 | 1728 | 1726 to 1729 | 1752 to 1754 | 0 | -24 | found | - |
| Salah, solo goal | 3 | 2257 | 2257 | 2255 to 2258 | 2735 to 2741 | -478 | -478 | found | - |
| Salah, solo goal | 4 | 3195 | 3200 | 3199 to 3201 | 3196 to 3200 | -1 | 0 | uncertain | the ball's speed changes 2.3 balls from the nearest boot |
| Salah, solo goal | 5 | 4413 | 4413 | 4412 to 4414 | 4412 to 4414 | 0 | 0 | found | - |
| Salah, solo goal | 6 | - | - | - | 4865 to 4869 | - | - | not found | no boot is near the ball when its speed changes |
| Salah, solo goal | 7 | 5198 | 5198 | 5197 to 5199 | 5197 to 5200 | 0 | 0 | found | - |
| Salah, solo goal | 8 | 5600 | 5600 | 5599 to 5601 | 5599 to 5601 | 0 | 0 | found | - |
| Salah, solo goal | 9 | 6164 | 6162 | 6160 to 6163 | 6162 to 6165 | 0 | 0 | uncertain | the change of speed is not clear |
| Salah, solo goal | 10 | 7150 | 7150 | 7149 to 7151 | 7149 to 7151 | 0 | 0 | found | - |
| Salah, solo goal | 12 | 7883 | 7882 | 7881 to 7884 | 7882 to 7885 | 0 | 0 | found | - |
| Salah, solo goal | 14 | 8733 | 8732 | 8731 to 8735 | 8731 to 8735 | 0 | 0 | found | - |
| Salah, solo goal | 15 | 9376 | 9376 | 9375 to 9377 | 9375 to 9377 | 0 | 0 | found | - |
| Salah, solo goal | 17 | - | - | - | no kick | - | - | not found | the ball was not detected near the kicker |
| Salah, solo goal | 18 | 11841 | 11837 | 11836 to 11839 | 11835 to 11838 | 3 | 0 | found | - |
| Salah, solo goal | 19 | 12895 | 12894 | 12893 to 12895 | 12893 to 12896 | 0 | 0 | found | - |
| Sadiki | 1 | 401 | 401 | 400 to 402 | 399 to 402 | 0 | 0 | found | - |
| Sadiki | 2 | 565 | 564 | 563 to 565 | 564 to 566 | 0 | 0 | found | - |
| Sadiki | 4 | 1058 | 1058 | 1057 to 1059 | 1189 to 1192 | -131 | -131 | uncertain | the boot is closest 4 pictures from the change of speed |
| Sadiki | 5 | 1321 | 1322 | 1321 to 1323 | 1320 to 1322 | 0 | 0 | found | - |
| Sadiki | 6 | 1495 | 1494 | 1493 to 1495 | 1494 to 1496 | 0 | 0 | found | - |
| Sadiki | 8 | 2172 | 2172 | 2171 to 2173 | 2171 to 2173 | 0 | 0 | found | - |
| Sadiki | 10 | 2455 | 2449 | 2448 to 2450 | 2452 to 2454 | 1 | -3 | found | - |
| Sadiki | 11 | - | - | - | no kick | - | - | not found | no box of the kicker |
| Sadiki | 12 | - | - | - | no kick | - | - | not found | no box of the kicker |
| Sadiki | 13 | 2603 | 2601 | 2600 to 2602 | 2600 to 2602 | 1 | 0 | found | - |
| Sadiki | 14 | - | - | - | no kick | - | - | not found | the ball was not detected near the kicker |
| Caicedo, volley | 2 | 251 | 251 | 250 to 252 | 249 to 251 | 0 | 0 | found | - |
| Caicedo, volley | 9 | 1716 | 1716 | 1713 to 1717 | - | - | - | found | - |
| Caicedo, volley | 10 | 2321 | 2317 | 2316 to 2319 | - | - | - | found | - |
| Rogers | 2 | 239 | 238 | 237 to 239 | 237 to 239 | 0 | 0 | found | - |
| Rogers | 10 | 1727 | 1726 | 1725 to 1727 | - | - | - | found | - |
| Pulisic, for Milan against Como | 1 | - | 1078 | 1076 to 1079 | 1136 to 1142 | - | -58 | uncertain | two candidates: also at 1098 |
| Pulisic, for Milan against Como | 7 | 2980 | 2988 | 2987 to 2989 | 2986 to 2990 | -6 | 0 | found | - |
| Pulisic, for Milan against Como | 8 | 3569 | 3606 | 3604 to 3607 | 3558 to 3565 | 4 | 41 | uncertain | two candidates: also at 3593 |
| Pulisic, for Milan against Como | 9 | 4073 | 4073 | 4069 to 4075 | 4067 to 4073 | 0 | 0 | found | - |
| Pulisic, for Milan, on the break | 1 | - | - | - | no kick | - | - | not found | the ball was not detected near the kicker |
| Pulisic, for Milan, on the break | 2 | 831 | 830 | 829 to 831 | 830 to 832 | 0 | 0 | found | - |
| Pulisic, for Milan, on the break | 7 | 3870 | 3870 | 3868 to 3873 | 3570 to 3573 | 297 | 297 | found | - |
| Pulisic, for Milan, on the break | 8 | - | 4215 | 4212 to 4216 | no kick | - | - | uncertain | the boot is closest 3 pictures from the change of speed |
