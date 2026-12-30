# 4ow3pfN9g88: kick labels by eye

Shots and boundaries are copied unchanged from `pipeline/step1/testset/4ow3pfN9g88.json`. Kick fields are new. Frames count from 0, read in order.
13 of 16 shots show the strike. Shots 1, 14 (celebrations) and 15 (graphic) do not.

| Shot | Contact | +/- | Old | Mine minus old | Angle | Foot visible | Kicker px |
|---|---|---|---|---|---|---|---|
| 0 | 282 | 1 | 292 | -10 | live high side, wide | True | 77 |
| 2 | 1497 | 1 | 1508 | -11 | high side, wide | True | 98 |
| 3 | 1791 | 1 | 1808 | -17 | high behind the goal | True | 82 |
| 4 | 2029 | 1 | 2048 | -19 | low, from behind the goalkeeper | True | 590 |
| 5 | 2301 | 1 | 2316 | -15 | low side, close, from behind the kicker | True | 705 |
| 6 | 2793 | 1 | 2807 | -14 | high behind the goal | True | 82 |
| 7 | 3147 | 1 | 3166 | -19 | ground-level side, close | False | 810 |
| 8 | 3602 | 1 | 3615 | -13 | high side, wide | True | 95 |
| 9 | 4310 | 1 | none | none | very wide, high side | True | 42 |
| 10 | 4541 | 1 | 4584 | -43 | high, close, from behind the defender | True | 640 |
| 11 | 4881 | 1 | 4898 | -17 | ground-level side, wide | True | 226 |
| 12 | 5555 | 0 | 5572 | -17 | high side, close | True | 508 |
| 13 | 5947 | 2 | 5992 | -45 | low, from beside the goal | False | 370 |

**The old contact frames are late in all 12 shots that had one, by 10 to 45 frames.** That is outside their stated +/-6. In the eight old frames I opened (shots 0, 2, 4, 7, 10-13) the ball has already gone. The frame numbering is not the cause: the two cuts I checked (1613, 5681) land where the file says.

Method: one agent looked at every-frame strips cropped on the kicker, then at a second, tighter strip. Contacts were fixed before the old values were opened. The second look was by the same agent, so it is not independent. No detector or other model was used.
**Trusted least.**
- Shot 13: kicking foot hidden behind the standing leg; contact inferred from ball blur. Shot 7: foot hidden by a team-mate; also inferred.
- Shot 4: first read as 2036, corrected to 2029 after following the ball's path; the final frame was then checked on two strips. Shot 5: the foot covers the ball for several frames.
- Names of pitch lines in shots 4, 5, 10, 12 and 13 are partly guesses (see `markings_note`).
`sheets/` holds match footage. Never add it to git. `write_truth.py` rebuilds the JSON.
