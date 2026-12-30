# Can disagreement give SAM 3D Body a confidence?

**Verdict: it works as a rough filter on this one kick (129 ankles and toes). It does not catch every miss.**

**The idea.** Ask the model again with the picture slightly changed. Where the answers differ, trust the joint less.

**What was run.** All 36 hand-marked Pulisic pictures, each sent four more times (crop moved up-left, down-right, made 15% larger, mirrored).
Three were also sent again unchanged. 147 calls, $2.94.

- The same picture twice gave the same answer, to 0.0 pixels on all 70 joints (3 pictures). There is no random noise to average.
- Moving or enlarging the crop barely matters: a joint moves about 0.3 pixels (he is about 102 pixels tall).
  We also send an outline of him, and fal says the model takes his box from that. Mirroring moves a joint about 1.4 pixels.

*Miss*: off by more than 10% of his height. *Spread*: how far the four changed answers are from their middle.

## Which number warns of a miss?
Each cell is for ankles / big toes (69 / 60 joints; 10 / 11 misses).
"Worst, best third" is the share of misses among the third the number trusts least, then most.

| warning number (extra calls) | rank correlation with error | worst, best third | misses left after dropping 30% |
|---|---|---|---|
| spread of 4 answers (4) | 0.54 / 0.51 | 35, 0% / 35, 5% | 2 / 4 |
| spread of 3 crops only (3) | 0.43 / 0.43 | 35, 4% / 35, 10% | 2 / 4 |
| mirrored answer's distance (1) * | 0.54 / 0.51 | 35, 4% / 35, 0% | 2 / 4 |
| left/right flip on mirroring (1) | only 1 flip in 129 | - | - |
| other camera angles disagree (0) | 0.22 / 0.08 | 26, 4% / 30, 15% | 4 / 5 |
| distance to ViTPose-huge (0) | 0.60 / no toes | 35, 0% / - | 2 / - |
| ViTPose-huge's own confidence (0) | 0.36 / no toes | 26, 4% / - | 5 / - |
| spread of 4 + ViTPose distance ** | 0.66 / no toes | 35, 0% / - | 2 / - |

\* Added after seeing the results. \*\* The best pair, picked on the same data, so it flatters.

- Likely range (90%) for the spread of 4: 0.35 to 0.69 for ankles, 0.33 to 0.65 for toes.
- Spread against ViTPose distance on ankles: 0.54 against 0.60. That gap could easily be chance.
- Knees (16) and wrists (15) have no misses, so nothing can be said about warnings there.

## Would filtering give cleaner labels?
Yes. Keeping the 70% of ankles and toes with the lowest spread:

| | all 129 | kept 90 |
|---|---|---|
| typical (median) error, % of height | 3.2 | 2.4 |
| 9 in 10 are closer than | 16.4 | 6.0 (likely 4.7 to 12.3) |
| misses | 21 | 5 |

The price is 39 labels, 23 of which were fine. Dropping 39 at random would remove about 6 misses, not 16.

**The middle of the four answers is not more accurate than the single answer** (median 3.14 against 3.15; 22 misses against 21).

## Limits
- One kick, one player, one person's marks. Joints in one picture are not independent.
- The cut-off is tiny, about a quarter of a pixel. It will not carry over as a number; rank and drop a share instead.
- Some misses are confident: all answers agree and are wrong.
- Scoring follows `experiments/body/heels/measure.py`, which fixes left/right names using the other cameras and two slips in the marks.
  Without both fixes it is weaker: ankles 0.47, toes 0.40; filtering leaves 5 of 14 ankle misses and 6 of 14 toe misses.
- The crop changes may be too gentle. Changing the player outline as well was not tried.

Run: `KICK3D_KEYHELPER=http://127.0.0.1:8798 .venv/bin/python -B experiments/body/sam3d_confidence/run.py` (root `.venv`; skips what is already answered),
then `pipeline/workflow/.venv/bin/python -B experiments/body/sam3d_confidence/score.py`. Picture: `spread.jpg`. All numbers: `results.json`.
