# Whole-body ViTPose on the feet (2026-12-23)

**Verdict: better than SAM 3D Body on a typical toe, if the picture is also tried upside down and the surer answer kept.**
**Fewer clear misses or better near contact: cannot tell. Upright only: cannot tell.** One kick, 36 pictures, 60 marked toes.

The model is ViTPose++ huge with its 133-point head: big toe, small toe and heel on each foot. Download: `sources.md`. Picture: `feet.jpg`.
Error is % of Pulisic's height, shown as median / number of clear misses (over 10%). "Toe" in the hand marks is the tip of the boot;
both models are scored with their **big toe**. "Surer" keeps the upright or turned 180 answer by the model's own confidence, not by the marks.

| toes | n | SAM 3D Body | whole-body, upright | whole-body, tipped pictures turned | whole-body, surer |
|---|---|---|---|---|---|
| all | 60 | 4.4 / 11 | 3.9 / 13 | 3.0 / 12 | **2.4 / 8** |
| within 6 frames of contact | 12 | 5.0 / 3 | 5.4 / 4 | 8.6 / 6 | 4.5 / 4 |
| the rest | 48 | 4.1 / 8 | 3.4 / 9 | 2.2 / 6 | 2.2 / 4 |
| kicking foot | 30 | 4.3 / 5 | 4.8 / 6 | 3.0 / 6 | 2.8 / 3 |
| kicking foot, near contact | 4 | 5.0 / 0 | 5.4 / 1 | 23.9 / 4 | 10.1 / 2 |
| left/right swapped (of 50) | | 3 | 6 | 7 | 3 |
| misses left with best left/right naming | 60 | 9 | 10 | 6 | 6 |

| ankles (all 69) | SAM 3D Body | 17-point ViTPose+ huge | whole-body |
|---|---|---|---|
| upright | 2.2 / 10 | 1.5 / 8 | 2.5 / 8 |
| surer | | 1.5 / 4 | 2.6 / 4 |

- **Surer against SAM 3D Body, all toes:** the median is 1.0 to 2.6 points lower (90% range). The difference in share of misses is -16 to +5 points, so it may be none.
- **Small toe or big toe?** Much the same (surer: 2.9 / 7). "Nearer of the two" gives 2.1 / 6 (SAM 3.3 / 9), but it uses the mark to choose, so it flatters both.
- **For ankles, keep the 17-point model.** The whole-body head is about 1 point worse (upright, 90% range 0.7 to 1.5).
- **Confidence does warn of toe misses.** Surer: under 0.5, 5 of 8 big toes are misses; above it, 3 of 52. Upright, a miss is the less
  confident of a miss and a hit 85% of the time; under 0.5, 7 of 13 are misses; above, 6 of 47. It is a poor warning for ankles (68%).
- **Heels: not scored.** Nobody marked one. The two models' heels are a median 3.0% apart (upright, n = 72), which is not accuracy.
- **Speed:** 0.08 s per player crop on this Mac (GPU, `mps`); the surer rule needs two runs on tipped pictures. The 17-point run took 0.05 s.

## Limits
- One kick, one player, one person's marks. Pictures of the same moment are alike, so the real sample is smaller than 60.
- "Surer" was added after the upright and turned results were seen. It is a rule `pipeline/vitpose/score.py` already had, but check it on a new kick.
- SAM 3D Body got one try per picture; the surer rule gets two. Turned SAM 3D Body was not tested.
- Two pictures where the marker seems to have swapped left and right are fixed, as in `experiments/body/heels/`. Unfixed, toes are: SAM 4.6 / 14, upright 4.0 / 16, surer 2.5 / 11.
- SAM 3D Body uses the three-view left/right naming of `experiments/body/heels/` (same toe numbers with its own naming).
- Upright ViTPose runs have no flip test, as in `pipeline/vitpose/`.

From the project folder: `pipeline/workflow/.venv/bin/python pipeline/vitpose_wholebody/run.py`, then the same with `score.py`. Nothing was installed.
