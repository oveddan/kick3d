# Audit of the cut benchmark

Every disagreement of `ours` and `transnetv2` with the labels was checked by looking at the frames, decoded in order without seeking.
Each verdict has a strip, `miss_*.jpg` or `false_*.jpg`, named by video and frame (git-ignored; rebuild commands at the end).

## Result
- **None of the 33 labels examined (of 122) is wrong about whether a transition exists.** Neither detector was right against a label in any of its disagreements. The other 89 labels were not looked at.
- **The scores do not change:** `ours` F1 0.927, `transnetv2` F1 0.975.
- **`transnetv2` is ahead on these eight videos, but the gap is driven by one video and the 95% range for it just includes zero** (-0.005 to +0.105, resampling videos). 12 of the 18 errors of `ours` are in 6VGnwUTpIVg. Without it: 0.970 against 0.990, i.e. 6 errors against 2.

| detector | disagreements | label right | detector right | convention | ambiguous |
|---|---|---|---|---|---|
| ours | 18 (8 missed, 10 false) | 16 | 0 | 2 | 0 |
| transnetv2 | 6 (5 missed, 1 false) | 6 | 0 | 0 | 0 |

One miss (6VGnwUTpIVg 787-790) is shared, so there are 23 distinct cases.

## Every disagreement

"Peak" is the highest TransNetV2 score at that spot; its threshold is 0.5.

| video | frames | detector, error | verdict | evidence |
|---|---|---|---|---|
| 6VGnwUTpIVg | 0-33 | ours, missed | convention | Black until about 6, then brightens to full by about 34. A real fade, but at the start of the file it separates no two shots. |
| 6VGnwUTpIVg | 787-790 | both, missed | label right | 786 is the wide goal view, 787-790 show both pictures mixed, 791 is players running. Peak 0.42. |
| 6VGnwUTpIVg | 989-992 | ours, missed | label right | 988 is a group from behind, 989-992 mixed, 993 is a close hug with shirt 8. |
| 6VGnwUTpIVg | 2567-2569 | transnetv2, missed | label right | 2566 is the keeper on the ground, 2567-2568 clearly mixed, 2570 is Messi dribbling. Peak 0.46. |
| 6VGnwUTpIVg | 3458-3459 | transnetv2, missed | label right | 3457 is the referee by the net, 3458-3459 mixed, 3460 is Messi and shirt 4. Peak 0.49. |
| 6VGnwUTpIVg | 3637-3640 | ours, missed | label right | 3635 is the referee, 3637-3640 mixed, 3641 is Messi facing shirt 16. The mix already starts faintly in 3636. |
| 6VGnwUTpIVg | 3944-3947 | ours, missed | label right | 3943 is a hug, 3944-3947 mixed, 3948 is Messi with raised hands. |
| 6VGnwUTpIVg | 2146 | ours, false | label right | Same legs and ball in 2145 and 2146; fast pan past a red LED board. |
| 6VGnwUTpIVg | 2158 | ours, false | label right | Same runner and ball in 2157-2159; the LED board flickers from solid to striped. |
| 6VGnwUTpIVg | 2189 | ours, false | label right | Same three players in 2188 and 2189; the board turns plain red during a pan. |
| 6VGnwUTpIVg | 2197 | ours, false | label right | The same three players slide right from 2196 to 2198; whip pan. |
| 6VGnwUTpIVg | 2788 | ours, false | label right | Only the LED board dims, for the single frame 2788; player and ball continue. |
| 6VGnwUTpIVg | 2864 | ours, false | label right | Same defender and ball in 2863-2865; the LED board dims. |
| 6VGnwUTpIVg | 2897 | ours, false | label right | Same shirts 4 and 10 in 2896-2898; the LED board dims for two frames. |
| 6VGnwUTpIVg | 3230 | transnetv2, false | label right | Same shirt 4 and ball in 3227-3232; the LED board dims. Score 0.57. |
| 4ow3pfN9g88 | 6771-6794 | transnetv2, missed | label right | 6769 is a hug, from 6771 a blue graphic closes in on it, 6795 is the end card. Peak 0.36. |
| Nt8198a0acA | 506 | transnetv2, missed | label right | 505 is the wide goal view, 506 is Ronaldo close up. A plain hard cut. Peak 0.39. |
| PfofPAS4M2I | 1075 | ours, missed | label right | 1074 and 1075 are different cameras on the same end of the pitch. |
| PfofPAS4M2I | 1432 | ours, missed | label right | 1431 and 1432 are different cameras on the same end of the pitch. |
| nQh0yHggxbQ | 5945 | ours, missed | label right | 5944 is the wide view, 5945 is the referee and two players close up, both mostly grass. |
| PfofPAS4M2I | 3399 | ours, false | label right | Same player, same pose in 3391-3406; the grass behind him darkens during the pan. |
| Y1YgnpYyQfc | 452 | ours, false | label right | Same two players in 451 and 452; fast pan while a red shirt crosses the lens. |
| pulisic-bicycle-kick | 1846 | ours, false | convention | Inside the 1842-1889 crest graphic. `ours` found both edges, 1846 and 1884; the label is one span. The older project reference used two cuts. |

## Checks where nobody disagreed

**15 random labelled transitions that all four detectors found** (of 74, seed 20261221): all 15 correct, on the exact frame.
4ow3pfN9g88 3031, 4424, 4667; nQh0yHggxbQ 1782, 7156-7182; PfofPAS4M2I 1875, 2704, 3033; Nt8198a0acA 1228, 3515;
yfbTTmvIGG0 1048, 3521, 4143; Y1YgnpYyQfc 81, 1172.
For the 14 hard cuts, the largest frame-to-frame change in the strip is on the labelled frame. The sting was viewed at every third frame; its start is
a full black frame at 7156. No dissolves can appear in this sample, because `pyscenedetect_adaptive` found none.

**15 random stretches of 100+ frames with no label and no detection** (of 106; 4,903 of 34,347 frames): all 15 are one continuous shot.
nQh0yHggxbQ 1083-1781, 2074-2413, 5313-5944; Y1YgnpYyQfc 308-441, 1700-1833; 4ow3pfN9g88 1257-1612, 4425-4666;
pulisic-bicycle-kick 777-879, 1891-2796, 3798-4055; PfofPAS4M2I 3440-3686; Nt8198a0acA 2365-2570; 6VGnwUTpIVg 1073-1269, 2302-2566, 2570-2753.
Viewed at every 4th to 19th frame. The change between every pair of neighbouring frames was also measured: none stands out from its neighbours as a cut would.
Two spots were viewed at every frame: nQh0yHggxbQ 5388-5417 is a fast zoom out, pulisic-bicycle-kick 772-783 a pan.

**Added to the sample:** the unsure labels not covered above (6VGnwUTpIVg 2031-2033, 2287-2301, 4229-4268; nQh0yHggxbQ 2060-2073;
PfofPAS4M2I 2503-2513) and the black frame nQh0yHggxbQ 3217. All are real.

**What this supports.** 33 of the 122 labels were looked at and none was false. Three spans start one frame late, inside the README's stated +/-2.
Zero errors in 15 still allows an error rate of up to about 18% (95% bound) in each random sample, so the samples alone are weak evidence.
A transition missed by the labeller and by all four detectors would show only if it fell in the sampled stretches; elsewhere it stays invisible.
The auditor is also a model looking at small pictures, and may share the labeller's blind spots.

## Labels I would change
In `corrections.json`; the originals are untouched. None changes a match.
- 6VGnwUTpIVg 2287-2301 to 2286-2301: the next shot's touchline is faintly visible in 2286.
- 6VGnwUTpIVg 3637-3640 to 3636-3640: the next shot's striped shirt shows on the referee's shorts in 3636.
- PfofPAS4M2I 2503-2513 to 2502-2513: the next shot's dark post is faintly visible in 2502.

Three convention choices are listed separately, because they are not errors: make the fades at the two ends of 6VGnwUTpIVg optional,
and accept a second detection inside the Pulisic logo sting.

## Recomputed scores

| truth | detector | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| audited (same as original) | ours | 0.919 | 0.934 | 0.927 | 114 | 10 | 8 |
| | transnetv2 | 0.992 | 0.959 | 0.975 | 117 | 1 | 5 |
| audited + the three convention choices | ours | 0.926 | 0.942 | 0.934 | 113 | 9 | 7 |
| | transnetv2 | 0.991 | 0.958 | 0.975 | 115 | 1 | 5 |
| audited, without 6VGnwUTpIVg | ours | 0.970 | 0.970 | 0.970 | 97 | 3 | 3 |
| | transnetv2 | 1.000 | 0.980 | 0.990 | 98 | 0 | 2 |

**Does the ranking survive the audit?** `transnetv2` stays ahead under every variant above and at every matching tolerance from 0 to 4 frames.
That does not show it would be ahead on other videos.
Eight videos is a small set. Resampling the videos puts `transnetv2` ahead in 95% of draws, with a 95% range for the F1 gap of -0.005 to +0.105.
On single videos, `transnetv2` has fewer errors on five, `ours` on two (4ow3pfN9g88 and Nt8198a0acA, one error each), and they tie on one.

## What each detector gets wrong

**ours** (18 errors). Measured from its own fingerprints:
- LED ad boards and fast pans, 8 false cuts. When a board or a blurred background fills much of the frame, both the colour and the brightness test pass. Seven are in 6VGnwUTpIVg.
- Short dissolves of about 4 frames, 4 missed, all in 6VGnwUTpIVg. Too gradual for the hard-cut test, and they also fail the dissolve test: the colour check for 989, 3637 and 3944, the blend check for 787 (and 989).
- Cuts between two similar grass views, 3 missed. The colour histogram barely changes: 0.64, 0.98 and 0.76 of its threshold.
- A pan over changing light, 1 false dissolve (3399).
- The slow fade from black, 1 missed; the logo sting counted twice, 1 false.

**transnetv2** (6 errors):
- Short dissolves in 6VGnwUTpIVg, 3 missed.
- The graphic wipe into the end card, 1 missed. It finds the similar one in nQh0yHggxbQ, which starts with a jump to black.
- One plain hard cut, Nt8198a0acA 506, 1 missed. This is the one that matters most: a wide-to-close-up cut right after the goal.
- An LED board dimming, 1 false.
- No false alarms from pans. It finds both fades to and from black.

**The TransNetV2 misses are near misses.** All five have a peak between 0.36 and 0.49. At a threshold of 0.35 it finds all 122 labels with 3 false alarms (F1 0.988).
That threshold was picked on this test set, so it needs checking on other videos before it is used.

## Rebuild
```
python3 pipeline/step1/audit/make_plan.py
uv run -q --with opencv-python-headless --with numpy python pipeline/step1/audit/make_strips.py
uv run -q --with numpy python pipeline/step1/audit/rescore.py
```
`plan.json` lists the frames of every strip, `measures.json` the frame-to-frame change, `rescored.json` all scores, the tolerance and threshold sweeps and the resampling.
