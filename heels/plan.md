# Plan: are SAM 3D Body's heel and toe points good enough to be labels?

Written 2026-12-23 before any heel number was computed. Seen beforehand: file formats, joint names, earlier studies in this project
(ankle and toe errors against hand marks, `handmarks/score/summary.md`; the three angles' sideways disagreement, `bodyfit/floor/summary.md`).
Any later change is listed at the bottom.

## Points
From the answer's own `keypoint_names`: left/right `ankle` (13, 14), `big-toe-tip` (15, 18), `small-toe-tip` (16, 19), `heel` (17, 20).
Left/right of a leg: Pulisic, the project's rule (`name_sides` in `bodyfit/harness/harness.py`); Ronaldo, whichever naming of the leg lies nearer
to the fitted body `ronaldo/auto/fit/body.json`. The heel takes its leg's name and never helps to choose it. Check: Pulisic names decided from hips and knees only.
Unit: % of his height in the picture. Pulisic 1.28 m head centre to ankles (the harness's H). Ronaldo 1.87 m standing height (`tri_fit.py`'s H).
The two clips' percentages therefore use different rulers; a common cm figure is given too.

## Tests
- **A, what the point is.** 3D joints of each single answer: heel-ankle, heel-big toe, angle at the ankle, heel's place in a foot frame (forward = heel to
  middle of the toe tips; up = normal of heel and two toe tips, towards the ankle). Median, spread (5th-95th percentile), difference between angles at one moment, change
  between neighbouring moments. The body model has a rigid foot, so constancy is expected by construction and is NOT evidence of accuracy.
  Pulisic also has the model's surface mesh: distance from the heel point to the surface, and to the rearmost and lowest part of the foot.
- **B, the main test.** Two angles place the point in 3D (least squares on pixels, no outlier removal), and predict the third. All three choices, 31 moments, two feet.
  Miss as median and 90th percentile. Ankle = yardstick. Also: the same miss after taking away the ankle's miss (heel relative to ankle), and the
  miss divided by the geometry's magnification (expected miss when every picture has the same independent error), because live and side are only 30 degrees apart.
  Intervals: bootstrap over runs of 3 neighbouring moments, 2000 draws, fixed seed.
- **C, truth.** Pulisic hand marks (ankle, toe; status placed). SAM's 2D miss in the marked picture against B's miss for the same point and picture:
  Spearman rank correlation, ratio of medians, median of ratios. Toe mark = boot tip, SAM's = big toe tip. Main version exchanges left and right in the two
  suspect pictures (live -12, side -14); as-marked given beside it. Heel error = B's heel miss x the ratios seen on ankle and toe: labelled INFERRED.
- **D, blur.** Main rule: sharpness = variance of the Laplacian / variance of brightness, in a square of side 30% of his height, centred between ankle and toe of the
  smooth fitted body (not of the single answer being judged), in the crop SAM saw. Split at the median of each angle: "sharper half", "blurrier half".
  Second rule: how far the fitted body's foot moves in the picture per video frame; fast = more than 5% of height. Third: within 6 frames of contact.
  The blur label is that of the predicted (held-out) picture.
- **E, outline.** SAM 3 outlines are on disk, but they were GIVEN to SAM 3D Body as input, so this is a check of consistency, not independent. Share of points inside; distance to the edge;
  how much outline is left beyond the heel in the toe-to-heel direction.
- **F, Ronaldo.** Moments = the live shot's frames. Other shots interpolated in 2D between their two pictures around that instant (gap at most 45 ms); failed cameras left out.
  Each shot is predicted from all the others (at least two). Marks there were made by AI models, so they are not used as truth; the side/pitch-level ones are reported as "AI marks" only.
- **G.** Marks needed: simulate with the shape of SAM's real miss distribution on hand marks, scaled to a median of 5 or 10%. 12 pictures by a fixed rule, then looked at for visibility.

## Verdict rules (each clip, each side of the blur split)
There is no heel truth, so the best possible result is "passes the agreement test", never "proven accurate".
- **Good enough to try as labels:** heel median miss no worse than the ankle's (ratio of medians at most 1.1 and upper end of its 90% interval at most 1.5) AND 90th percentile at most 10%.
  10% of 1.28 m is 13 cm, about half a boot and roughly the whole heel-to-ankle distance: a label further off is on another part of the foot. It is also this project's line for a large miss.
- **Not good enough:** heel 90th percentile above 15%, or median more than 1.5 times the ankle's with the interval's lower end above 1.1.
- **Cannot tell:** anything else, or fewer than 8 moments.
The same rules are applied to both toes. The verdict for the question as a whole is the worst of the four Pulisic/Ronaldo x sharp/blurred cells;
the 90th percentile rule is also shown with the magnification taken out, and it is said if that changes a verdict.

## Changes made after the first run (rules and thresholds above are unchanged)
1. Looking at crops ordered by sharpness (without looking at misses) showed the main blur rule is weak: shirts, crowd and boards inside the square also count as detail,
   mostly in Ronaldo. Added a stricter comparison: "sharper AND slow" against "blurrier AND fast". The main rule stays the main rule.
2. Foot speed in Ronaldo used a failed camera for the last frame of a shot. Now only cameras that did not fail.
3. The plan guessed that 10% of height is about the heel-to-ankle distance. It is not: the model's heel is 5.5 cm (4.3%) from its ankle. The 10% line is therefore generous. Kept as fixed.
4. The rule did not foresee that the ankle, the yardstick, could also fail the 90th percentile line. It does. The README says so next to the verdict.
