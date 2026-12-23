# Plan, written before any result was computed (2026-12-23)

Known beforehand, from `handmarks/score/summary.md`: RF-DETR's ankles miss by more than 10% of height in 30 to 34 of 69 cases, most of them near contact.
Nobody had yet compared its covariance, or its confidence, with the hand marks.

## Input
- Clip: Pulisic. 31 moments (-30..+30 frames, every 2nd) x 3 angles = 93 pictures.
- Same crop rule, 3x enlargement and pick rule as `handmarks/score/rf_run.py`: run upright and turned 90 degrees; keep detections whose keypoint extent overlaps the player's box (IoU >= 0.3); take the best score; of the two runs take the higher score. "Upright only" is a side result.
- The library stores the covariance *per unit box area*. Its own docstring says to multiply by box area / image area to get pixels. We do that. The unscaled number is reported in B only.
- Left/right names: the project's own rule (`harness.name_sides`), once, before anything else, the same for every method. Confidence and covariance travel with the joint. Raw model names are a side result.
- Truth: blind hand marks with status "placed". They exist for ankles and toes only, and RF-DETR has no toes. So **the only joints with real truth are the ankles: 69 cases in 36 pictures.** The brief's "all joints" cannot be tested against hand marks.
- Stand-in for the other joints: the older v1 body projected into each picture (12 joints, 93 pictures). It is a model, not truth. It supports; it never decides a verdict.
- Two suspect pictures (live -12, side -14): scored as placed, and with left and right marks exchanged. A verdict must hold both ways, otherwise it is "cannot tell".
- Error in % of height (H_px). Near contact = within 6 frames. Run-up = earlier than -6. After = later than +6.
- Intervals: 95%, 2000 bootstrap draws over *moments*, not pictures (pictures of one moment share the 3D point; this is stricter). Seed 20261223.

## A. Sorting good from bad
Spread = square root of the larger eigenvalue, % of height. Bad = error over 10%.
Spearman correlation with error; area under the ROC curve (AUC; 0.5 = coin toss, 1 = perfect); drop the worst-ranked quarter: bad removed, good lost.
- **Helps:** AUC(spread) - AUC(confidence) has its interval above 0, and AUC(spread) >= 0.70.
- **Does not help:** the top of that interval is below +0.05.
- **Cannot tell:** anything else.

## B. Honest size
Share of marks inside 1 sigma (should be 39.3%) and 2 sigma (86.5%). Factor on sigma that makes the median right: sqrt(median(d2)/1.386), d2 = squared Mahalanobis distance. Per phase. Side check: 2% of height added for the hand mark's own error.
- **Honest:** factor between 0.8 and 1.25. Above: over-confident. Below: under-confident.

## C. 3D
Least squares on reprojection error per ankle and moment, from all angles with a detection:
1. equal; 2. confidence (variance = 1/confidence, the library's own convention); 3. covariance (full 2x2);
4. **changed from the brief:** one global factor cannot change a least-squares answer, because it multiplies every term alike. Instead: variance = a x covariance + b, with a and b fitted (Student-t, 3 degrees of freedom) on the marks of all *other moments*.
Score: distance from the reprojected point to every hand mark of that ankle and moment. The marks never enter the triangulation. Second score: the scored angle left out.
Room: the best any choice of angles could do, picked with the answer known (every pair and the triple).
Baseline "no information": covariances shuffled among ankle cases, 200 times.
- Compared: median and 90th percentile of the miss, covariance (3) minus equal (1), and covariance (3) minus confidence (2).
- **Helps:** against both, the interval of the median or of the 90th percentile is below 0 and the gain is at least 1 point of height; and neither measure is worse with an interval above 0.
- **Does not help:** all four intervals exclude a gain of 1 point or more.
- **Cannot tell:** anything else.
- Method 4 is judged by the same rule, reported as secondary.

## D. Filtering
Threshold = the worst quarter of all ankle detections in the 93 pictures (no truth used). Drop those, never going below two angles (keep the two best). Then equal weights. By spread, by confidence, and no filter. Same verdict rule as C: spread filter against no filter and against confidence filter.

## Side line
SAM 3D Body's 2D ankles, equal weights, same scoring.

## Change 1, made after running the detector and before any error, sorting or 3D number was computed
Looking at the picks showed that the inherited rule (box overlap) had taken the defender, or a skeleton mixing both players, in 8 unmarked live pictures (-6, -4, +10, +14, +16, +20, +22, +26).
A pick must now also have at least 3 of its 4 torso joints on the kicker's own outline (SAM 3 mask, grown 4 px). It changed 7 picks, none of them in a hand-marked picture. +16 passes the rule and was kept.

## Addition 2, made AFTER seeing the results: exploratory, cannot change a verdict
Many of the largest misses turned out to be left and right exchanged. So the same tests A to D are repeated with the leg and arm names of each picture taken from the older v1 body
(of the two ways to name a chain, the one nearer to it over the whole chain). No hand mark is used for this. It asks: if the naming were solved, would the covariance help? Same rules, same thresholds.

## Addition 3, after the outside review: exploratory, cannot change a verdict
- 1/confidence hardly changes any weight when most confidences are near 99%. So a stronger use of today's number is also tried: variance = (1 - confidence) / confidence. Tried once, not tuned. Also the covariance with its shape removed (size only).
- Neighbouring moments are alike. The covariance intervals are repeated with blocks of 12 frames redrawn instead of single moments.
