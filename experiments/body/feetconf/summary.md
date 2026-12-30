# Per-picture foot confidence (issue #33)

Question: can one picture and its own shot tell the fit how far to trust a foot, without knowing which shot is a slow replay? Two clips, one kick each, 256 marked foot joints. All errors are against marks made by eye by an AI model (Claude); nobody has checked them independently.

## Verdict

- **Partly, and only as an exploratory result. Offer it as an option; do not make it the default.**
- **The feature was chosen with both clips in view, so every 'learned, jerk' number is optimistic.** Jerk = how much the model's own foot track jumps between neighbouring pictures of its shot. Only its coefficients were learned on the other clip. When one clip's marks alone choose the features (352 sets of up to two), **neither clip picks jerk**: Ronaldo's pick limb length + outside-outline (jerk alone is 15th), Pulisic's pick swing speed + limb length (jerk alone is 292nd).
- **What survives that cleaner choice** ('picked without the test clip' in the tables): Pulisic's ankle at -2, 25 to 3 cm (jerk: 5), and Ronaldo's toe, 21.5 to 13.0 px (jerk: 13.6). **What does not:** the repair of Pulisic at +2 (ankle 15 to 20 cm; jerk: 2).
- **Pulisic -2: the ankle is fixed, the toe is not** (toe 38 to 35 cm). This is one foot at one moment, measured to the hand-marked body, which was fitted to the same marks: agreement with that body, not independent 3D truth. Re-learning jerk from resampled marks gives it 18 times out of 18, but always from the same two kicks, so that shows stability and not confirmation. None of the uniform levels tried (1, 1.5, 2 %) does it, nor the jerk sigma averaged per shot (26 cm).
- **Pulisic -4 is not fixed.** Ankle 16 to 15 cm, toe 43 to 44. Its depth is not observed (below). Even noise set from the true errors leaves the toe 34 cm off.
- **Ronaldo: about as good as the #32 recipe without being told which shots are slow** (toe 13.6 against 12.9 px, default 21.5). It is partly told in disguise: jerk is measured per video frame, and in slow motion the foot moves less per frame (median 0.010 in side_slow, 0.08-0.16 in the real-time shots). And 1 % noise for every foot in every shot does the same (13.5), so this clip does not show that a per-picture confidence is needed.
- **Costs:** Pulisic's toe at -6 gets worse (13 to 25 cm), Ronaldo's ball distance gets worse (6.1 to 3.9 cm; a real boot needs 11-18), and the fit leans more on one shot.
- **Foot speed is not enough.** It does not predict Ronaldo's errors (rank correlation -0.03, 0.14), does so somewhat for Pulisic's toe (0.38, interval 0.16 to 0.56, more than jerk there), and does not fix -2.

## What SAM 3D Body returns

Per person: `person_id`, `bbox`, `focal_length`, `pred_cam_t`, 70 `keypoints_2d`, 70 `keypoints_3d`. **No score or visibility, per joint or per person**, in any of the 303 answers. The 2D joints are the 3D joints put through its own camera (largest difference 0.04 px), so comparing the two says nothing. `include_mhr_params` was off; what it would add is unknown. SAM 3 does give one score per outline (`seg_conf`).

## Which features predict the error

Rank correlation with the 2D error in % of his height (90 % interval, resampling 60 ms runs). n = Ronaldo 72 ankles, 61 toes (side_slow and pitch_level only); Pulisic 65 ankles, 58 toes (kicking leg -10..+6, other leg -20..-4, a few at 0, 24, 30). Jerk does not exist in the first and last picture of a shot: n = 70, 59, 61, 55. In square brackets: the correlation inside single shots, averaged; where it is much smaller, the feature mostly tells shots apart.

| feature | Ronaldo ankle | Ronaldo toe | Pulisic ankle | Pulisic toe |
|---|---|---|---|---|
| jerk of the model's track | 0.46 (0.22, 0.68) [0.38] | 0.49 (0.32, 0.67) [0.43] | 0.40 (0.24, 0.56) [0.42] | 0.31 (0.05, 0.52) [0.28] |
| joint outside his own outline | 0.53 (0.34, 0.71) [0.55] | 0.53 (0.30, 0.68) [0.54] | 0.37 (0.16, 0.54) [0.24] | 0.28 (0.06, 0.48) [0.34] |
| odd shank + foot length for the shot | 0.41 (0.22, 0.56) [0.10] | 0.26 (0.02, 0.51) [0.14] | 0.47 (0.30, 0.62) [0.36] | 0.43 (0.23, 0.58) [0.42] |
| outline's score | -0.59 (-0.70, -0.41) [-0.41] | -0.31 (-0.53, -0.06) [-0.13] | -0.40 (-0.54, -0.26) [-0.28] | -0.29 (-0.47, -0.08) [-0.41] |
| foot speed per video frame | -0.03 (-0.23, 0.21) [-0.10] | 0.14 (-0.07, 0.36) [0.10] | 0.24 (-0.03, 0.46) [0.25] | 0.38 (0.16, 0.56) [0.34] |
| blur streak length | 0.04 (-0.19, 0.27) [-0.06] | 0.30 (0.05, 0.50) [0.26] | -0.01 (-0.17, 0.23) [0.09] | 0.16 (-0.03, 0.36) [0.22] |

The first four agree in sign in all four columns, also inside single shots, though limb length does little inside Ronaldo's. Blur streak is not nothing for toes (Ronaldo's interval is above zero), only for ankles. Gradient direction, distance between the feet, crossing legs and foot length alone show nothing consistent. Distance to another player's outline works for Ronaldo's ankle (-0.50) and not his toe (0.11); **it could not be tested on Pulisic**, where the other players' outlines were not saved. Pulisic's cameras are all 'good', so the verdict is untested there too. About 30 features x 4 columns were looked at: treat single hits as chance.

## Sigma model and calibration

log sigma = a + b log(jerk + 0.005) + c (toe). Fitted with heavy tails, the marks' own noise added, a small penalty, no extrapolation beyond the training range. The first and last picture of a shot have no jerk and get the training clip's average instead (4 of Ronaldo's 133 marks, 7 of Pulisic's 123), so there the confidence is not their own. Expected share within 1 / 2 sigma: 36 / 75 %.

| trained on, tested on | n | within 1 / 2 sigma | rank corr. of sigma and error | mean log-likelihood: jerk | one level for ankles, one for toes | one level for all | features picked on the training clip |
|---|---|---|---|---|---|---|---|
| Ronaldo, Pulisic | 123 | 54 / 80 % | 0.33 | 4.58 | 4.57 | 4.56 | 4.44 |
| Pulisic, Ronaldo | 133 | 29 / 74 % | 0.52 | 7.02 | 6.66 | 6.61 | 6.84 |
| leave one shot out, Ronaldo | 133 | | | 6.92 | 6.40 | 6.31 | |
| leave one shot out, Pulisic | 123 | | | 4.47 | 4.49 | 4.48 | |

(The two middle columns are the honest baselines; an earlier version called the first of them 'one constant'.)

- Good on Ronaldo. **On Pulisic the likelihood is no better than a constant**, and with features picked on Ronaldo it is worse: it orders the errors but does not size them. His marks carry 3-5 % of his height of their own noise, about as much as a typical model error, so they can only grade the big misses.
- It misses confident mistakes. Live at -4 is 41 % off at the ankle and gets sigma 2.5 %, lower than the better side view (3.6 %), because the model is wrong in the same way for several pictures.
- Two features together gain little. Limb length alone was the best learned variant on Ronaldo (12.6 px) and the worst on Pulisic (-4 ankle 48 cm): one clip is not enough to choose a feature.
- In Ronaldo's three real-time shots there are no marks. Against feet projected from the slow shots' body (approximate, and taken from the #32 recipe's two favoured shots; n = 208) the rank correlation is 0.38 with the legs named whichever way fits better, 0.44 as the default fit names them and 0.50 as the model does. Sigma looks two to three times too small in all three (median error 2.5 to 3.5 sigma, expected 1.3).

## The fits

Sigma limited to 1-40 % of his height; 'weak' cameras still count double. Learned = coefficients trained on the OTHER clip. 'Jerk' and 'speed' were chosen as features after seeing both clips (optimistic); for 'picked without the test clip' the features were chosen on the training clip too. The 15 % toe extension, the tails, the penalty and the 1-40 % limits were set once with both clips in view; replacing 15 % by 0 or 30 % changes no jerk entry below by more than 0.4 px or 2 cm.

**Ronaldo** (mean px, held-out side_slow marks; ball = centre to boot line)

| fit | toe | ankle | pitch_level toe / ankle | ball, cm | standing toe, cm | peak ankle / toe, m/s | toes move without side_slow's feet, cm | 2 against 2 shots, toes, cm | left-out error, not feet, % |
|---|---|---|---|---|---|---|---|---|---|
| default | 21.5 | 10.3 | 10.8 / 7.3 | 6.1 | 8.9 | 11.2 / 14.8 | 4.9 (9) | 33 (105) | 2.41 |
| #32 recipe | 12.9 | 4.9 | 8.0 / 6.4 | 3.3 | 6.0 | 12.5 / 16.0 | 10.3 (32) | 33 (106) | 2.43 |
| 1 % for every foot | 13.5 | 5.2 | 7.9 / 6.4 | 2.7 | 6.0 | 12.2 / 16.9 | 6.7 (18) | 32 (103) | 2.40 |
| **learned, jerk** | 13.6 | 4.5 | 8.0 / 6.9 | 3.9 | 5.9 | 11.9 / 15.1 | 8.6 (16) | 28 (85) | 2.41 |
| learned, picked without the test clip | 13.0 | 4.3 | 7.8 / 6.8 | 4.7 | 6.3 | 11.9 / 15.8 | 6.8 (20) | 28 (90) | 2.37 |
| learned, speed | 16.8 | 5.8 | 8.4 / 6.0 | 3.6 | 6.7 | 12.0 / 15.0 | 5.6 (13) | | |
| oracle | 13.1 | 4.1 | 8.2 / 6.4 | 5.5 | 5.7 | 12.2 / 15.8 | 9.0 (16) | 29 (105) | 2.37 |

Brackets: 90th percentile. Jerk against default: toe 7.9 px better (95 % interval 6.1 to 9.5), ankle 5.8 (4.2 to 7.5). Against 1 % for every foot: toe -0.1 (-1.2 to 0.7), ankle 0.8 (0.0 to 2.4). These rest on 13 pictures; the intervals resample 120 ms runs (7 of them) and describe this one motion. The jerk sigma averaged per shot is as good or better here (toe 12.6). Re-learned 18 times: toe 13.3-14.8 px. The rest of the body moves 0.0 cm (median; 90th 1.0), the knees 1.0. The 2-against-2 gain is over all 15 splits; with a slow shot on each side it is 20.1 to 18.8 cm, no real change.

**Pulisic** (kicking foot; px = mean over cameras; cm = distance to the hand-marked body, ankle / toe)

| fit | -6,-4,-2: ankle / toe px | -8,0,+2: ankle / toe px | -6 cm | -4 cm | -2 cm | 0 cm | +2 cm | ball, cm | peak ankle / toe, m/s | foot moves without side's feet, cm |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 14.3 / 24.4 | 8.2 / 11.8 | 6 / 13 | 16 / 43 | 25 / 38 | 6 / 10 | 15 / 29 | 1.7 | 13.7 / 15.4 | 8.7 (25) |
| 1 % for every foot | 14.1 / 28.7 | 9.8 / 12.2 | 6 / 24 | 18 / 46 | 24 / 41 | 4 / 11 | 20 / 31 | 3.1 | 14.2 / 19.2 | 14.2 (28) |
| **learned, jerk** | 7.8 / 26.1 | 4.4 / 9.7 | 6 / 25 | 15 / 44 | 5 / 35 | 7 / 14 | 2 / 14 | 3.4 | 10.2 / 12.9 | 11.2 (32) |
| learned, picked without the test clip | 8.1 / 24.6 | 9.8 / 12.1 | 6 / 25 | 16 / 43 | 3 / 34 | 5 / 12 | 20 / 29 | 2.7 | 11.0 / 15.5 | 18.9 (47) |
| learned, speed | 13.6 / 25.5 | 9.9 / 12.2 | 6 / 12 | 17 / 45 | 23 / 40 | 4 / 11 | 20 / 30 | 2.8 | 14.0 / 18.9 | 7.2 (21) |
| oracle | 5.9 / 20.5 | 4.0 / 7.8 | 5 / 14 | 10 / 34 | 3 / 27 | 5 / 10 | 2 / 11 | 3.2 | 10.1 / 13.3 | 4.6 (11) |

The hand-marked body itself: 3.9 / 4.5 px, ball 5.1 cm, peaks 9.9 / 14.0 m/s. The #32 recipe cannot be applied here. The lower toe while standing stays at -1.3 cm; the rest of the body moves 0.0 cm (90th 0.9). At -8 all fits are within 6 cm. The pixel columns are against the marks themselves, the cm columns against a body fitted to those marks. The jerk fit also repairs +2, where front and side were wrong; the features picked on Ronaldo alone do not, so this may be luck of the choice. They also lean most on one camera (foot moves 19 cm without side's feet), and with the rule of the next section added they fail at -6 (ankle 49 cm).

## Confidence instead of the vote

- **-2:** live and front agree on a wrong ankle, but their sigmas are 4.8 and 4.1 % against 1.3 % for side. The side ankle, rejected by the default, is kept, and the ankle lands on it (2 px in side, 7-10 in the others). Letting the weights decide was enough: a rule that the most confident view is never voted out changed nothing here (7 cm) and made -4 worse (15 to 22 cm).
- **-2 toe:** wrong in all three views (side 11, live 32, front 50 px), and all three get sigma 9-10 %. No weighting can recover it.
- **-4:** every view is off (ankle: side 11, front 37, live 42 px), only side is usable, and one camera gives no depth. With side's foot alone the fit has two answers: toe 42 cm off, or 23 cm off with the toe pointing the other way in depth. Their costs differ by 1.5 (jerk) and 0.7 (default), which is no evidence. The formal ellipsoid (1 sd along its axes: ankle 5.4 / 4.1 / 2.7 cm, toe 7.5 / 5.4 / 4.2) describes one of the two and is far too small: the toe miss is about ten of its standard deviations (10.0 for jerk, 10.6 for the default; a typical miss would be 1.5). An earlier version said six, having divided by the square root of three. Quote the toe at -4 as unknown by about 40 cm in depth.

## Smallest version worth having

One line, fitted on both clips together, so **not tested on anything**: sigma = 0.19 x (jerk + 0.005)^0.8 of his height, x 1.9 for toes, kept within 1-40 %. Jerk = |step to the next picture minus step from the previous one| / his height, steps in px per video frame, legs paired by smallest movement. It depends on the frame interval: without dividing Pulisic's steps by his 2-frame spacing, the -2 ankle still improves (8 cm) but -4 and -6 get worse (ankle 27 and 9 cm, toe 55 and 33). A new clip should be sampled at every video frame, or this must be settled first.

The choice of jerk here is the same after-the-fact choice as above.

If only one uniform change is wanted, 1 % for all feet gives Ronaldo's gain, but does nothing for Pulisic's -2 and makes its -6 toe worse.

## What more marks would buy

- **More clips, not more pictures of these.** The feature choice differs between the two clips. A third and fourth clip with real-time shots would show whether jerk holds.
- **First: Ronaldo's three real-time shots** (75 pictures, none marked). About 30 marked pictures would test sigma where it matters most.
- To halve the intervals above takes about four times the marks: roughly 250-300 per joint, or 140 pictures with both feet, spread over 4-6 clips. This is an estimate from the interval widths. Marks must be better than about 1.5 % of his height; on a 100 px player that means 1.5 px, which blurred boots do not allow, so prefer shots where he is 180 px or taller.

## Caveats

- Two clips, one kick each, neighbouring pictures alike. 'Error over 10 %' happens in only 4 marked feet on Ronaldo and 15 on Pulisic.
- Jerk was picked after seeing all marks of both clips, Ronaldo's 'held-out' half included. No existing mark can undo that; it needs a clip nobody has looked at. An earlier version said that a choice on the training clip alone also gives jerk plus a second feature: that search had only been offered a short list built around jerk.
- The list of about 30 candidate features was itself written with both clips known, so the 'picked without the test clip' rows are cleaner, not clean.
- The hand-marked Pulisic body was fitted to the same marks. Pulisic's left/right labels were settled beforehand by agreement between views, so that step is not free of the other shots. His size in pixels, which scales the features, also uses the triangulated body.
- Marks are the boot tip, the model's point is the big toe. For learning, the toe was pushed out by 15 % of the foot (chosen from the marks of both clips; it hardly matters, see The fits); the tables use the raw distance, as in #32.
- The oracle sets the noise from the same marks it is scored on. Unmarked Ronaldo pictures within 60 ms of a mark in the two slow shots take the average error of the nearest one or two marks; everything else unmarked keeps the default 3 % (times sqrt 3 in the slow shots).

## Files

`features.py` -> `features.json`; `errors.py` (marks); `study.py` (correlations, sigma models); `fits.py` (all fits; a single variant can be redone by name); `mirror.py`, `robust.py` (checks); `compare.py` -> `results.json`; `figures.py` -> `features_vs_error.jpg`, `calibration.jpg`, `fits_compare.jpg`, `overlay.jpg`. Run in this order, without arguments, after `pipeline/ronaldo/feet/`; about 16 minutes. Stored results carry a fingerprint of their inputs and code, and the scripts stop if any of them changed. `robust.py` also checks that the patched fits reproduce the unpatched ones (difference 0.0 cm).
