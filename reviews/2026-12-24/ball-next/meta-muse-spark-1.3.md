## 1. Rank for the 2 days: do A+E, then stop

1. **A first:** only fix that attacks the ~5cm occlusion bias that alone can break your 8cm / 3-view speed gate, in hours with no training.
2. **E second:** free geometry + physics to recover missing contact frames and cue failed views, directly increases chance demo shows a speed.
3. **G third:** after A+E leave the ball: 6/7 already rough-or-better, demo risk is now live tail-latency, cameras, pose.
4. **B - DO NOT DO before demo:** needs scarce supplier clips + hand-check + overnight retrain, and your own test shows retrain noise >= label effect.
5. **C - DO NOT DO before demo:** correct post-demo idea for boot-occlusion / new colours, but needs realistic blur/lighting tuning to avoid synthetic gap.
6. **D - DO NOT DO before demo:** new TrackNet architecture + temporal labels + tuning is a classic 2-day demo-killer.
7. **F - DO NOT DO at all:** wide-shot public small sharp balls are wrong domain for large blurred half-occluded close-ups, likely hurts contact.

Hybrid detector-first also do not ship: saves ~0-3s but made 1/7 worse - added failure mode for no demo gain.

## 2. A: sound, but guard it

Yes in principle: sphere projects to near-circle, cameras are solved, ball diameter 22cm known, so fitting radius-constrained circle to ball outer arc removes the half-mask centroid shift.

What breaks it: motion-blur streak elongates edge along velocity; mask leak onto boot adds straight boot edge and pulls centre to boot; scale is fragile - 1-2px radius error or calibration/depth error = cm centre error; tiny visible arc = ill-conditioned fit.

Cheap check with no ground truth: compare on unoccluded frames where centroid should equal circle-centre as control; then check (a) cross-view triangulation residual at contact drops from 2-6cm, (b) fitted pixel-radius vs expected radius from triangulated depth agrees, (c) centre trajectory is smoother than centroid trajectory, (d) synthetically halve a clean mask and verify recovery to ~1-2cm. Reject fits using boot-coloured edge pixels, high ellipticity, or radius outlier.

## 3. After demo

Most likely: contact-centric data, not architecture. Keep segmentation as teacher but mine its failures: ~15-25 distinct kicks covering boots/lighting/ball designs, human-checked whole-ball circles only within ±2 frames of contact, plus copy-paste half-behind-boot with motion blur and varied designs, plus hard negatives.

Expect to need order ~2-5k crops with ~500-1000 true contact frames, evaluated held-out-clip not held-out-frame. Your 835 images with only 56 near-contact and 33/50 vs 40/50 is simply too thin at the only frames that matter for speed.

## 4. Missing

Foot 3D caused 1 refusal - gate the demo on foot quality; multi-view time-sync error looks like ball disagreement; hosted tail 14s needs timeout/fallback and a pre-processed backup clip; decide demo display policy when speed check fails.


cost: $0.0134
tokens: 958 in, 2863 out