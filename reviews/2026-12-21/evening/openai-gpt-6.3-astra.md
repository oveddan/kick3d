## 1. Build an independent measurement benchmark

**Spend the next sprint establishing where the reconstruction is wrong, not automating more of it.** Hand-label ankles, heels and toes in every usable view within ±250 ms of contact across 10–20 diverse kicks. Use two independent annotators, record visibility and uncertainty, and keep these labels out of the fit.

Stop improving cut detection, tuning ±1-frame offsets without new evidence, and treating silhouette agreement or plausible gravity as evidence of joint accuracy.

## 2. Fix the kicking foot

Try these in order:

1. **Blur-aware observation weighting.** Measure directional blur, occlusion and temporal inconsistency per joint per view. Allow observations to be missing. Robust loss cannot rescue two cameras making the same mistake.
2. **A dedicated 2D foot detector**, trained on enlarged crops including blurred, inverted and occluded examples. Compare it against the existing detector on the independent benchmark.
3. **Soft ball-contact constraint.** Fit independently observed ball trajectories and constrain the boot surface to approach the ball at an uncertain contact time. Do not force the toe to the ball centre.
4. Seek genuinely higher-frame-rate, short-exposure footage. Slow-motion playback alone adds no information.

Use anatomical limits, but avoid stronger smoothness around impact. It may suppress the velocity peak you want to measure.

## 3. Fine-tuning

Yes, as **filtered pseudo-labelling**, not ground truth. Generate each view's labels from a fit excluding that view. Reject poorly conditioned triangulations, unstable leave-one-out estimates and unresolved occlusions. Audit accepted labels manually; filtering may systematically discard the difficult poses you want to learn.

Split by event, never frame or replay. Evaluate on independent human annotations. Without them, held-out-view consistency measures agreement, not accuracy.

## 4. Cameras

Use both: learned pitch landmarks and lines for absolute calibration, optical flow for short gaps, and joint temporal optimisation to limit drift.

There is no universal pixel threshold. Approximately, depth uncertainty scales as \(Z^2\sigma_d/(fB)\) for rectified stereo. Propagate camera and joint uncertainty through your actual viewing geometry. A 1–3 px pitch-line residual does not establish centimetre accuracy above the pitch.

## 5. Evidence and platform limits

The strongest demonstration is a controlled kick recorded simultaneously by broadcast-style cameras and an independent calibrated high-speed reference system. Report contact-window errors, 95th percentiles, failure rates and ablations.

Keep detection, segmentation and fine-tuning hosted. Expect custom engineering for calibration, replay timing, continuous-time fitting and uncertainty propagation. Whether those can run in hosted Python blocks depends on runtime, dependency and cross-video state limits; the platform description does not establish hard exclusions.

cost: $0.0313
tokens: 1022 in, 579 out