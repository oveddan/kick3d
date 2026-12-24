Rank by gain/day, highest first:

**1. E - 5 min fix.** Known left/right corruption in overhead training data is the likely cause of 2/25 swaps and 3/3 motion exchanges. Do before any other training.

**2. C - check and fix aug.** Highest leverage overnight run. If flips don't swap names you are actively teaching swaps; without rotation/blur you cannot cover sideways/upside-down + blurred. Inspect hosted defaults first, then enable verified flip-swap, large rotation e.g. +-180, motion blur, scale jitter.

**3. F - pipeline, no retrain needed.** Test-time mirror + keep consistent answer directly suppresses swaps; true 3D leg tracking through crossings fixes the smooth-cross failure your 2D-jump + name-once logic misses; re-test fine-tuned covariance, not stock, as triangulation weights. Days, applies to all future models.

**4. G - buy certainty.** 25 pictures and 1 unseen clip + 1 training each cannot separate model from luck, especially with 1-4px inference non-repeatability. Blind ankle marking from nothing, a second unseen clip, 3 identical seeds to learn spread. ~1 day labeling + free overnight compute. Do before claiming win.

**5. A - only real generalization.** 5 kicks can memorize. Teacher ViTPose + human L/R-only check at 9s is cheap per image; bottleneck is sourcing new kicks. Start request now, this is next week's gain.

**6. D - after data is clean.** Bigger head/resolution/longer/continue-from-best only helps once E/C stop teaching errors. Essentially free overnight, but with 255 images bigger = overfit risk. Defer.

**Drop:**
**B - drop.** Every frame + other players from same 5 clips adds highly correlated images, no new kick diversity, reinforces ViTPose teacher bias. Low to negative value.
**H - defer, don't wait.** Ship hybrid: RF-DETR body + ViTPose toes. No work on custom skeleton until service supports pretrained init; 20-joint from scratch already failed.

**Missing:**
Defaults audit: actual aug list, flip handling, LR/schedule, why stop at 18-22 epochs, seed control. Detector vs pose split: is failure box or joints under blur? Confidence/covariance calibration after fine-tune. Box-jitter robustness beyond one frame. Keep the 159 auto-3D images strictly out of validation - same kicks, ViTPose position bias, 3D-naming leakage risk.

**Replace ViTPose when, on unseen clips only:**
Pre-register on clip 7 + a new clip 8, 3 seeds each model, blind ankle labels, box jitter x10. Require: a) median ankle miss and >10% rate non-inferior to ViTPose-huge, b) 0 sustained leg exchanges in full 0.7s motions across repeats, c) contact-frame 3D good-rate >= ViTPose on all clips, not 10/10 on one and 1/5 on another, d) toe hybrid accepted as sufficient.

cost: $0.0116
tokens: 1185 in, 2386 out