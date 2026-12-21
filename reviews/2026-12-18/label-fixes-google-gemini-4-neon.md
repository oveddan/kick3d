1. **Fixes and order:** Right direction, wrong scope. Move step 5 (uncertainty alarms) into step 1 before rebuilding. Drop the clip-specific "kicking leg on right" rule and stop visually checking every frame—inspect only flagged stretches plus a random sample. Missing: investigate the 3 px boot offset (smells like camera-solve bias), add swap/angle penalties inside the 3D fitter, and ban unverified AI-agent edits.

2. **Trust and automatic checks:** 3D smoothing hides systematic errors behind pretty skeletons; projected labels fail silently under weak camera geometry or shared 2D bias. Cheap automatic checks:
   - **Joint-angle limits:** Knees or elbows bending backward catch mirror swaps immediately.
   - **Chirality:** Track `sign((R_hip - L_hip) × (neck - mid_hip) · forward)` (from toes or velocity); flag sign flips or >90° hip-shoulder twists.
   - **Swaps:** Flag symmetric joints within 25 cm paired with acceleration spikes.
   - **Shared-view & geometry errors:** Flag narrow triangulation angles, reprojection jumps, and systematic disagreement with an off-the-shelf 2D pose model on clear frames.
   - **Visuals:** Always render left and right in distinct, fixed colors.

3. **Uncertainty and size:** A flat 15 cm cutoff is wrong. Threshold in projected pixels (relative to player height) plus 3D cm: 8 cm is already ~6 px on a 130 px player; 15 cm (~11 px) is garbage. Cap at ~5% of player height (max ~8–10 cm). Don't mark uncertain joints "occluded" (visibility ≠ accuracy), and skip per-joint down-weighting unless your trainer explicitly supports it. Omit bad joints if the trainer masks unlabeled keypoints; otherwise drop the crop when >2–3 joints fail. Keep blurred limbs when 3D confidence is high—blur is your goal. For 576×576 resizing, 130 px is >4× upscaling; drop players under ~100 px tall unless inference targets tiny players.

4. **Wait for hand-check?** Yes. Check 25–30 stratified clip-1 crops (crossovers, high uncertainty, extreme poses, random) with color-coded L/R labels before training. Ten minutes beats training on inverted data again.

5. **Overall approach:**
   - **Drop toes.** At 130 px with 30 px blur, toes are mostly noise.
   - **Keep L/R.** Dropping it cripples pose utility to dodge a fixable tracking bug.
   - **Prove ROI first.** 185 frames of one player will overfit. Hand-label clip 2's test set and benchmark an off-the-shelf model *now*—confirm this heavy 3D pipeline beats hand-labeling more frames before scaling it.

cost: $0.1295