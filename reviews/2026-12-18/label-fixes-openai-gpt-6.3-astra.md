1. **Stop the upload-to-training pipeline until the labels are independently checked.** Fix the source identities, refit, audit, apply quality filters, then rebuild and upload. Keep the old dataset version and a record of every correction. Verify the uploaded joint order and names against the source. Your proposed anatomical test is flawed: feet can cross, and foot direction is not necessarily body direction. Anchor identity at the known right-foot strike and independently verified frames before and after each suspected swap. Track identity between anchors.

2. **The reconstruction is evidence for labels, not ground truth.** Low uncertainty does not establish correct identity. Add automatic checks for:
   - Changes in signed shoulder/hip orientation against independently established body facing.
   - Limb crossings, abrupt velocity changes, and stretches where exchanging tracks improves motion continuity.
   - Camera handedness, image flips, crop transforms and left/right permutation on augmentation.
   - Per-view reprojection residuals and leave-one-camera-out prediction errors.
   - Uncertainty spikes, sustained high uncertainty and poor camera-angle separation.

   Neither reprojection nor camera agreement catches a consistent semantic swap across all views. Independent anatomical anchors and manual checks remain necessary.

3. **Do not use 15 cm as the training cutoff.** Project uncertainty into each image using the camera and 3D covariance, if available. Measure it in native pixels, relative to player height, and after resizing. Calibrate against manual errors. Initially flag projected uncertainty above 3–5% of player height for review; that is a heuristic, not a validated threshold.

   Mask unreliable joints from the loss if supported. Occlusion is not uncertainty. Down-weight only if supported and calibrated. Otherwise exclude badly labelled crops rather than assume missing joints are ignored.

   Start with roughly 100–120 native pixels of player height; evaluate smaller players separately. Resizing to 576 cannot recover detail. Keep useful blurred examples.

4. **Yes.** Independently label 40–60 crops across angles, time blocks, crossings, contact, inversion, blur and uncertainty levels. Include ordinary frames. Measure side errors and per-joint pixel and normalized errors. Review every suspected swap interval. Clip 1 validation measures interpolation within one event, not generalization.

5. **Keep the 16 joints and anatomical sides for now.** Evaluate toes separately; drop them only if humans cannot locate them consistently or they hurt useful performance. Invest more in independent annotation and calibration, not more

cost: $0.0363