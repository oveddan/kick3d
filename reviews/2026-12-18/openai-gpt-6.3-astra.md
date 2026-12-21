1. **Choose A, with a modification: keep the temporal fit in the second-clip loop.** You already have unusually valuable supervision. Do not deliberately degrade it to demonstrate automation.
   - Freeze the 16-joint schema, visibility conventions and crop policy.
   - Project the existing reconstruction, upload to Roboflow, review in Annotate and train a pretrained pose model.
   - Independently hand-label a representative evaluation subset of clip two **before** running inference.
   - Run the full per-instant Workflow on clip two, collect its outputs, fit across time, reproject, review and upload.
   - Retrain on both clips, excluding evaluation data. Eventually reserve an entirely unseen third clip for testing.

2. **Yes, as a bootstrap experiment, not evidence of generalization.** Hundreds of correlated crops represent one movement, not hundreds of independent examples.
   - Split by contiguous time segments, grouping all views of each instant together, with temporal gaps between splits. Additionally test a held-out camera angle. Never randomly split crops.
   - Augment with realistic motion blur, compression, scale, rotation, partial occlusion and horizontal flips with correct left/right joint remapping.
   - Compare against the pretrained baseline using detection recall, normalized keypoint error and PCK, broken down by inversion, blur, occlusion and joint. Report misses separately.
   - Verify Roboflow supports your custom skeleton, pretrained fine-tuning, visibility semantics, augmentation mappings and explicit splits.

3. **Keep temporal optimization outside Workflows.** Use Workflows for per-instant inference, geometry and ingestion. Persist observations keyed by clip, instant, camera and player. Run an external batch optimizer, then feed its results back through the projection/upload Workflow. Version intermediate artifacts. Forcing sequence optimization into a stateless execution model sacrifices accuracy and debuggability.

4. **Biggest risk: self-confirming label errors.** A model can consistently swap limbs across views; triangulation and smoothing can produce a plausible but incorrect skeleton. Low reprojection error is not independent validation. Preserve manually labelled ground truth, audit difficult joints and distinguish observed from inferred/occluded keypoints. Also verify crop-based success translates to finding players in full broadcast frames.

5. **Cut** rebuilding clip one through the rough pipeline, premature automation of replay synchronization and cut detection, and elaborate hyperparameter searches. Prioritize independent evaluation, second-clip diversity and correction of systematic errors.

cost: $0.0250