1. **The design is broadly right, but too trusting of local refinement.** The likeliest failure is a plausible, temporally smooth, low-residual *wrong camera*. Once tracking drifts, the previous frame reinforces the mistake. Run the field-keypoint model every frame as an independent anchor. Detect cuts separately using image discontinuity and background-match failure. Allow an explicit **unobservable** state; some shots simply cannot be calibrated reliably.

2. **Named geometry first; distance maps second.** Jointly minimise robust residuals for named keypoints, named lines, and projected template samples against paint probability. Use paint segmentation, not generic edges. Gate matches by orientation, semantic class and proximity; truncate large residuals. Mask occlusions rather than penalising invisible markings. Require support across distinct markings and image regions. Retain competing initialisations when field symmetry or parallel lines create ambiguity. Robust losses alone cannot reject coherent false correspondences.

3. **Default to a stationary camera centre with a motion prior, not seven freely varying parameters.** Compare fixed and moving models using held-out observations and a complexity penalty. Regularise acceleration of position, rotation and log-focal length. Weak views should inherit constraints from stronger frames, not independently resolve focal/distance ambiguity. Fix principal point initially. Estimate distortion across informative frames with broad image coverage; zoom lenses may require focal-dependent distortion. Use a fisheye model where appropriate for goal cameras. Account for broadcast cropping and digital stabilisation.

4. **No. Low paint error does not certify player labels.** Report separately:
   - Held-out named-feature reprojection error, including elevated goal features.
   - Inlier coverage, spatial distribution and competing-solution disagreement.
   - Predicted pixel uncertainty at representative player locations, sampling heights from ground to 2 m, propagated from camera uncertainty.
   - Independent background-track consistency.

   Calibrate acceptance thresholds against manually verified player-height projections. Local covariance misses wrong minima. For multiview labels, additionally check synchronisation, triangulation geometry and leave-one-camera-out reprojection.

5. **Use a fixed-lag sliding-window optimiser.** Emit provisional causal estimates immediately and revised estimates after a short delay. Run full-shot bundle adjustment offline for training labels. Reset temporal constraints at cuts; accommodate repeated frames and replay speed changes. Never promote an uncertain prediction to a trusted measurement.

6. **References:** *TVCalib* (segment-based calibration), *BroadTrack* (broadcast camera tracking with physical constraints), *SoccerNet Camera Calibration Challenge* (benchmarks), and *DeepSportradar* (sports calibration). Check their evaluation protocols carefully: field-registration accuracy is not evidence of few-pixel elevated-joint accuracy.

cost: $0.0305