1. **The two-stage split is right.** Keep image processing streaming and sequence optimisation offline. Make Stage 1’s camera estimates provisional; preserve the evidence behind them. Reset tracking and camera state at cuts. Stage 2 should jointly refine camera, timing and pose where necessary, rather than treating earlier estimates as exact.
   - **(a) Whole-video batch:** useful for short prototypes; poor memory scaling.
   - **(b) Streaming only:** appropriate for live, low-latency estimates, not maximum accuracy.
   - **(c) Collector:** acceptable for a local demo, fragile in the cloud.

2. **Store observations, not just conclusions.** Each record should contain:
   - Video ID, frame index, presentation timestamp, dimensions, coordinate conventions, shot ID and cut score.
   - Camera intrinsics, distortion, extrinsics, field dimensions, calibration residuals and uncertainty.
   - Labelled field keypoints, sampled line/arc coordinates, confidences and inlier flags.
   - Player boxes, track IDs, appearance embeddings, joint coordinates, visibility, confidence and preferably 2D covariance.
   - Ball observations, synchronisation cues, quality flags, model and schema versions.

   No compact record guarantees image-free refinement. Sampled paint coordinates support geometric refinement, not pixel-level alignment or re-detection. **Retain the source video** with frame references; optionally cache compressed paint masks.

3. **Two workflows, connected by durable storage and an external orchestrator.** Write observations incrementally with idempotent keys. Use a completion manifest, validate missing frames, then invoke Stage 2 on the records. Support explicit partial runs. Restart interrupted stateful processing from shot boundaries. Version both inputs and outputs. This makes optimisation reruns cheap and debugging reproducible. Do not rely on container memory or receipt of the last frame.

4. **Generic monocular depth and VLM spatial judgement are overkill.** Neither provides trustworthy independent centimetre-scale evidence here. Single-view 3D pose or mesh estimation is more promising for relative joint geometry than absolute depth.

   First check hip landmark definitions, systematic 2D bias and pelvis width in better-conditioned frames. Learn a player-specific width prior there and apply it throughout. If needed, test a mesh model as a robust, root-relative pose/shape prior, weighted by inverse error variance measured on held-out comparable poses. Downweight or disable it for unfamiliar inversions, overhead kicks and blur. Beware scale ambiguity, correlated errors and false precision. Propagate camera and timing uncertainty too.

5. **Run a controlled camera-withholding experiment.** Take well-observed frames, retain two views approximately 29° apart, and compare against the full-view reconstruction. Measure depth error, hip width and uncertainty coverage before and after adding priors. This tests whether they genuinely help.

cost: $0.0305