## Verdict

**The reconstruction is promising as a demonstration of multi-view pose estimation, but not yet credible as a biomechanical measurement.** The short legs are a more serious warning than the reprojection errors. I suspect multiple systematic errors, not simply insufficient camera coverage.

The most valuable next investment is in establishing independent observations, not a more sophisticated body model.

## 1. Ranked explanations

My ranking for the **short bones** is C > A > B > E > D. For the residual pattern, I would put B and A higher.

| Rank | Explanation | Assessment |
|---|---|---|
| 1 | **C. Biased joint marks** | Strong suspect. All four leg segments are short, while the visible arm is plausible. Two passes by the same AI establish repeatability, not anatomical accuracy. |
| 2 | **A. Synchronization** | Very plausible. At 15 m/s, a foot travels 25 cm in 1/60 s. Even a quarter-frame matters. But timing alone does not naturally explain four consistently short segments. |
| 3 | **B. Camera errors** | Clearly worth investigating. The independent 7 cm penalty-spot discrepancy already exceeds your target. Live's arm residuals and low's upper-body residuals have conspicuous directional coherence. |
| 4 | **E. Other systematic errors** | Audit coordinate transforms, landmark definitions, replay processing, distortion, uncertainty weighting and implementation. Some are inexpensive to exclude. |
| 5 | **D. Weak geometry** | Unlikely as the primary explanation. Front and side intersect at approximately 83°, excellent for triangulation. Side and low are largely redundant, however. |

### What the numbers tell us

- The reconstructed kicking hip-to-ankle distance is approximately **61 cm**. With 43 cm and 42 cm segments at 153°, it would be approximately **83 cm**. That is a substantial discrepancy, not ordinary anthropometric variation.
- A simple global scale error is unlikely: correcting the legs that way would make the arm implausibly long.
- Random, unbiased triangulation noise generally biases measured distances *upward*, not downward. Systematic shortening needs explaining.
- Pure camera translation cannot explain everything: live's kicking hip and trailing knee have horizontal residuals of opposite signs, separated by 23 cm.
- The in-goal residual looks predominantly systematic. It is evidence of disagreement, not independent proof that the fitted skeleton is wrong.
- Front's tiny horizontal residuals may reflect its leverage in determining that coordinate. They are not independent validation.

The evidence does not distinguish timing from marking bias decisively.

## 2. Single best next experiment

**Conduct a blinded, human-annotated, short-sequence synchronization experiment.**

Use live, side and front initially. Extract approximately 7–11 distinct source frames around contact per camera.

1. Establish actual temporal sampling: identify duplicates, interpolated frames and replay-speed changes.
2. Have two humans independently mark visible anatomical landmarks and ball centres, allowing “not observable.”
3. Fit continuous trajectories and per-camera time offsets, allowing different replay rates. Use the ball's incoming and outgoing trajectories and other moving landmarks to estimate synchronization independently of leg lengths.
4. Compare AI versus human marks, with and without synchronization correction, keeping cameras fixed and bones unconstrained.

Evaluate held-out observations, not just fitted residuals.

**What would change my mind:** If synchronization alone restores approximately 40–45 cm segments and substantially improves held-out errors, A becomes my leading explanation. If human marks do so at unchanged timing, C wins. If neither does, I would prioritize calibration and implementation audits before adding anatomical constraints.

## 3. Are the targets realistic?

**5 cm:** plausible for selected, clearly visible joints with good synchronization and calibration. Not demonstrated for this contact pose.

**10°:** considerably harder. A 5 cm transverse displacement over a 42 cm segment changes its direction by about 7°. Errors at both endpoints and the shared knee compound.

Your kicking-knee interval spans 56°. Neither knee currently establishes ±10° accuracy. Moreover, uncertainty intervals that omit systematic calibration, timing and annotation errors are optimistic.

Distinguish held-out image-plane error expressed in centimetres from actual 3D position error.

## 4. My next three steps

1. **Run the experiment above**, including a synthetic round-trip test of the complete projection, cropping and triangulation pipeline.
2. **Validate on controlled footage.** Film kicks with synchronized cameras, measured calibration objects at multiple heights, and independently measured segment lengths. Include conventional kicks before bicycle kicks.
3. **Fit a temporal articulated model** with shared subject-specific lengths, robust observation losses, visibility flags, camera uncertainty and synchronization parameters. Validate against withheld cameras and frames.

**Stop condition:** If controlled footage cannot recover known segment lengths within approximately 5% and meet the position/angle targets, stop processing broadcast highlights until the underlying measurement pipeline is fixed. If controlled footage succeeds but broadcast footage fails, downgrade broadcast outputs to pose labels rather than biomechanical measurements.

## 5. Fine-tuning RF-DETR Pose

Sensible, but the biggest flaw is **selection bias from the cross-camera filter**. It preferentially accepts easy, visible, mutually consistent landmarks and rejects exactly the unusual, occluded poses you want to learn.

Furthermore, geometrically consistent labels can be anatomically wrong.

Retain difficult examples with human adjudication, distinguish visible from inferred landmarks, and evaluate on independently human-labelled matches. Split by event, not frame or replay angle.

## 6. What the pictures reveal

- Live's trailing leg overlaps the defender; its knee and ankle are particularly questionable.
- Front severely foreshortens portions of the legs. Low has substantial motion blur despite its excellent nominal sampling.
- The pelvis is largely inferred through clothing and occlusion. Define hip centres explicitly rather than treating shorts contours as anatomy.
- The close-up could help establish contact timing and foot orientation even without calibration.
- The 3D plot needs a **true-scale ball sphere** rather than a marker. Check foot–ball surface separation, not toe-to-centre coincidence.
- Report knee-angle convention: 153° included angle means approximately 27° flexion.

Finally, show the actual lengths after applying priors. Nearly unchanged angles do not validate those angles: a skeleton can lengthen substantially while retaining almost identical joint angles.

cost: $0.1260