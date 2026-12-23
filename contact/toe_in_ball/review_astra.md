**Verdict: defensible as a visual repair for an internal demo, not yet as a physically consistent reconstruction.** The sensitivity results are encouraging, particularly the unconstrained solution.

### 1. Solver

- The inequality has the correct sign and scaling. The foot length is **not fixed**: it has a tight 2 mm penalty. Use an equality constraint if exact preservation matters.
- `M.seg_point` is not supplied, so I cannot verify it. Check projection clamping to [0,1], coincident endpoints and endpoint minima.
- Verify whether reported RMS and stored joint SDs are per-axis or radial. For isotropic errors, radial RMS needs division by √2 (pixels) or √3 (3D). The weights are heuristic, not calibrated uncertainties.
- Priors derived from fits using the same observations risk double-counting evidence. Doubling AI sigmas does not guarantee less weight than hand marks.
- **Fail closed:** `write_copy(x)` runs even if convergence fails. Require success, finite values and constraint satisfaction, including after serialization. Sensitivity runs discard convergence flags. Multistart agreement is reassuring, not proof of global optimality.
- `pictures()` uses offset-zero depth rather than observation-time depth for centimetre conversions. Playback clearance is sampled, not certified continuously.

### 2. Overclaims

- “The push from foot to ball points within 9 degrees of the ball's change of velocity, so the ball is on the right side of the foot.” The comparison uses the **original** flight, not the corrected velocities. It supports plausibility, not proof.
- “Positions are stored to 0.1 mm, and that rounding alone explains the 5.” The LP establishes compatibility with rounding, not causation.

### 3. Clearance

Defensible and candidly disclosed. The actual minimum rendered radius is 2.04 cm, giving a 0.46 cm safety margin at the threshold. Explicitly call this a rendering criterion. The 14.3 cm result strengthens the case.

### 4. Playback

Ship internally if visibly flagged; suppress stale speed readouts. Cheapest sound motion repair: locally refit incoming and outgoing trajectories separately through the corrected contact, preserving the velocity discontinuity, then regenerate speeds and recheck clearance and reprojection. Don't smooth across impact.

### 5. Independent check

Blind, previously unused annotations from another view, especially toe depth; alternatively, genuine held-out-view prediction with priors rebuilt without that view. Existing fitted residuals are not independent validation.

### 6. Deferred

Add uncertainty propagation, shin/ankle kinematics, zoom-dependent rendered collisions, camera synchronization uncertainty and continuous-time clearance verification.

