## 1. Verdict: Request changes

The reported improvement in 2D agreement is plausible. The evaluation does not establish the proposed cause or improved 3D accuracy.

## 2. Bugs or wrong results

- **`marks3d.py`, top-level triangulation:** The code does not interpolate the side-view observation to the pitch-level timestamp as documented. It minimizes weighted distances to three rays from different times. These are not equivalent for a moving foot. `rays_apart_cm` also includes both bracketing rays regardless of weight, even a zero-weight ray.
- **`experiments.py::tables`:** When either slow shot is excluded, the supposedly slow-shot-only left/right reference is built with `without=[v]`, including all three real-time shots. This changes the intervention being evaluated in those folds.
- **`experiments.py::tables` and `report.py`, cache loading:** Cached weights, reference bodies and variant results have no input or configuration fingerprint. Reruns can silently combine stale experiments with fresh fits. The report checks only one aggregate recipe error.
- **`report.py`, paired bootstrap:** Resampling individual frames independently ignores temporal dependence. The reported 95% intervals cannot establish independent replication.

## 3. Claims not supported by the method

- **The holdout is contaminated.** Both halves were displayed before four additional variants were introduced. A tuning-only final selection rule does not undo adaptive experimentation.
- Only marks are withheld, not observations. A shared trajectory and bone lengths couple neighbouring tuning and evaluation frames. Increasing trust in the very views used for scoring favours the recipe.
- The 3D reference uses those same two favoured views, including tuning marks. Agreement with it is not independent validation. The worsening ball clearance and increased dependence on side_slow undermine the accuracy claim.
- One model marking boot tips rather than anatomical toes, six repeated frames, and only 13 pitch-level toe marks cannot establish correctness. Repeatability is not a justified selection tolerance.
- Limited prior ablations do not rule out smoothing or bone constraints as contributing causes. The smallest tested noise winning does not establish 1% as calibrated.

## 4. What to change before merging

1. Relabel these results exploratory; remove categorical causal and 3D accuracy claims.
2. Freeze the recipe and evaluate on untouched clips with independent annotations and camera-level checks.
3. Correct triangulation and left/right ablations; regenerate all results from clean, versioned caches.
4. Replace frame-independent inference with temporally blocked analysis or report descriptive gains only.

cost: $0.2147
tokens: 19221 in, 562 out