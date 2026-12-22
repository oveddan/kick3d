## 1. Verdict: Request changes

The validation is biased by camera-dependent mark selection, and the tight-shot quality classification cannot reject an unusable camera.

## 2. Bugs or wrong results

- **`final_pitch.py` (`__main__`, `job`) and `final_tight.py` (`__main__`):** Both pipelines snap and filter observations using cameras fitted with all markings, then reuse those observations in leave-one-marking-out tests. The omitted marking has already influenced its own measurement and acceptance. This compromises the reported held-out errors.
- **`build.py` (`tight_entries`):** Every frame that is not `good` becomes `weak`, including frames with no paint observations or arbitrarily large residuals. There is no `fail` path. A consumer accepting non-failed cameras can therefore use unsupported estimates.
- **`paint.py` (`visible_path`):** Removing goal-line points between the posts before splitting into contiguous runs makes the two remaining sections adjacent in array indices. When both are visible, `snap()` interpolates across the excluded gap, potentially sampling precisely the net region intended to be rejected.
- **`solve2.py` (`goal_frame`, `residual`) versus `paint.py` (`points3`, `visible_path`):** The solver applies the 1.1° goal-frame lean, but snapping and overlay rendering use the unmodified geometry. The displayed and searched post/bar projections therefore differ from those scored.
- **`build.py` (`pitch_entries`):** An empty held-out set produces `NaN` through `np.median([])`, potentially emitting invalid standard JSON and bypassing the held-out failure threshold.

## 3. Claims not supported by the method

- The approximately 1 px fit measures agreement with camera-guided, residual-filtered detections, not independent calibration accuracy. The stored-camera comparison also favors the new model.
- **`refit.py` (`one`):** The fixed-versus-lever comparison projects the same four-shot body into alternative cameras. It does not establish that fitting the body with either camera produces unchanged 3D joints or speeds.
- **`contact_tight.py`:** The grid search estimates contact timing but does not establish the exported ±1-frame uncertainty.
- Omitted generated data prevent verification of the numerical claims and frame coverage.

## 4. What to change before merging

1. Validate against independently selected marks; report detection failures and coverage alongside residuals.
2. Add explicit tight-camera failure criteria and handle missing validation metrics.
3. Unify goal-frame geometry and preserve disconnected visible segments.
4. Run paired fixed/lever body refits and quantify 3D differences, or narrow the claims.

cost: $0.2925
tokens: 27011 in, 560 out