## 1. Verdict: **Request changes**

The headline experiment does not establish grass-only performance, and several implementation issues compromise the reproducibility of the results.

## 2. Bugs or wrong results

- **`flow_camera.py` — `track()`, `Links.get()`:** Masks restrict corner centres, not the pixels used by LK. The 31×31 tracking windows, especially at coarser pyramid levels, can include painted lines, players and boards. The phase-correlation fallback also uses unmasked images. The grass-only experiment can exploit precisely the information it claims to exclude.
- **`flow_camera.py` — `Links.get()`, `_ransac()`:** Cached correspondences depend on distortion `kd`, but cache keys omit it. `test_clean.py` and `test_lever.py` explicitly change `kd` while reusing `Links` instances. Correspondences filtered under one calibration are silently reused under another. Results can depend on execution order.
- **`test_pitch_level.py` — `pitch_level()`:** `reanchor(d[k], fw[k][1], lr)` applies forward-only covariance to a blended camera. This gives the wrong prior, particularly near the backward anchor, and raises `KeyError` when only backward tracking survives.
- **`flow_camera.py` — `carry_lever()`:** The minimum grass-point check occurs before ground-projection filtering. If no points survive, `100 / len(X)` divides by zero.
- **`test_gaps.py` — `run()`:** Missing predictions are excluded from error statistics. Although losses are counted, the published table omits them. An entirely failed method also crashes during aggregation.

## 3. Claims not supported by the method

- **0.1–0.4 px** measures agreement with existing solves, not absolute camera accuracy or reconstructed joint accuracy. Overlapping placements repeatedly measure the same frames.
- **5–20 px pitch-level uncertainty** is disagreement between alternative models, not an uncertainty estimate or error bound.
- The inferred **0.7 m lever** depends on treating background points as infinitely distant and grass tracks as ground points. It does not uniquely identify physical camera movement.
- Generated results are omitted, so actual tracking coverage and numerical claims cannot be independently verified from this diff.

## 4. What to change before merging

1. Run a genuine line-exclusion experiment covering tracking windows, pyramids and initialization; regenerate the headline results.
2. Make correspondence caches calibration- and configuration-specific; verify cold-cache reproducibility.
3. Correct blended covariance and handle missing tracks and insufficient ground points.
4. Publish coverage alongside errors, add failure-case regression tests, and narrow the accuracy and uncertainty claims.

cost: $0.2458
tokens: 22345 in, 559 out