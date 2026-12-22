## 1. Verdict: **Request changes**

The headline accuracy figures are not established by these experiments, and several implementation issues affect the evidence.

## 2. Bugs or wrong results

- **`sensitivity.py::sds`** — Computes `E[E Eᵀ]` without subtracting the trial mean. This measures RMS displacement from the baseline, not standard deviation. Systematic shifts inflate the reported SD.
- **`disjoint.py::main`** — `per_side_to_full` uses `[:40]` on a grid starting at −480 ms, selecting −480 to +300 ms rather than the advertised −460 to +320 ms. The two-against-two comparisons also use subset-dependent start times.
- **`synthetic.py::trial`, `main`** — Fit exceptions become `None` and failed trials are excluded from distributions. Failures can preferentially remove difficult cases. `report.py` nevertheless hardcodes “60 runs” for synthetic splits rather than using `synthetic_disjoint_n`.
- **`disjoint.py::main`** — Failed splits are recorded but subsequently loaded unconditionally from disk. This can read stale results or crash. Later aggregation also assumes successful fits.
- **`sensitivity.py::refit`** — Pulisic’s clock perturbation uses `X + d * vel`, opposite to its documented `t - d` convention and `Tracks.tri`. Pooling both signs masks the inconsistency.
- **`physical.py::main`** — `ronaldo_ball_distance_by_time_ms` moves the foot while holding the ball at its contact position. This is not a time series of actual boot–ball separation.

## 3. Claims not supported by the method

- **`report.py::budget`** — Synthetic error is not a lower bound. Assumed perturbations can exceed actual errors. Clamping scale factors to at least one does not establish a bound.
- Subset disagreement ratios do not establish full-fit error ratios, particularly when subset failures involve leg swaps. The scaled p90 does not justify “one time in ten.”
- The synthetic truth is itself a fitted trajectory, and residuals come from that fit. This tests recovery under model assumptions, not absolute accuracy.
- Excess Pulisic disagreement does not identify a constant camera or 2D offset as its cause.

## 4. Before merging, in priority order

1. Rename the columns **synthetic recovery error** and **heuristically scaled error**. Remove calibrated-frequency and lower-bound claims.
2. Report failures by scenario and split; prevent stale-cache reuse.
3. Fix SD calculation, time windows, clock convention and ball-distance interpretation.
4. Rerun both clips and regenerate all reported results.

cost: $0.3355
tokens: 31278 in, 567 out