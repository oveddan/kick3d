## 1. Verdict: Request changes

The headline agreement metric is reasonably defined, but several secondary results are computed incorrectly or presented as stronger evidence than the method provides.

## 2. Bugs or wrong results

All references below are to `tracking/pitch/track_pitch.py`.

- **`read_shot()` — potential frame misalignment.** Seeks to the first planned frame, then reads sequentially without checking subsequent frame numbers. Any gap in the plan silently associates masks and camera parameters with the wrong video pixels, corrupting appearance features.
- **`match()` / `picks_of()` — duplicate identity assignments.** The same-shot overlap check uses `> 0.0`, allowing two tracks sharing an endpoint frame to receive the same identity. `picks_of()` silently overwrites one selection, potentially changing the reported score.
- **`extra()` — incorrect strike-height comparison.** `highest_track_at_strike_is_kicker` uses the 90th percentile of height over the entire track, not height at strike. A player jumping earlier or later can win.
- **`extra()` — zero distance mishandled.** `ball_gap(...) or 99` converts an exact zero-distance match into a poor candidate.
- **`choose()` / `robustness()` — inconsistent selection.** Production selection rounds distances before aggregation and ranking; robustness uses unrounded distances. The perturbation experiment therefore tests a different decision rule.
- **`report()` — lost pair measurements.** `each_m` is keyed by identity, silently overwriting measurements when an identity contains multiple track fragments. Meanwhile, `median_m` counts every fragment pair.
- **`__main__` — stale ablations.** A normal rerun preserves previous ablation results without checking whether inputs, settings or code changed.

## 3. Claims not supported by the method

- **203/210 measures agreement, not tracking accuracy.** The reference is only partially checked, and hand-centred crops constrain the candidate population.
- **“Nearest wrong player”** means nearest differently assigned identity, not independently established different player.
- **Camera and clock accuracy** cannot be established from ray miss alone. Small perpendicular separation does not bound depth, calibration or synchronization errors.
- **Ground-point errors** are measured against the model’s own smoothed estimates, not ground truth.
- Robustness measures stability relative to the original choice, not independently verified correctness.

Generated results and footage are omitted, so the numerical outcomes cannot be independently verified here.

## 4. What to change before merging

1. Enforce frame alignment and unique identity assignments per shot/frame; add regression tests.
2. Correct the strike diagnostics and share one full-precision selection function across experiments.
3. Preserve fragment-level measurements and invalidate stale ablations.
4. Rerun both commands and revise the summary to distinguish agreement, internal consistency and measured accuracy.

cost: $0.1684
tokens: 14463 in, 594 out