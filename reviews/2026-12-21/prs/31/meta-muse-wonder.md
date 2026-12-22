## 1. Verdict
**Request changes.**

## 2. Bugs or wrong results
- **Clean regeneration is broken.** `report.py` reads cache `first_run` at import, but no script in the diff generates it. `disjoint.py:main`, `sensitivity.py:main`, and `synthetic.py:main` likewise preserve Pulisic results by reading existing cache files when `pulisic` is absent. Since generated files are omitted, the documented regeneration sequence fails or silently reuses stale results on a clean checkout.
- ** unlike-for-like budget inputs.** `report.py:budget` combines real disagreement from `disjoint.py`, masked to each split’s overlapping span, with `synthetic.py:trial` disjoint disagreement computed over a fixed −460…+320 ms window without the same span/visibility masking. Their ratio is then treated as an error-scale factor.
- **Hardcoded, inconsistent window:** `disjoint.py:main` computes subset-to-full distances with `[:40]`, i.e. −480…+300 ms on `TG`, not the stated −460…+320 ms and not each subset’s supported span. This can include extrapolated fit regions and contaminates the conclusion that the five-shot legs lean on `side_slow`.
- **Ball-contact calculation fixes contact exactly at zero:** `physical.py:main` evaluates Ronaldo at the grid point nearest 0 ms and Pulisic at offset 0, with no propagation of contact-time or ball-position uncertainty, despite the report itself noting 5 ms corresponds to 5–8 cm at the foot.

## 3. Claims not supported by the method
- **“Lower bound” is not a lower bound.** In `report.py:budget`, it is merely the synthetic recovered error. The synthetic truth is the adopted smooth fit itself (`synthetic.py:trial`), residuals have their shot-constant component removed and are randomly rotated/mirrored (`init`, `spoil`), and camera position, shared body-model, pitch-geometry, and most unmodelled-motion errors are absent. Those omissions can make the synthetic error smaller, but generous injected noise can also make it larger; neither direction is bounded.
- **“Best estimate” scaling is an assumption, not a measurement.** Multiplying full-fit synthetic error by the ratio of 2-vs-3 or pair disagreement assumes subset disagreement scales proportionally with full-fit error. The p90 ratio is heavily affected by subset leg swaps and poorly conditioned subsets, so especially the ankle/toe p90 values—24.5/30.1 cm—do not follow from the calculation.
- **The physical “failures” are not established failures.** Ball-to-boot distance uses the ankle–toe joint-centre line, not the boot surface, at an assumed contact instant; standing-toe height assumes the model’s toe joint should lie 2–4 cm above the fitted ground plane. These are diagnostics, not independent ground truth.

## 4. What to change before merging
1. Make regeneration self-contained: generate or version `first_run` and Pulisic caches, or fail explicitly instead of reusing them.
2. Recompute real and synthetic disjoint statistics over identical times, joints, visibility rules, and splits before forming any scale factor.
3. Rename “lower bound” to “synthetic-only error” and present the scaled numbers as a heuristic scenario, not an error budget.
4. Remove the hardcoded `[:40]` window; use the same supported-span masking everywhere.
5. Propagate contact-time and ball uncertainty, and model boot geometry, before calling the physical checks failures.

cost: $0.1854
tokens: 31140 in, 3042 out