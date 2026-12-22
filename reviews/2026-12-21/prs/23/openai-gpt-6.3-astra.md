## 1. Verdict: **Request changes**

The fixed-clock reconstruction may be useful, but the clock sensitivity analysis has mathematical inconsistencies, and the headline accuracy needs qualification.

## 2. Bugs or wrong results

All in `ronaldo/auto/tri_fit.py`:

- **`Fit.innovations()` — incomplete covariance for free-clock fits.** `Pc` includes clock parameters, but `dist()` constructs observation covariance using only the spline coefficients. It omits the direct clock derivative and spline–clock cross terms. This changes rejection statistics and can affect which observations survive the clock experiments.
- **`Fit.basis()` / `Fit.system()` — inconsistent clock Jacobian.** Times outside the spline domain are clipped, but the clock derivative still uses the endpoint velocity. The actual derivative of the clipped prediction is zero outside the domain. Both clock fitting and the ±60 ms evaluation can encounter boundary clipping.
- **`held_out()` — “best picture shift” is not optimized.** The coordinate-wise median does not minimize the reported capped mean Euclidean distance. The clock shift is searched against that metric; the picture shift is not.
- **`report()` — stale conclusions on reruns.** `VERDICT` unconditionally inserts conclusions from one particular run, including observation rejection and timing findings, regardless of the newly computed results.

## 3. Claims not supported by the method

- **210 pictures:** The supplied table shows 210 answers but only **197 pictures used** in fitting.
- **2.6–5.1% error:** This is held-out 2D reprojection disagreement with the same pose estimator, not measured 3D reconstruction accuracy. `errors()` additionally chooses whichever limb labelling agrees better. The size of that advantage is not quantified.
- **Timing:** Live is fixed by definition, so its zero shift is not evidence of correct synchronization. The experiment tests constant relative offsets, not replay-rate errors or drift.
- **Free fall:** `com()` approximates segment centres using joint midpoints. Agreement with gravity is a plausibility check, not independent validation of joint positions.

The supplied summary cuts off before the manual-mark results; I cannot assess those results.

## 4. What to change before merging

1. Correct the free-clock innovation covariance and clipping derivatives. Add numerical derivative and synthetic timing-recovery tests.
2. Rerun the clock and rejection experiments; optimize both shift comparisons against the same loss.
3. Report held-out errors with and without relabelling.
4. Correct the picture count, qualify the accuracy claim, and separate run-specific interpretation from generated results.

cost: $0.2857
tokens: 26328 in, 561 out