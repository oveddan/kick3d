1. **Verdict: request changes.**

2. **Bugs or wrong results**

- `fits.py:sigmas`, `"c: jerk, one per shot"`: `r["shot"] + r["joint"]` concatenates an int shot ID with a string for Pulisic, so this variant raises `TypeError` when both clips are built.
- `fits.py:sigmas`, oracle: `z["clip"] == c == "ronaldo"` is a chained comparison meaning Pulisic never uses the neighbouring-mark branch. Its unmarked observations silently fall back to Ronaldo's `TF.SIG_FRAC`, with string shot tests that cannot match Pulisic's int shots.
- `compare.py:pulisic`: `miss_in_sd` divides the Mahalanobis quadratic form by 3 before square-rooting, understating every miss by √3. The quoted “six times its ellipsoid” inherits this.
- `errors.py:pulisic_marks/table`: the fourth mark field is `sigma is None`, but `table()` renames it `blurred`. Absence of a stored sigma is not evidence of blur.
- `study.py:Sigma.z`: missing jerk (first/last picture of every shot) is silently replaced by the training mean. Those pictures therefore get average confidence, contrary to “from that picture.”
- The base fits are not in this diff; `fits.py:PFit` rewrites their source in memory. I cannot verify the per-joint replacement is equivalent outside the asserted lines.

3. **Claims not supported by the method**

- Cross-clip transfer is not clean held-out evidence: jerk, `EXT=.15`, tails, ridge, and the 1–40% clip were all chosen after seeing both clips, across ~30 features × 4 columns. N is only 58–72 per column, from two kicks.
- Pulisic centimetre scores are against a hand-marked body fitted to the same marks/views, with left/right settled by cross-view agreement. The 25→5 cm result at one frame (−2) is agreement with that constructed reference, not independent 3D truth.
- Ronaldo does not show per-picture value: learned jerk 13.6 px vs flat 1% 13.5 px, difference 0.0 (−1.0 to 0.7). Pulisic likelihood equals a constant (4.58 vs 4.57 / LOSO 4.47 vs 4.49).
- `mirror.py` real-time check chooses the leg naming that minimises error against a body projected from the proposed pipeline's own slow-shot fit, then reports correlation on that chosen naming — circular and optimistic. Oracle is admittedly scored on the marks that set it.
- “18 of 18” resamples resample the same by-eye marks; it is not 18 independent confirmations.

4. **What to change before merging**

1. Fix the three bugs above; add tests for int-shot variants and missing-jerk handling.
2. Keep non-default; present flat 1% as the primary comparator, not default.
3. Validate the fully frozen recipe (feature, extension, constants, sampling rule) on at least one new clip, including marked real-time shots.
4. Score Pulisic against marks/body not used to construct the reference; report −2, −4, −6 separately, with −4 toe as unobserved (~40 cm depth ambiguity), not fitted.
5. Guard jerk against irregular frame spacing, or refuse non-per-frame sampling.

cost: $0.1490
tokens: 24852 in, 2478 out