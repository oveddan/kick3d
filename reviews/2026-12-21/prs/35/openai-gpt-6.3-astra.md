## 1. Verdict: **Request changes**

The results support an exploratory analysis, not a validated confidence model. There are also reproducibility and measurement bugs.

## 2. Bugs or wrong results

- **`feetconf/fits.py::main`, `robust.py::__main__`, `figures.py::compare`** — A clean default run omits `"flat 1"` and `"c: jerk, one per shot"`, which `robust.py` unconditionally reads. `figures.py` also requires `"flat 1"`. The documented pipeline fails unless additional fits are run.
- **`feetconf/compare.py::pulisic`** — `miss_in_sd` divides squared Mahalanobis distance by three before taking the square root. This understates the standardized distance by √3. Report Mahalanobis distance or explicitly label the RMS normalization.
- **`feetconf/study.py::main`, `fits.py::sigmas`** — The learned “constant” includes `is_toe`, so it learns separate ankle and toe scales. The likelihood comparison described as “one constant” is mislabeled.
- **`feetconf/fits.py::sigmas`** — The oracle also assigns interpolated errors to unmarked Ronaldo observations using neighbouring marks, contrary to the summary’s “only where marks exist.”

## 3. Claims not supported by the method

- Jerk was selected after inspecting both clips and roughly 30 features. Cross-clip coefficient fitting does not undo feature-selection leakage. Ronaldo’s held-out marks enter `study.py::main` without a `half` filter.
- The 18 resamples reuse two kicks. They establish conditional training stability, not independent replication. `robust.py` additionally bootstraps individual Ronaldo frames for gain intervals, ignoring temporal dependence.
- Pulisic’s reference body reuses the evaluation marks. Agreement with it is not independent 3D accuracy. The omitted annotations prevent verification of who made the by-eye marks, including whether a model made them, and their uncertainty.
- Shot-local jerk is distinct from shot-local inference: `features.py::pulisic` imports multiview leg assignments.
- Pooled correlations need not establish within-shot predictive value. Ronaldo’s per-shot weights outperform per-picture weights on toes. Three flat levels cannot establish that no uniform weighting works.
- Speed and blur are not categorically uninformative: the reported toe correlations include positive intervals excluding zero.

## 4. Before merging, in priority order

1. Fix the clean-run dependencies and measurement/reporting errors.
2. Freeze feature selection, preprocessing and baselines; evaluate on untouched kicks with independently verified annotations, or explicitly downgrade all conclusions to exploratory.
3. Report within-shot correlations, matched constant/per-shot baselines and temporally blocked uncertainty. Separate reference agreement from physical accuracy.

cost: $0.2737
tokens: 24962 in, 603 out