1. **Verdict: Request changes**

2. **Bugs or wrong results**

- `feetlib.py: Fit.__init__` mutates globals `TF.SB`, `TF.REJECT`, `TF.READMIT` and never restores them. `feetlib.fit()` calls `TF.start(P,u)` *before* constructing the next `Fit` resets them, so sequential fits in one worker (e.g. `experiments.py`, `marks3d.py`) can start under the previous variant's bone/rejection settings. `tri_fit.py` is not in the diff, so I cannot verify `start` is unaffected.
- `feetlib.py: Fit.choose_lr` hand-adjusts the parent's change count (`ch -= …; ch += …`) and calls `relabel()` a second time after the parent already flipped labels. If the parent uses that count for convergence/termination, the recipe can stop on the slow-body labelling rather than the fit's own.
- `experiments.py: tables()` caches `cache/tables.pkl` with no key on code, data, or `tri_fit` version. The left-out weights (`g`) and slow-shot leg labellings (`f`) silently reuse stale tables on reruns; `marks3d.py` and `report.py` then consume them.
- `marks3d.py` triangulates using all side marks, including frames the summary itself flags as soft/smeared (right toe 2697–2701, “10 px or worse”), with no `soft` filtering. Those points are then used as 3D ground truth.

3. **Claims not supported by the method**

- “Held out” is not held out: alternating neighbouring frames of one clip, both halves printed for every variant, and four combinations plus the 1% level added after seeing them. The 1% noise is also the smallest value tried, with error “still falling” — a boundary optimum selected on the evaluation data.
- The headline metric rewards following the model’s own 2D in `side_slow`, scored against one model-eye marker’s boot-tip marks (repeatability 1.3 px, same session, not accuracy), while the model’s “toe” is inside the boot. Recipe toe error (13.0) cannot beat the model’s 2D (11.4) by construction; this shows compliance, not 3D correctness.
- 3D evidence is weak and partly adverse: triangulated marks come from the same two tuned views 21–26° apart; ball-to-boot worsens 6.0→3.4 cm against an expected 11–18 cm; 2-vs-2 depth disagreement is unchanged; the recipe rejects *all* `pitch_level` right-foot observations from −183 to −76 ms, contradicting “trusts both slow shots.”
- “Smoothing and bone lengths are not the cause” is overclaimed: only two loosening factors and soft/free variants on one clip were tried. The Pulisic section is three frames and actually shows the analogous recipe cannot be applied there.

4. **What to change before merging**

1. Remove “held-out” language or freeze the recipe and evaluate on a different clip/marker; report per-frame n, not correlated marks (24/24).
2. Make global-state mutation scoped/restored in `Fit`, and invalidate or key `tables.pkl`.
3. Exclude soft/occluded marks in `marks3d.py`, or show results with and without them.
4. Present the recipe strictly as a diagnostic, gated off by default, with the ball-check regression and single-view dependence stated wherever the 21.5→13.0 figure appears.

cost: $0.1348
tokens: 19159 in, 2907 out