1. **Verdict**: request changes.

2. **Bugs or wrong results**

- `tri_fit.py:errors()` / `held_out()`: leave-one-shot-out (LOSO) scores re-choose left/right legs and arms per held-out picture by whichever labelling fits the prediction better. That can erase exactly the leg-labelling/side errors the PR reports as 5–14% for ankles/toes. The summary admits this “flatters” the result, but the headline still treats 2.6–5.1% as predictive error.
- `tri_fit.py:main()` LOSO “others_free”: `errors(G2, P, h)` is called with `shift=0.0`, and `errors()` projects at nominal `p["t"]`, ignoring `G2.dt`. So “median if the other clocks are freed” does not evaluate the freed-clock body at its freed times. `own()` handles `dt`; `errors()` does not.
- `tri_fit.py:Fit.run()`: after round 6, `on &= s.on` makes `READMIT = 3.5` dead: a joint rejected early can never return even after later relabelling/refits change its innovation. Early rejections are therefore partly self-confirming, especially in occluded live/behind intervals.
- `tri_fit.py:table()`: `n_shots` counts kept observations, but `median_error_pct_height` is computed from `errors()` over all observations in the window and with fresh left/right relabelling, not the fit’s kept set/labelling. The viewer/body.json pale-joint and error fields are not describing the same observations.
- `tri_fit.py:load()`: missing or unparsable `raw/*.json` files are silently skipped before `answered` is incremented, so “210 read, 0 unusable” can hide dropped inputs rather than prove none occurred.

3. **Claims not supported by the method**

- PR title “no hand-marked joints” is too strong: the fit consumes phase-A person selection seeded by one hip point per shot, plus `mask_centroid` gating in `load()`. “No by-eye joint marks in the fit” is defensible; “no hand-marked joints” is not.
- LOSO error is not body accuracy: it mixes held-out camera error, SAM 3D Body 2D error, relabelling freedom, and body error. There is no hand-made reference body, as the summary states, so absolute metre claims — hip height 1.43 m, contact ball distance 9 cm, bone lengths — are self-consistency checks only.
- The fitted hip width is 12.7 cm vs the stated expected 15–20 cm, and shanks are below range. That unresolved scale/anatomy discrepancy weakens all absolute distances and heights.
- Timing: pitch_level still prefers about +16 ms clock shift in LOSO and +13–16 ms when clocks are freed; the sabotage test returns +28.7 ms where the unsabotaged baseline is already +15.5 ms. “Picture shift beats clock shift” may be right, but the degeneracy is not resolved. Do not let the cleaner four-shot timing conclusion bleed into the five-shot body.
- Free-fall agreement is weaker than it sounds: the window is selected from the fitted trajectory and the fit is smoothness-regularised; it is a consistency check, not independent validation of contact timing or foot position.

4. **What to change before merging**, most important first

1. Recompute LOSO with anatomical labels fixed, report swapped/unswapped separately, and make `errors()` honour fitted clock shifts.  
2. Resolve or explicitly bound the pitch_level clock-vs-camera-shift degeneracy; downgrade affected intervals in `body.json`/viewer.  
3. Fix rejection readmission after round 6 and the `table()` kept-vs-error mismatch.  
4. Retitle/reword to “no by-eye joint marks used in the fit; one hip seed per shot for tracking.”  
5. Explain the hip-width/shank discrepancy or stop quoting absolute metre quantities beyond rough scale.

The diff is truncated for `summary.md` after §5 and omits `lib.py`, `common.py`, `fit_kick.py`, cameras and speed inputs, so camera-solve, chain definitions and contact-mark results cannot be fully judged.

cost: $0.1766
tokens: 26148 in, 3618 out