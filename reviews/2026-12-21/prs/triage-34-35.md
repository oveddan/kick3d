# Triage of the outside reviews: #34 feet, #35 per-picture foot confidence

2026-12-21. Reviewers: Muse = meta-muse-wonder, Astra = openai-gpt-6.3-astra. Every claim was checked against the code and the stored results, not against the reviews. Everything was then re-run, because the camera file and `tri_fit.py` had changed since the stored results were made.

## #34 Feet: why the fit pulls the foot off a correct 2D answer (`ronaldo/feet/`)

| # | claim | raised by | class | changes a reported number? | what was done |
|---|---|---|---|---|---|
| 1 | Stored results (`tables.pkl`, variants, costs, 3D marks) are not tied to their inputs and can be stale | both | CONFIRMED BUG | yes, small: they **were** stale (cameras rebuilt at 18:04, results from 17:29-17:41). Recipe toe 13.4 / 13.0 -> 13.3 / 12.9 | `feetlib.stamp()`: fingerprint of cameras, model answers, marks and code; scripts stop or rebuild on a mismatch. All 31 variants, costs, 3D marks and figures re-run |
| 2 | With a slow shot left out, the "slow-shot body" for left/right was built from all remaining shots (`experiments.py tables`) | Astra | CONFIRMED BUG | yes: left-out columns of f and f+h withdrawn (were 5.8 and 5.4 % for the feet) | those two folds do not exist (one slow shot cannot make a body); compared on the three real-time folds instead: feet 11.1 (f), 12.2 (f+h), baseline 12.9 % |
| 3 | `marks3d.py` triangulates three rays from different times instead of interpolating, and counts a zero-weight ray in "rays apart" | Astra | CONFIRMED BUG | barely: toe 13.9 -> 9.2 cm unchanged, ankle 9.5 -> 6.0 becomes 9.6 -> 5.9; rays apart now 4.2 cm (p90 8.8), single values fell from up to 36 | side_slow's line of sight interpolated to the time of the other mark, then two rays |
| 4 | `marks3d.py` uses blurred marks as 3D reference | Muse | CONFIRMED BUG | new numbers | shown with and without: toe 14.1 -> 9.4, ankle 9.6 -> 5.5 cm without them (2 of 33 marks drop out) |
| 5 | "Held out" is contaminated: both halves printed, group h and four combinations added after seeing them, neighbouring frames | both | CONFIRMED OVERCLAIM (leakage) | labelled optimistic | cannot be undone with these marks. Said at the top, in the choice and in the result. Measured: held-out frames are 27-40 ms from tuning frames. The marks never enter a fit, and the rule picks the same variant for any tolerance from 0 to 3 px |
| 6 | The score rewards following the model's own 2D in the view the recipe trusts | both | CONFIRMED OVERCLAIM | no | now in the verdict, not only near the end. "It cannot be better than the model there" removed as well: not strictly true |
| 7 | Agreement with marks triangulated from the same two views is not independent; ball distance and 2-against-2 do not support better 3D | both | CONFIRMED OVERCLAIM | no | said next to the numbers; new line "not shown to be better in 3D" |
| 8 | "Trusts both slow shots", yet rejects pitch_level's right foot from -183 to -76 ms | Muse | CONFIRMED OVERCLAIM | counts added: right 0 of 9 kept, left 3 of 9 (current fit: all) | reworded: where the two disagree it follows side_slow alone |
| 9 | Smoothing and bones ruled out as causes on few settings; "cause" too categorical | both | CONFIRMED OVERCLAIM | no | "at the settings tried", "most likely cause", "could still contribute" |
| 10 | Resampling single frames ignores that neighbours are alike | Astra | CONFIRMED OVERCLAIM | toe gain 8.6 (6.5 to 10.9) -> 8.6 (6.2 to 11.0); ankle 5.5 (4.5 to 6.4) -> 5.4 (4.3 to 6.2); pitch_level ankle (0.0 to 2.0) -> (-0.1 to 2.4) | runs of 120 ms resampled; summary says the interval describes one motion only |
| 11 | 24 of 24 marks are not 24 independent results | Muse | CONFIRMED OVERCLAIM | pictures added: 13 (toe), 13 (ankle), 8 and 10 (pitch_level) | done |
| 12 | 1 % is the smallest value tried, so not calibrated | both | CONFIRMED OVERCLAIM (was half said) | no | "an end of the range, not a calibrated value". Smaller values not tried: it would be more tuning on the same marks |
| 13 | Boot tip marked, big toe fitted | both | JUDGEMENT CALL | new numbers | the order does not depend on it: toes pushed out by 15 % of the foot give 9.6 / 18.6 / 11.0 px (model / current / recipe) instead of 11.4 / 21.5 / 12.9. One sentence was wrong: the model's toe is not "11-12 px short"; that is its whole error, the shortness is 0.16 of a foot |
| 14 | Repeatability (1.3 px) is not a justified selection tolerance | Astra | JUDGEMENT CALL | no | called a round tolerance; it does not affect the choice |
| 15 | One AI marker, one clip, few pitch_level marks | both | JUDGEMENT CALL | no | was in the caveats; the marker is now named next to the repeatability |
| 16 | `Fit.__init__` changes globals, so the next fit starts under the old settings | Muse | NOT A PROBLEM | no | in `Fit(P, u, opt).run(*TF.start(P, u))` Python builds `Fit` first, which resets them; `tri_fit.start()` does not read them anyway |
| 17 | `choose_lr` miscounts label changes and could stop the fit early | Muse | NOT A PROBLEM | no | after the first call the forced legs equal the old ones, so the leg count is exactly 0 and only arm changes remain |
| 18 | The Pulisic section shows the recipe cannot be used there | Muse | NOT A PROBLEM | no | the summary says exactly that; its numbers were checked against `feetconf/results.json` |
| 19 | Keep the recipe off by default | Muse | NOT A PROBLEM | no | `fit_feet.py` is separate; `tri_fit.py` is unchanged |

## #35 Per-picture foot confidence (`feetconf/`)

| # | claim | raised by | class | changes a reported number? | what was done |
|---|---|---|---|---|---|
| 1 | Jerk was chosen after seeing both clips and about 30 features, held-out marks included; training the coefficients on the other clip does not undo that | both | CONFIRMED OVERCLAIM (leakage) | new rows; all jerk numbers labelled optimistic | features now also chosen on the training clip alone (`study.py pick`, 352 sets). **Neither clip picks jerk** (15th and 292nd). With the features picked: Ronaldo toe 13.0 px (jerk 13.6), Pulisic -2 ankle 3 cm (jerk 5) hold; Pulisic +2 ankle 20 cm (jerk 2, default 15) does not. The old caveat, that this choice gives jerk plus one, was wrong: only a list built around jerk had been searched. The candidate list itself still knows both clips |
| 2 | `miss_in_sd` is divided by sqrt 3 | both | CONFIRMED BUG | yes: Pulisic -4 toe "about six times" -> about ten (10.0 jerk, 10.6 default) | plain Mahalanobis distance, renamed |
| 3 | A clean default run lacks "flat 1" and "jerk, one per shot", which later scripts need | Astra | CONFIRMED BUG | no | in the default list; the whole chain was run from the start without arguments |
| 4 | "One constant" has two levels, ankle and toe | Astra | CONFIRMED BUG (label) | new column: a true single level 4.56 / 6.61 / 6.31 / 4.48 | both shown under their right names |
| 5 | Stored results not tied to inputs (raised for #34, same here) | both | CONFIRMED BUG | small, see below | same fingerprints; everything re-run |
| 6 | The oracle also sets unmarked Ronaldo pictures from neighbours, unlike "only where marks exist" | Astra (Muse in part) | CONFIRMED OVERCLAIM | no | described as it is. That Pulisic does not do this is intended, and 3 % is his own default |
| 7 | Missing jerk (first and last picture of a shot) silently becomes the training average | Muse | CONFIRMED OVERCLAIM | counts added: 4 of 133 and 7 of 123 marks | said in the summary, with the real n of the jerk correlations (70, 59, 61, 55) |
| 8 | "18 of 18" re-uses the same two kicks | both | CONFIRMED OVERCLAIM | no | "stability, not confirmation" |
| 9 | Intervals of the Ronaldo gains resample single frames | Astra | CONFIRMED OVERCLAIM | toe 8.0 (6.3 to 9.6) -> 7.9 (6.1 to 9.5); ankle (4.4 to 7.3) -> (4.2 to 7.5); against 1 % for all: ankle (-0.1 to 2.1) -> (0.0 to 2.4) | 120 ms runs |
| 10 | Pulisic's centimetres are against a body fitted to the same marks | both | CONFIRMED OVERCLAIM | no | was only a caveat, now in the verdict and beside the table; pixel columns are against the marks |
| 11 | Who made the marks is not said | Astra | CONFIRMED OVERCLAIM (omission) | no | an AI model (Claude), by eye, unchecked: first line |
| 12 | Check in the real-time shots names the legs whichever way fits better | Muse | CONFIRMED OVERCLAIM | 0.38 is now 0.38 / 0.44 / 0.50 for three ways of naming; "half as large" -> two to three times too small | two other rules added in `mirror.py`. The choice had not flattered the correlation, but it had flattered the size. The reference body still comes from the #32 recipe |
| 13 | Pooled correlations need not hold inside a shot | Astra | CONFIRMED OVERCLAIM (omission) | new values in brackets | jerk holds (0.38, 0.43, 0.42, 0.28); limb length hardly does for Ronaldo (0.10, 0.14) |
| 14 | Speed and blur are not without signal: toe intervals exclude zero | Astra | CONFIRMED OVERCLAIM | no | reworded: speed 0.38 on Pulisic's toe is above jerk's 0.31 |
| 15 | Three flat levels cannot show that no uniform or per-shot level works | Astra | CONFIRMED OVERCLAIM (the per-shot half) | no | "no per-shot level" -> "nor the jerk sigma averaged per shot (26 cm)" |
| 16 | Toe extension 15 %, tails, penalty, limits set after seeing both clips | Muse | CONFIRMED OVERCLAIM (leakage) | new check | extension 0 or 30 % moves no jerk result by more than 0.4 px or 2 cm. The others were not varied; labelled |
| 17 | "No other shot" is not quite true: Pulisic's left/right (and size) come from the multi-view body | Astra | CONFIRMED OVERCLAIM (half said) | no | left/right was in the caveats; size added there and in `features.py` |
| 18 | "One per shot" adds an int to a string and crashes for Pulisic | Muse | NOT A PROBLEM | no | `r["shot"]` is a name ("live", "side", "front"); it runs |
| 19 | "No sigma" wrongly read as blurred (`errors.py`) | Muse | NOT A PROBLEM | no | the mark files give smeared boots `sigma_along` / `sigma_across` instead of `sigma`; the field is not used anywhere |
| 20 | Patched fits may not equal the originals | Muse | NOT A PROBLEM | no | tested in `robust.py`: difference 0.0 cm on both clips |
| 21 | Ronaldo shows no per-picture value | Muse | NOT A PROBLEM | no | the verdict already says so |
| 22 | Oracle scored on its own marks; -4 toe should be called unobserved | Muse | NOT A PROBLEM | no | both already said |
| 23 | Refuse clips not sampled at every frame | Muse | JUDGEMENT CALL | no | not enforced (Pulisic himself is every second frame); the summary warns |
| 24 | Test the frozen recipe on a new clip | both | JUDGEMENT CALL | - | right, but needs new marks: the main open item |

Found while checking, not raised by either: jerk is measured per video frame, so it partly detects slow motion (median 0.010 in side_slow, 0.08-0.16 in the real-time shots). "Without being told which shots are slow" now says so.
