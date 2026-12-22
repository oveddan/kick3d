## 1. Verdict

Request changes.

## 2. Bugs or wrong results

- **Wrong-foot interval is drawn too narrowly:** `v2/motion.js:footWrong` flags every `t` in `(-6, 0)`, because interpolation blends the wrong moments at −4/−2 with correct moments at −6/0. But `v2/app.js:layout` draws the red band and chart shading only from −5 to −1, and `draw` says “Frames −5 to −1 are affected.” Moments in (−6,−5) and (−1,0) are also contaminated.
- **Brittle Ronaldo test:** `v2/test.mjs` hard-codes `R.pitch.length === 105` and `width === 68`, although `v2/import_ronaldo.py:convert` deliberately reads those values from `pitch.json`. A legitimate different pitch would fail the test. It also assumes `bodyAt(R.auto, 0.01)` exists.
- **Unvalidated Ronaldo ball path:** `v2/import_ronaldo.py:main` only checks that `seq["ball"]` and `seq["t"]` have equal lengths. Malformed or non-finite ball points pass into `ronaldo.json`, then fail or corrupt rendering in `viewer.js:addBallPath`/`pointAt`.
- **Pipeline table contradicts the importer:** `v2/index.html` says step 8, “Fit one body over time,” ran only on Pulisic, but `import_ronaldo.py` loads Ronaldo from `ronaldo/auto/fit/body.json`. Either the table or the provenance shown for Ronaldo is wrong.

## 3. Claims not supported by the method

- The “How it works” table gives precise results—93%/96% cut detection, 122 transitions, 1–3 px reprojection, 9–15% player-height failure, ~4% joint agreement, ~5 cm median agreement—but this diff contains neither the code, benchmarks, nor source data needed to reproduce them. Generated files are excluded, so I cannot judge whether they support these numbers.
- The Pulisic distance chart is agreement between two reconstructions sharing cameras/world frame, not accuracy; the page partly acknowledges this. Its integer-frame values between the automatic body’s two-frame moments are also linear interpolations, not independent observations.
- “Better arms in at least one frame” and “checked by eye” are anecdotes, not validation.
- Ronaldo is displayed spatially despite the stated camera-check failure; “do not measure from this” does not make its displayed position, ball relationship, or timing reliable.

## 4. What to change before merging

1. Make the band, shading, note, legend, `FOOT_WRONG`, and tests use one interval definition.
2. Add provenance/links or soften/remove the unverified benchmark and accuracy numbers.
3. Fix the Ronaldo table/provenance inconsistency.
4. Validate ball coordinates in `import_ronaldo.py`; remove hard-coded pitch/contact assumptions from tests.
5. Label interpolated chart points as interpolated, or plot only actual automatic moments.

cost: $0.1447
tokens: 18307 in, 3572 out