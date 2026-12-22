## 1. Verdict: Request changes

## 2. Bugs or wrong results

- **`v2/import_ronaldo.py`, `main()`** — The ball comes from a separate viewer export. Only array lengths are checked. There is no check that its clock, coordinate system or reconstruction version matches the imported body. A stale ball trajectory can silently appear alongside a newer body.
- **`v2/import_ronaldo.py`, `convert()`** — Checking that `time` contains `"seconds"` does not establish that zero is contact. The viewer nevertheless labels every time relative to contact. `n_shots` is also accepted without checking its dimensions against the pose sequence.
- **`v2/motion.js`, `flagsAt()`** — Interpolated positions use both endpoints, but estimation flags use only the nearest endpoint. A joint partly derived from an estimated position can appear fully observed.
- **`v2/app.js`, `pulisic()`** — `WHOLE` uses the hand-body bounds, excluding ball-only frames +94 and +95. The test explicitly establishes that ball data exists after the body ends.
- **`v2/app.js`, `pulisic().layout()`** — The warning band covers −5 through −1, while `footWrong()` flags the entire open interval (−6, 0). During continuous playback the foot can turn red outside the highlighted region.

## 3. Claims not supported by the method

- **`v2/index.html`, step 7** — The 5 cm median is presented under triangulation, but `build_data.py` compares against `fit_kick/body.json`, the fitted output. That does not establish raw triangulation agreement.
- **`v2/build_data.py`, `main()`** — The global side-swap comparison cannot establish correct anatomical correspondence at every moment or detect transient swaps. Rounding before selecting the minimum also allows a slightly worse mapping to pass as a tie.
- **`v2/index.html`, step 8** — Even if fitted samples preserve bone lengths, Cartesian interpolation between them does not.

The omitted generated data and upstream evaluation code prevent verification of the reported benchmark numbers and specific foot-error diagnoses.

## 4. What to change before merging

1. Validate Ronaldo body/ball provenance, time origin, coordinate conventions and observation-count dimensions; omit incompatible ball data.
2. Attribute agreement statistics to the correct pipeline stage and distinguish fitted samples from interpolated poses.
3. Propagate estimation flags conservatively through interpolation.
4. Fix timeline bounds and warning intervals. Add regression tests for these cases and malformed Ronaldo imports.

cost: $0.2058
tokens: 18336 in, 562 out