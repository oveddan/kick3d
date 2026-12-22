**Verdict: request changes.**

**Bugs or wrong results**

- `track_pitch.py:hypotheses()` / `read_shot()`: the header says the ray uses the lowest row at its middle column, but `foot` is `[median(all xs), percentile(all ys, 99.5)]`, assembled independently. That point need not lie on the lowest row, or even inside the outline, so ground/height hypotheses are built on the wrong ray.
- `track_pitch.py:read_shot()`: the video is seeked once, then read sequentially while `plan` frames are iterated. If a shot's frames are not consecutive, HSV/LAB colour is taken from the wrong image; no frame-number check catches it.
- `track_pitch.py:ball_gap()`: a ball projecting outside the image is clipped to the border before `distanceTransform`, so an out-of-frame ball can appear artificially close to an outline. In `extra()`, `ball_gap(...) or 99` also treats an exact 0.0 m place distance as missing, corrupting the reported “pitch place nearest ball” 3/5 comparison.
- `track_pitch.py:track_shot()`: MILP timeout/suboptimality and the `heads+3` start cap are only recorded in `stats` (`optimal`, `cap_reached`); nothing in `main()`/`report()` refuses or flags results when either is hit. With generated `results.json` excluded from the diff, I cannot judge whether the quoted run was optimal or cap-limited.
- Outlines touching the search-region edge are flagged (`edge`) but never excluded or down-weighted in tracking, despite the summary noting their false lowest point.

**Claims not supported by the method**

- “203/210” is agreement with the seed tracker, not accuracy: `truth()` loads that tracker as ground truth, and its stored `uncertain` flag is never used by `score()`. The seed tracker was eye-checked on only two shots, so the headline can be agreement in shared error.
- Cross-shot median distances are reported on joins that `match()` selected using those same distances, with a 3.5 m refusal gate: selection-biased, not independent validation. The `ray_check()` centre-ray miss also cannot detect along-ray or some timing errors, as noted.
- “Settings fixed before the first scoring” and the 203/210, robustness, and ablation numbers cannot be verified from this diff: results files and the footage figures are excluded/cut off.
- “Kicker without a hand-placed point” remains conditional on hand-marked hip-centred regions and the hand-derived ball/strike from `speed.py`.

**What to change before merging**

1. Recompute `foot` from the actual lowest occupied row/component, or rewrite the method description to match the median-x ray actually used; rerun scoring.
2. Score separately on eye-verified frames and exclude/report `uncertain` seed frames; relabel 203/210 as agreement unless independent labels are added.
3. Fail loudly if any shot's MILP is non-optimal, time-limited, or `cap_reached`; publish those flags in the summary table.
4. Fix out-of-image handling in `ball_gap()` and the `or 99` zero-distance bug; rerun the pitch-place baseline.
5. Either drop/down-weight region-edge outlines in tracking or add an ablation showing they do not drive the 7 failures.

cost: $0.1301
tokens: 14437 in, 3639 out