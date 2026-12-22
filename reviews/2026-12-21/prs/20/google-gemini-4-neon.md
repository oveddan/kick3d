### 1. Verdict
Request changes.

### 2. Bugs or wrong results
- **`step1/audit/rescore.py` (`rows`, `TWICE`)**: When `neutral=True`, `rows()` decrements `r["fp"]` without updating `r["false_alarms"]`, `r["precision"]`, or `r["f1"]` (masked because `show()`/`bootstrap()` recompute from counts). It also forgives *every* false alarm in `[a, b]` rather than one extra detection, ignores `p["last"]` and tolerance, and `TWICE[vid] = ...` overwrites multiple entries per video.
- **`step1/audit/make_plan.py` (line 32)**: False-alarm strips use `range(p["first"] - 8, p["first"] + 8)`—unclamped at 0, truncating multi-frame spans by ignoring `p["last"]`, and colliding on `false_{vid}_{p['first']}` if both detectors false-alarm on the same frame.
- **`step1/bench/run_detectors.py` (`run_transnet`)**: Reloads `TransNetV2` weights on every video, inflating per-video `seconds` in `results.md`. `step1/bench/score.py` (`report`) also leaves the `ALL` runtime cell blank (`-`).
- **`step1/bench/run_detectors.py` (`run_ours`)**: Emits single-frame `item(s, s, ...)` for dissolves, discarding any span returned by `find_shots`.

### 3. Claims not supported by the method
- **TransNetV2 lead**: Pooled F1 (0.975 vs 0.927) hides a non-significant 8-video bootstrap 95% CI (`[-0.005, +0.105]`) and single-video skew (12/18 `ours` errors are in `6VGnwUTpIVg`, which has zero hard cuts; without it, 6 vs 2 errors, F1 0.970 vs 0.990). CPU runtime (~5.6× slower) is omitted from the PR summary.
- **Audit strength**: Only `ours` and `transnetv2` disagreements were audited, not PySceneDetect's. The auditor is a model viewing git-ignored 320px strips, subsampled every 2–3 frames (longer spans) or 4–19 frames (clean stretches, checked with 160×90 greyscale MAD that can miss subtle grass-to-grass cuts). Any tuning of `ours` on these videos (e.g., `pulisic-bicycle-kick`) is unstated.
- **Downstream fit**: `score.py` (`score_video`) only measures hard-cut error; dissolves/stings get full TP credit for any 1-frame overlap (`±tol`) with no span-boundary metric, and unweighted F1 treats missed hard cuts identically to false splits.

*(Omitted/truncated: `audit.md` cuts off; `workflow/cuts/`, `testset/`, `corrections.json`, and strips are absent from the diff and cannot be verified.)*

### 4. What to change before merging
1. Fix `rescore.py` (`rows`, `TWICE`) to forgive at most one extra detection per sting and keep per-video dicts consistent.
2. Cache the `TransNetV2` model across videos in `run_detectors.py` and sum total seconds in `score.py`'s `ALL` row.
3. Fix `make_plan.py` false-alarm lower-bound clamping, `p["last"]` span range, and duplicate strip names.
4. Report gradual-transition span accuracy in `score.py`, and state the CI, single-video skew, CPU runtime cost, and any dev/test overlap in the PR summary.

cost: $0.2860
tokens: 21189 in, 18467 out