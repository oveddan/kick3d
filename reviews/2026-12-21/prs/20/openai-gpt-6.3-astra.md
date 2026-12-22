## 1. Verdict: **Request changes**

The benchmark can silently reuse stale predictions or score incomplete decodes. The audit also has a scoring bug in its alternative conventions.

## 2. Bugs or wrong results

- **`step1/bench/run_detectors.py` — `main()`**: `--skip-done` checks only whether the prediction file exists. Changing the video, detector implementation, dependencies or settings leaves old predictions eligible for scoring. The recommended reproduction command therefore does not guarantee reproduction of the current code.
- **`step1/bench/run_detectors.py` — `read_frames()`, `main()`**: Any failed `cap.read()` is treated as normal EOF. A truncated decode can produce a successful prediction file, with subsequent labelled transitions counted as misses. The reported frame count comes from metadata, not necessarily the decoded sequence.
- **`step1/audit/rescore.py` — `rows()`**: The convention allowing a second detection inside the logo sting forgives **every** false alarm starting inside it, not just one. It also changes `fp` without updating `false_alarms`, precision or F1 in the returned video result. `total()` recomputes pooled metrics, but the individual records remain inconsistent.
- **`step1/bench/score.py` — `score_video()`**: Matching required labels before optional labels can create avoidable false alarms. With tolerance 2, required cut 100, optional cut 103 and predictions 98 and 101, the scorer assigns 101 to 100 and penalizes 98. Assigning 98 to 100 and 101 to 103 satisfies both.

## 3. Claims not supported by the method

- **“No label is wrong”** exceeds the evidence: 33 of 122 labels were inspected. Agreement cannot exclude shared mistakes.
- **“Every disagreement”** covers only two of four benchmarked detectors.
- **“Default settings”** obscures custom TransNetV2 postprocessing, particularly the two-frame hard-cut rule.
- The ranking is descriptive of eight videos. The reported bootstrap interval includes zero.

The omitted predictions, labels and image strips prevent independent verification of the reported scores and visual verdicts. The audit text is also truncated.

## 4. What to change before merging

1. Validate cached predictions against input and implementation fingerprints; reject incomplete decodes and mismatched label frame counts.
2. Fix optional matching and the logo exception; add regression tests for both.
3. Regenerate results from a clean run.
4. Narrow the audit conclusions and document detector-specific postprocessing explicitly.

cost: $0.2117
tokens: 18153 in, 754 out