## 1. Verdict: **Request changes**

The experiment supports a narrower conclusion than the one stated. There are also correctness and reproducibility issues in the evaluation.

## 2. Bugs or wrong results

- **`analyse.py`, `load()` and `main()` — wrong-person scoring.** F always selects the highest-overlap person, even when the target is absent. The summary explicitly identifies four such pictures, yet their errors enter the foot medians and side-effect statistics. These measure identification failure, not pose accuracy.
- **`analyse.py`, `main()` — ambiguous reprojection table.** The header specifies live, side, front, but rows iterate over available dictionary values without placeholders. F at −4, for example, reports two pairs without indicating which camera is missing.
- **`prep.py`, `main()` — potentially incorrect F crop metadata.** The crop origin is clamped at zero, but the right and bottom boundaries are not clamped to frame dimensions. NumPy silently truncates the image while `crop` and `sent` still describe a full square. Whether this affected these pictures cannot be verified from the diff.
- **`send.py`, `one()` — mask conditions are not enforced.** Missing masks silently turn B–E into unmasked calls; a stale mask silently turns F into a masked call.
- **`send.py`, `one()` — the advertised hard spending cap is not durable.** Reservations exist only in memory until the response returns. Interruption after submission or concurrent script instances can exceed the cap.

## 3. Claims not supported by the method

- **“The model fails on the blurred leg itself.”** Failure to recover the foot after expanding the mask does not isolate blur from occlusion, pose ambiguity, or model limitations.
- The oracle’s pooled median includes pictures where A already covers the boot. It does not directly quantify the effect of restoring omitted boots.
- E was tuned against visible marks on the evaluation pictures. Its front-view improvement is exploratory, not independent validation.
- F changes both crop and mask, so it cannot isolate the effect of removing the mask.

## 4. What to change before merging

1. Separate missed detections from pose errors; regenerate F statistics and label missing camera entries.
2. Report paired A–D changes specifically for omitted boots, with reproducible signed mark-to-mask distances. Narrow the causal conclusion.
3. Enforce variant mask requirements and validate actual crop dimensions.
4. Persist spending reservations before submission or qualify the cap as process-local.

The omitted model answers and truncated summary prevent independent verification of the reported measurements.

cost: $0.1480
tokens: 12652 in, 536 out