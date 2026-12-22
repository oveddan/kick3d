## 1. Verdict: **Request changes**

The scoring method can report perfect recall and zero false candidates without correctly identifying individual action shots. Cached answers can also contaminate subsequent evaluations.

## 2. Bugs or wrong results

- **`step1/pick/rank.py` — `matches()`, `evaluate()`**: Matching is many-to-many. One long candidate containing multiple true contacts earns multiple hits. Conversely, multiple fragments of one true shot can all escape being counted as false candidates. A fragment missing the known contact can count as neither a hit nor a false candidate because the false-positive check falls back to overlap.
- **`step1/pick/rank.py` — `truth_for()`, `rank()`**: A valid test video containing zero main-action shots falls back to the built-in list or receives no evaluation. False positives on negative-only videos therefore go unmeasured.
- **`step1/pick/label_shots.py` — `plan()`, `run_job()`; `rank.py` — `for_shot()`**: Invalidated labels remain in storage. If relabelling fails, consolidation can consume the old description. Ranking accepts cached facts by frame range without checking the current image or prompt fingerprint.
- **`step1/pick/label_shots.py` — `main_numbers()`, `check_consolidation()`**: Refinement uses `shows_main_action` alone, whereas ranking also accepts main-cluster membership. Contradictory verdicts pass validation, so a shot ranked as main can be skipped during refinement.
- **`step1/pick/label_shots.py` — `Client.chat()`**: The spending cap is not hard. Reservations use estimated or historical costs; a more expensive response can exceed the cap.

## 3. Claims not supported by the method

- **81/81, zero false candidates** measures shortlist coverage under permissive matching, not one-to-one shot identification, correct replay grouping, or contact accuracy.
- Scoring on the development test set does not establish generalization. Using `--shots testset` would additionally bypass cut detection; the reported run's input mode is not shown.
- **23/23 rehearsal** tests mocked responses, not visual recognition. The omitted model answers and generated results prevent independent verification of the reported scores.

## 4. What to change before merging

1. Implement one-to-one matching, count unmatched candidates, and score negative-only videos.
2. Reject stale cached inputs throughout consolidation and ranking.
3. Validate cluster consistency and share one main-action predicate.
4. Recompute results on held-out videos, reporting shot source, contact prediction coverage, and errors.
5. Document the cap as approximate or enforce conservative upper bounds.

cost: $0.2216
tokens: 19645 in, 629 out