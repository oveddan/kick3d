## 1. Verdict
**Request changes.**

## 2. Bugs or wrong results
- `step1/pick/common.py:inclusive_ranges()` guesses segmentation format from *any* adjacent `end == next.start`, then decrements **every** shot's `end`, including the last. One coincidental/touching boundary corrupts all boundaries (and may remove a contact frame). It is used both to build sheets and to load truth in `rank.py:truth_for()`, so errors can be self-consistent rather than scored.
- `step1/pick/rank.py:evaluate()` counts a kept shot as *not* false if it either contains a true contact **or** merely >50%-overlaps a true shot (`matches(..., (t[0], t[1], None))`), while “found” requires the contact. Extra overlapping candidates therefore vanish from `false_candidates` — the exact quantity claimed as zero.
- Same function: duplicate kept rows matching one true shot each add a `contact_errors` entry; kept matches with `contact_frame=None` add none. `median_abs_contact_error_frames` is over a self-selected subset, not over found shots.
- `step1/pick/label_shots.py:check_consolidation()` never checks shots repeated across clusters or `main_cluster` matching the shots it labels `replay_main_action`; `rank.py:shows_main()` then ORs cluster membership with the verdict, so inconsistent consolidation output silently changes the shortlist.

## 3. Claims not supported by the method
- **“81 of 81, no false candidates, on eight videos” is not auditable or held-out here.** Outputs/testset are excluded, `VIDEOS` names only two videos, and the PR is *stacked on the test set it is scored against*. Worse, `contact_sheets.py --shots testset` can build the candidate shots from the same file `rank.py` scores against — then recall is conditional on oracle segmentation, not end-to-end detection from `cuts`. Prompts and hand-set weights in `label_shots.py`/`rank.py` (`SURE`, `KICK_FLOOR`, `PICTURE_HIGH`, …) have no shown frozen split.
- The consolidation prompt **assumes one main action** per video, so multi-goal grouping (the open #4 item) is structurally untested, not solved.
- **Rehearsal 23/23** uses a fake server returning canned, prompt-keyed perfect JSON. It tests plumbing, resume, cap and key handling only — zero evidence about vision accuracy.
- Contact frame remains the nearest of 6 spread tiles unless `--refine-contact` was run; no coverage/error rate is shown for it.

## 4. What to change before merging
1. Fix `evaluate()`’s false-candidate and contact-error definitions; report per-video kept/missed/false counts.
2. State the shot source for the headline run; score an end-to-end `cuts` run, and re-score with prompts/weights frozen before seeing these videos (or label the result as training-set fit).
3. Replace the `inclusive_ranges` heuristic with an explicit per-file format flag.
4. Publish the per-video score table underlying 81/81 from the actual artifacts.

cost: $0.1467
tokens: 19650 in, 3424 out