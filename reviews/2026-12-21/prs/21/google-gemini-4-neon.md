### 1. Verdict
**Request changes.**

### 2. Bugs or wrong results
- **`step1/pick/rank.py` (`matches`, `evaluate`)**: `matches()` checks `overlap > 0.5 * min(len(row), len(t))`, which `evaluate()` also uses to filter `false_candidates`. Using `min` instead of IoU lets an under-segmented shot spanning a true shot plus unrelated footage score full recall with 0 false candidates, and excuses all over-segmented fragments of a true shot from `false_candidates`.
- **`step1/pick/rank.py` (`judge`)**: Multi-model `best` maximizes `(contact_tile is not None, verdict["confidence"])`, ignoring acceptance; a confident rejection can overwrite another model's `kind`, `shows_main_action`, `contact_frame`, and emit a false `note`. Also, if refine explicitly returns `contact_tile: null` (`contact_frame: None`), `judge()` silently falls back to the coarse 6-tile frame.
- **`step1/pick/label_shots.py` (`main_numbers`, `to_refine`) vs `rank.py` (`shows_main`, `confident_no`)**: `--refine-contact` only refines `shows_main_action=True` shots, skipping `main_shots` with `shows_main_action=False` and shots rescued into the shortlist by `confident_no()`.
- **`step1/pick/common.py` (`inclusive_ranges`)**: Guessing exclusive ends from `a["end"] == b["start"]` silently shifts `end` by 1 on exclusive files with gaps or 1 shot, or inclusive files sharing a boundary frame.
- **`step1/pick/contact_sheets.py` (`grab`)**: `max(wanted)` raises `ValueError` on 0 shots; unchecked `cap.retrieve()` causes `KeyError` on truncated decodes.
- **`step1/pick/label_shots.py` (`run_job`)**: Consolidation's `asked()` is outside `try/except Stop`, losing prior failed-shot counts in `left` if `Stop` fires there.

### 3. Claims not supported by the method
- **"81 of 81, no false candidates, on eight videos"**: Cannot be audited from this diff (outputs and `step1/testset` are omitted; `VIDEOS` has only 2 entries) and omits whether shots came from `--shots cuts` or ground-truth `--shots testset`, and which model ran.
- **Recall bias and in-sample tuning**: `confident_no()` keeps any shot with `kick_visible`, `contact_tile`, or high green/lines + play kind, so 0 false candidates implies the 8 videos lack non-main-action kicks. Prompts (`"overhead kick"`, `"unusual kick"`) and thresholds are tuned on the scored test set. `CONSOLIDATE_PROMPT` and `check_consolidation()` enforce one `main_cluster`, conflicting with multi-goal videos.
- **"Rehearsal 23 of 23"**: Mocks HTTP and `refine_sheet`; never tests `contact_sheets.py`, `rank.py:evaluate()`, or `tools/keyhelper` (not in diff).

### 4. What to change before merging
1. Fix `rank.py:matches()`/`evaluate()` to use IoU and one-to-one matching.
2. Script and record the 8-video evaluation (`cuts` vs `testset`, model IDs), remove video-specific prompt hints, and separate dev tuning from test scoring.
3. Fix `rank.py:judge()` multi-model selection and `None` refine fallback; align `label_shots.py:main_numbers()` with `rank.py`'s kept shots.
4. Replace `inclusive_ranges()` with an explicit range convention, guard `grab()` on empty/short reads, and catch `Stop` around consolidation in `run_job()`.

cost: $0.3631
tokens: 22505 in, 19704 out