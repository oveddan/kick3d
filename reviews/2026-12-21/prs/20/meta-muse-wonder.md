**Verdict: Request changes.**

**Bugs or wrong results**

- `step1/bench/score.py:score_video`/`match`: matching allows any prediction whose span overlaps the tolerance-widened label. For long dissolves/stings, a prediction at either edge can count as exact detection. Reported “cut error 0.00” only covers matched hard cuts, not these span matches.
- `step1/audit/rescore.py:rows`: always passes `("optional",)` to `score_video`, even for `original` and `audited`. That silently makes any pre-existing `optional` labels neither misses nor false alarms, so those variants are not necessarily rescored under the stated original rules. The extra manual FP subtraction for `TWICE` in the same function also bypasses one-to-one matching and can diverge if the span contains already-matched or multiple predictions.
- `step1/audit/make_plan.py`: the “no label/no detection” stretches are constructed after excluding every label and every detector prediction. By construction they cannot reveal transitions missed by all detectors except inside sampled gaps; `make_strips.py` then subsamples gaps at every 4th–19th frame. This cannot support a broad “no missed labels” conclusion.
- `step1/audit/make_strips.py`: frames requested before 0 or missing after failed decode are silently skipped (`f not in got: continue`), so a strip can omit the decisive boundary frame without failing.

**Claims not supported by the method**

- “No label is wrong” and “detector right: 0” rest on git-ignored strips, plus excluded generated files (`plan.json`, `measures.json`, predictions, `corrections.json/rescored.json` are not reviewable here). The auditor is admittedly a model viewing small tiles and may share the labeller’s blind spots.
- “Ranking holds” is too strong: the audit’s own bootstrap interval for the F1 gap is `-0.005 to +0.105` over only 8 videos, crossing zero. “Stacked on the test set” also means `ours` may be tuned to this set; TransNetV2 threshold sweep in `rescore.py` is explicitly test-set-fitted and must not be used as evidence.
- The sample of 15 agreed transitions is conditioned on all four detectors finding them and, as stated, contains no dissolves. It cannot validate dissolve labels generally.

**What to change before merging**

1. Commit or otherwise make reviewable the audit evidence, corrections, predictions, and rescoring outputs; regenerate all tables from those committed inputs.
2. Fix `rescore.py` so only the neutral-conventions variant ignores `optional` labels; implement the Pulisic convention through scoring, not manual FP subtraction.
3. Retitle claims: report ranking as point-estimate only, state bootstrap CI crossing zero, and confine “no label wrong” to inspected disagreements.
4. Add tests for `score.py` span/tolerance edge cases and for `rescore.py` convention handling. The diff is too truncated to judge the truncated tail of `audit.md` or the external `workflow/cuts` implementation used by `run_detectors.py:run_ours`.

cost: $0.1297
tokens: 18071 in, 2872 out