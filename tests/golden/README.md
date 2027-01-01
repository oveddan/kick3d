# Golden tests

They record what the code answered BEFORE the readability refactor (git `d28-all`) and check that
the code in this repository still answers the same: the same keys, texts, types and numbers to the
last bit, and missing numbers in the same places. They say nothing about whether an answer is right.

    pipeline/workflow/.venv/bin/python -B -m pytest tests/golden -q -W ignore

Stored runs, videos, keys and a network are not needed; any attempt to reach a network fails.

## Reading a failure

- `DIFFERENT RESULT in ...`: the code answers something else. The first few places are listed.
- `NAME LOOKUP: ...`: a private function was renamed or moved. Enter its new place in `RENAMED` in
  `names.py`. The refactored `pipeline/passer/` changed more than names: see `passer_today.py`,
  which finds moved functions by itself.
- `error-path, advisory` (marker `advisory`): what happens when something fails. A difference there
  is a judgment call. Leave these out with `-m "not advisory"`.

A tuple may become a NamedTuple with the same values. A list may not become a tuple, an int not a
float, and a numpy number keeps its type. The order of dictionary keys is not compared.

## What is there

| file | what it does |
|---|---|
| `test_golden_calls.py` | single calls of functions of `pipeline/live/body3d.py`, `sequence.py`, `ball.py` |
| `test_golden_scenarios.py` | every scenario of the `*_scenarios.py` files |
| `test_golden_scene_files.py` | two whole scenes to the byte; skipped without the stored results |
| `passer_today.py` | the original functions of `pipeline/passer/` in terms of the refactored ones |
| `live_today.py` | the same for four functions of `pipeline/live/body3d.py` and `pipeline/live/sequence.py` |
| `test_golden_fixtures.py` | the fixtures are complete, small, and hold nothing private |
| `names.py` | where each pinned function lives |
| `codec.py` | Python values to JSON and back without loss, and the comparison |
| `refusal_scenarios.py` | steps that refuse, and what their callers make of it |
| `missing_number_scenarios.py` | what NaN and an empty row do to comparisons in the ball and the motion |
| `record.py` | makes `fixtures/` again from the original code |

`fixtures/inputs.jsonl` is what goes in, `fixtures/calls.jsonl` and `fixtures/answers.jsonl` what
came out. Each line is one fixture, `[name, content]`, sorted by name.

## What was sampled

- **3D code and hosted blocks:** one stored kick of each of the seven clips, and the Serie A run in
  which motion and ball were refused (`20261228-120005-ebd9dc`). Two people a picture and at
  most four views (six in the failing run) are kept, and cameras are rounded to nine decimals. Of
  each function up to three calls of the replayed chain are
  kept (the 1st, 5th, 40th or 300th in a kick), if they are short enough.
- **`build` and `place`:** whole runs on made-up pictures that carry their frame number. The models
  and the background following answer from the stored kick. The toes are made up.
- **Chain runner:** whole runs of the De Bruyne and the failing Serie A story, with calls that
  fail, with the hosted cut finder, and once with real threads. Pinned are every request with its
  inputs, their order, and every file written. Long texts are kept as length and hash.
- **Laptop blocks:** made-up films of three sizes, two stored views.
- **`pipeline/passer/` and the ball track:** the stored numbers of one Serie A goal. People in several views
  are made up round four stored camera places. Of `broken`, `offsets` and
  `flight_check` only the values a caller reads are pinned; the refactor dropped the others.
- **Refusals:** motion, body, ball and the scripts of `pipeline/passer/` with an answer that lacks joints,
  times or foot speed: from flawed copies of one kick, and from made-up refusals. The step itself
  is checked first, then whoever called it.
- **Contact comparisons:** the stored answers for Pulisic and Ronaldo, the first six eval cases,
  and a pretend eval service. Definitions are compared without the text of their Python blocks.

Clock readings are replaced or left out. The thread pool of the runner works at once, so that orders
are fixed; with real threads only counts and results are pinned. `build` in `sequence.py` has threads
of its own: the notes under `stopped` are sorted. Nothing here is random. The hashes of JPEGs depend on the installed OpenCV, and the last bits of
sums on numpy and the processor. Only on an Apple M5 Max, which answers as recorded, are numbers compared to the last bit.
On other machines, other Macs too, they may differ by one part in a million of their size, or by 1e-13 near zero (`codec.py`), and the recordings listed in `conftest.py` under
`DIFFERENT_ELSEWHERE`, mostly hashes, are expected to differ. To check those too on another machine, record again there from `d28-all` first.
So a real change in the listed ones is noticed only on an M5 Max, not by the checks on GitHub. The last lines of a test run say which comparison was used,
also when the name of a Mac's chip could not be read: then it is the lenient one.

## What is not covered

- Anything that needs footage or a real model: following the background, the painted lines, the
  camera solvers in `pipeline/live/cam`, joints from pictures, and the size of the ball in a picture.
- In `pipeline/passer/`: scripts that only read films, ask models or draw (`collect.py`, `read_*.py`, the
  page and sheet makers), and every `main`. Also `clocks.py` and `flight_fit.py`.
- `experiments/contact/contact_frame/decision_series/wide.py` and the `one` of `crops.py`; `one` of `experiments/contact/evals/contact/build_cases.py`.
- `pipeline/workflows_hosted/video`, and the answers of the real eval service.
- The Python blocks inside the real Workflow engine: `tests/test_workflow_*.py` does that.
- The hints in this folder were not checked by a tool.

## Recording again

    git worktree add FOLDER d28-all
    pipeline/workflow/.venv/bin/python -B tests/golden/record.py --source FOLDER --data REPOSITORY

`REPOSITORY` is a checkout that has the stored runs that are not in git. Record from the original
code only. After a wanted change of behaviour, record from a commit that has just that change, and
read the difference of the fixtures.
