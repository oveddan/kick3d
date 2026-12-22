## 1. Verdict: Request changes

The main deliverable is the labelled dataset, but the JSON files are omitted from the diff. The README totals are internally consistent; the actual labels and frame-coverage invariants cannot be verified from this review.

## 2. Bugs or wrong results

- **`step1/testset/make_sheets.py` — `frames()`**: Treats every failed `cap.read()` as normal end-of-file. An unreadable video or premature decode failure can silently produce incomplete sheets. The separate `info` command prints frame counts but does not enforce agreement.
- **`make_sheets.py` — `save()`**: Ignores the return value of `cv2.imwrite()` and prints success-like output even when writing fails.
- **`make_sheets.py` — `main()` (`strip`), `grid()`**: A requested range containing no decoded frames passes an empty list to `grid()`, which raises `IndexError` at `thumbs[0]`. This also happens when other requested ranges are valid.
- **`make_sheets.py` — `main()` (`info`)**: Divides by zero if OpenCV reports zero FPS.

None of these establishes that the submitted labels are wrong.

## 3. Claims not supported by the method

- **“An audit of every detector disagreement … found no wrong label.”** The audit is outside this PR. Even if accurate, disagreement-only review cannot detect transitions missed by both the annotator and detector.
- **Boundary completeness:** Sampling every fifth or tenth frame can miss short shots. The timeline covers every frame but discards most spatial information. It does not establish exhaustive detection.
- **Independent labelling:** The initial pass is described as blind, but the README records a subsequent reference-informed contact-frame correction. Distinguish initial annotations from final adjudicated attributes.
- **Generalisation:** One video supplies 20 of 29 dissolves. Three stings and no observed flashes or non-logo wipes provide little evidence of detector performance on those categories.

## 4. What to change before merging

1. Add and run a dataset validator checking frame bounds, ordering, transition conventions, exact shot/gradual-transition coverage, uncertainty flags and README totals against all eight JSON files. Include its results.
2. Record source-video checksums so frame-index labels can be reproduced against identical footage.
3. Qualify the audit claim and document how uncertain boundaries will be scored.
4. Make decode and image-write failures explicit; handle empty strip ranges and unavailable FPS.

cost: $0.0623
tokens: 3746 in, 620 out