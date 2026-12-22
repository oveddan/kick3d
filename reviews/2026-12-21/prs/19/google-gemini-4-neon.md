1. **Verdict**: Request changes.

2. **Bugs or wrong results**
- `step1/testset/make_sheets.py` (`main` `timeline`, `save`): writes the 1-pixel-per-frame timeline as JPEG quality 88. 8×8 DCT blocks and chroma subsampling smear neighbouring frames together, obscuring 1-frame events and short/faint dissolves.
- `step1/testset/make_sheets.py` (`main` `strip`, `grid`): an out-of-range frame passes `[]` to `grid()`, raising `IndexError` on `thumbs[0]`. When `int(lo) < a.pad` with `--every > 1`, starting `range(lo, ...)` negative shifts stride alignment, potentially skipping frame 0 or the target frame.
- `step1/testset/make_sheets.py` (`frames`, `main` `info`): `frames()` never checks `cap.isOpened()` or calls `cap.release()`; an unreadable file yields 0 frames and crashes `info` with `ZeroDivisionError` (`n / fps`).
- **Omitted files**: the eight `<video_id>.json` label files are absent from the diff, so I cannot verify their schema, label values, or README count and coverage invariants.

3. **Claims not supported by the method**
- *"An audit of every detector disagreement (in the next pull request) found no wrong label."* That audit is outside this PR. Disagreement-only audits miss shared false negatives and boundary biases, do not check shot attributes (`kind`, `framing`, `slow_motion`, `contact_frame`), and overstate precision given 6 unsure transitions and ±2 / ±6 frame uncertainty.
- *"no detector output or reference list was read until the labels were written."* README later notes Pulisic's second `contact_frame` was edited from 2671 to 2664 after reading the reference list, so the final labels are not strictly independent.
- Relying on `timeline` to catch missed dissolves is weakened by inspecting only row averages plus the centre column and JPEG-compressing 1px columns.
- No video checksums appear in the README (cannot tell if present in omitted JSONs) to guarantee identical inputs and decode order across machines.

4. **What to change before merging**
1. Add a validation script/test checking all eight JSONs against README invariants (exact partition of `0..frames-1`, `first == last` for cuts, `contact_frame` inside its shot, counts matching the README table).
2. Qualify the "no wrong label" claim to what a disagreement audit actually supports, and mention the post-reference Pulisic edit under Method.
3. In `make_sheets.py`, save `timeline` as lossless PNG, clamp `strip` `lo >= 0`, and handle empty ranges and unopened captures cleanly.
4. Record SHA-256 hashes of the eight source videos (in JSON or README) and verify `sheets/` is git-ignored (not visible in this diff).

cost: $0.1536
tokens: 4406 in, 9802 out