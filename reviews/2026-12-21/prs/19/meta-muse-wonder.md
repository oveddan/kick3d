1. **Verdict**: Request changes.

2. **Bugs or wrong results**

- The core deliverable is not reviewable: all eight label JSONs are omitted from the diff. Consequently the stated 122 transitions, 128 shots, per-video counts, frame ranges, and “shots plus gradual transitions cover every frame exactly once” cannot be checked.
- `make_sheets.py:strip`: a requested range lying entirely outside the video (or before decoding succeeds) makes `grid([])` index `thumbs[0]`, raising `IndexError`. An empty `got` also makes `got[min(got)]` crash. Empty ranges should be reported, not crash.
- `make_sheets.py:timeline`: an unreadable/empty video crashes at `np.hstack(cols)` instead of raising a useful error.
- `README.md`’s contact-frame comparison undermines the stated precision: three of five disagree by 4–6 frames, and another was initially off by 7. Treating all contact frames as “±6” is therefore optimistic unless rechecked frame-by-frame.

3. **Claims not supported by the method**

- “Labelling was blind” is asserted, not demonstrated. No commands/log or labelling history are provided. Moreover, one contact frame was changed after comparison with the reference; the final label for that item is therefore not blind, whatever the initial label was.
- “An audit of every detector disagreement found no wrong label” relies on material in the *next* PR and cannot support this one. Re-inspection by the same single labeller is not independent validation, especially for the six self-declared unsure transitions and dissolves acknowledged as ±2 frames.
- “No flashes and no non-logo wipes were seen” is stronger than the method: `timeline` reduces each frame to a row-average and centre column compressed to 70 px, so brief or localised events can be missed; dense sheets sample only every 5th/10th frame.
- The exact frame-indexing claim is plausible from the sequential reader, but no `info` output is supplied to verify decoded-vs-reported counts for all eight files.

4. **What to change before merging**

1. Include the JSONs and add a validator: schema, sorted non-overlapping transitions, exact coverage of `0..frames-1`, count reconciliation, and bounds checks.
2. Resolve or explicitly encode uncertainty for the six unsure transitions; do not present the set as gold without independent/adjudicated review of at least all gradual transitions.
3. Correct the blinding claim to disclose post-reference changes, and drop reliance on the unpublished audit.
4. Fix the `strip`/`timeline` empty-input crashes and publish the commands plus `info` output needed to reproduce the sheets and indexing convention.

cost: $0.0642
tokens: 3723 in, 2466 out