## 1. Stateless detector — sound, with conditions

This is a sensible adaptation to a stateless execution environment. Exact agreement on nine videos is good evidence, but not proof of equivalence.

- **Boundaries:** Overlap must cover the detector’s entire temporal receptive field, not just the previous frame. Assign each candidate transition to exactly one run, with sufficient context on both sides.
- **Dissolves:** Account for window rounding, lookahead, endpoint comparisons and any neighbouring-score peak selection. A window straddling a boundary must be evaluated identically to the single-pass version.
- **Minimum shot length:** Return unsuppressed candidates, convert to global frame indices, deduplicate and apply suppression once globally, using identical ordering and tie-breaking. Local suppression can irreversibly discard valid candidates.
- **Timing:** Use consistent frame timestamps; nominal FPS is insufficient for variable-frame-rate video.

Test equivalence across deliberately shifted run boundaries, particularly around closely spaced cuts and dissolves.

## 2. Hosted block state — report a contract gap

Statelessness is reasonable for remote execution. **Silent behavioural divergence between local and hosted execution is worth reporting**, but isn't necessarily a defect unless persistence is promised.

Say “source inspection indicates” rather than claiming a reproduced hosted failure.

Ask for an explicit block-lifecycle contract, a documented stateless execution mode for local testing, and ideally a supported mechanism for temporal context. Don't ask maintainers to guarantee persistent Python instances.

## 3. Patch — useful prototype, not merge-ready

- **API:** This isn't a new input type; it overloads existing image inputs with a video reference. Define an explicit `WorkflowVideo` or a documented video-source adapter. Avoid mutating caller-owned runtime parameters.
- **Memory:** At 1080p/30 FPS, 4 GiB holds roughly 23 seconds of BGR frames. The cap excludes metadata, downstream copies, decoder buffers and concurrent requests. Bounded streaming is preferable.
- **Correctness:** Decode failure is indistinguishable from EOF, allowing silent truncation. Validate finite positive FPS; don't fabricate timestamps from 30 FPS. Preserve presentation timestamps where possible. Reject boolean widths.
- **Security:** Keep paths restricted to trusted local execution. Hosted execution should accept managed upload references or controlled URL ingestion with access restrictions, resource limits and isolated decoding. Don't expose filesystem paths as video identifiers.
- **Tests:** Add corrupt/truncated files, unknown FPS, variable frame rates, multiple inputs with incompatible batch sizes, resource limits, metadata propagation, and actual end-to-end batch-reducing block execution.

**Prefer a bounded frame-window abstraction for a per-frame engine.** Define stream identity, ordering, resets, lookahead and end-of-stream flushing. Video ingestion is a separate, complementary feature.

## 4. Before approaching maintainers

Lead with the reproducible local example and lifecycle question. Separate the detector demonstration from the engine proposal.

Label JPEG results as simulation, not hosted validation. Present the unseen-video result as preliminary, not evidence of generalisation. Drop “blocks need no change” until integration tests establish it.

Submit a design discussion before a PR implementing whole-video materialisation.

cost: $0.0528
tokens: 2640 in, 660 out