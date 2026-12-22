**Verdict: request changes.**

**Bugs or wrong results**

- `camera/flow/flow_camera.py:carry_lever()` and `camera/flow/test_translation.py:pair()`: “background/stands” points are selected as pixels above the *median* grass row (`np.percentile(np.nonzero(m)[0], 0.5)-15`), not above the top of the grass. Half the grass can satisfy this. Those finite-depth points are then treated as being at infinity, so grass parallax can be misread as camera translation. This directly contaminates the 0.7 m lever estimate and everything derived from it.
- `flow_camera.py:carry()`: the “longest links first” logic does not do what the summary says. For most non-aligned frames it falls back to 1-frame links from the previous frame (e.g. in a 1/5/25 skip schedule, frames that are not multiples of 5). `path()` implements the advertised decomposition but is never used. `carry_lever()` has the same grid logic.
- `flow_camera.py:spread_corners()`: if every cell is skipped, `np.concatenate(out)` raises on an empty list instead of returning no points. A textureless/fully masked frame crashes tracking rather than producing an empty/lost link.
- `flow_camera.py:Links.H()`: `cv2.findHomography(...)[0]` is dereferenced without a `None` check; `Links.get()` silently proceeds without `H0` when chained single-step links fail.
- `flow_camera.py:blend()/carry_gap()`: frames present in only one direction are silently emitted unblended, and frames lost by `carry()` are silently absent, despite “fill every frame” wording. Lost-frame counts are not carried into the headline tables in the summary.

**Claims not supported by the method**

- “0.1–0.4 px over 50-frame gaps” is agreement with other line/SIFT-based solves, not accuracy against ground truth; the summary itself notes Pulisic shares registration information. The 12 gap placements per row overlap, so medians/p90/max are not 12 independent trials.
- The pitch-level conclusion that stored cameras are “uncertain by about 5–20 px” rests on the suspect lever/flow inference plus disagreement between two solves anchored partly on admittedly corrupted features. Consistency of forward/backward carries is not correctness, as noted, so the quantitative range is not established.
- Test 3 does not test anchoring the tight shot: no lines were marked and no solve was run. “Anchoring looks feasible” is visual speculation. Likewise, using one-step flow/solve disagreement to flag bad frames is shown on essentially one frame, with no threshold or false-positive rate.

**What to change before merging**

1. Fix background selection in `pair()`/`carry_lever()`, then rerun translation, lever, clean-solve and pitch-level carry results; withdraw or re-derive the 0.7 m / 5–20 px claims.
2. Make `carry()`/`carry_lever()` implement the stated longest-link decomposition or correct the method description; handle empty corners, failed homographies, and report lost frames explicitly.
3. Retitle headline numbers as agreement with reference solves, disclose overlapping placements, and add at least one validation not derived from the same solves/flow (held-out marked lines on carried-only frames would do).
4. Remove Test 3’s feasibility/kick-timing claims, or actually mark and solve the proposed anchors.

cost: $0.1744
tokens: 22350 in, 4252 out