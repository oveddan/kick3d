## 1. Verdict

**Request changes.** The outline comparison is usable as a diagnostic, but some reported measurements and uncertainty estimates are misleading.

## 2. Bugs or wrong results

- **`checks/outline/outline_check.py` — `limb_scores`:** For endpoints outside the crop, the code adds the distance to the clipped point to that point’s distance from the mask. This is generally an upper bound, not the shortest distance to the mask. It can overstate endpoint errors.
- **`score_picture`, `main`, `write_md`:** The reported worst reprojection error of 0.011 px is the maximum of per-picture **medians**, not the maximum joint error. Individual joints can have substantially larger errors.
- **`block_boot`:** The ground subset contains exactly one block. Every bootstrap replicate is identical, producing meaningless zero-width 95% intervals. Upright has only two blocks. The warning in the summary does not make these valid uncertainty estimates.
- **`main`, `write_md`:** The foot verdict, several numerical observations, picture counts and mesh availability claims are hard-coded. Regeneration against changed inputs can silently produce prose contradicting the computed tables.

## 3. Claims not supported by the method

- The arm result measures agreement with a reused input mask, not improved anatomical accuracy. After excluding doubtful masks, the forearm interval includes zero. During the airborne phase, the estimated improvement is only 0.013.
- Endpoint distances in centimetres are approximate picture-plane equivalents using the reference hip’s depth, not physical joint errors. They also measure distance from the **dilated** outline, not the original outline.
- `coverage` uses an additional 3 px dilation of the rendered figure. The summary does not disclose this tolerance.
- Projected forearm overlap is not evidence of actual occlusion: `score_picture` does not establish depth ordering. The claimed lower bound on self-occlusion is unsupported.

## 4. What to change before merging

1. Correct out-of-crop distance calculations using a padded distance transform or nearest-mask-point distances. Add synthetic boundary tests.
2. Report actual maximum reprojection errors alongside medians; label distance units and all mask tolerances explicitly.
3. Suppress intervals for subsets with insufficient independent blocks; report block counts.
4. Generate numerical claims from computed results or assert that fixed observations still hold.
5. Rename self-occlusion to projected overlap and restrict conclusions to silhouette agreement.

The supplied summary is truncated, so I cannot verify its remaining generated results.

cost: $0.1633
tokens: 14013 in, 580 out