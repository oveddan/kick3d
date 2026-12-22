## 1. Verdict

**Request changes.**

## 2. Bugs or wrong results

- **`outline_check.py:score_picture` — person selection is misdescribed.** It passes `bodies["hand"].mean(0)`, the centroid of all hand joints, to `K.read_person`. `write_md` and `summary.md` claim selection used “the hand body's projected hip.” Those are different points and could select differently in crowded frames.
- **`outline_check.py:score_picture`/`limb_scores` — one scale for everything.** `pxm` is computed once, at the *hand* hip depth, then used for every body, limb radius and `end_cm` conversion. Joints nearer/farther than that hip — especially the kicking foot, and especially fitted/triangulated joints displaced in depth — get systematically wrong centimetre distances and wrong capsule widths. No sensitivity run is shown.
- **`limb_scores` — “cm outside the outline” is not that.** Distance is measured to the mask *grown by 2 px*; an end joint up to 2 px outside the real outline reports `0 cm`. The tables’ bracketed wording overstates precision accordingly.
- **`block_boot`/`paired` via `paired_fit_vs_hand_by` — degenerate intervals are printed as 95% CIs.** Phase subsets have 8 (upright) and 5 (ground) consecutive moments, i.e. 2 and 1 bootstrap blocks; the ground row shows `[+0.071, +0.071]`. That is a resampling artefact, not certainty. The prose caveat does not fix numbers presented in CI format.
- **`mesh_mask` — the 0.25 px check is weaker than stated.** Filling every triangle regardless of facing/depth gives a silhouette union, so IoU is defensible, but “land on the model's own 2D joints” rests on nearest-vertex distance over a dense mesh; that can be small under alignment errors that matter for limbs.

## 3. Claims not supported by the method

- **“A modest answer on arms” is still too strong.** The headline arms interval (+0.035 [+0.004, +0.069]) excludes the known pro-automatic bias the text itself discloses, and on clean masks it becomes [-0.000, +0.069]. In airborne-inverted frames — the largest phase — it is +0.006 [-0.008, +0.024]. The positive signal is concentrated in 8 consecutive upright moments.
- All conclusions remain same-camera, mask-conditioned, 2D-only; nothing here supports any 3D accuracy statement, as the file mostly acknowledges.

The provided summary is truncated after the right-foot verdict, so the sensitivity, self-occlusion and flag-list numbers in the generated file cannot be verified from this diff.

## 4. What to change before merging

1. Suppress or clearly replace CIs for subsets with fewer than ~5 blocks; never print point-identical “95%” intervals.
2. Fix the selection-point discrepancy (use hip, or correct the text) and state which SAM instance choice it affects.
3. Use per-joint depth for `pxm` in radii and `end_cm`, or add a sensitivity analysis over depth scale, `DILATE`, and radii and report whether paired signs survive.
4. Reword end-joint columns as distance outside the *dilated* outline.
5. Downgrade the arms conclusion to inconclusive/biased-upward, foregrounding the clean-mask and airborne results.
6. Before this check is used to rank bodies, rerun at least a subset with outlines not supplied as `mask_url`.

cost: $0.1238
tokens: 13876 in, 3416 out