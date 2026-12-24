# Rotation and mirror: plan, 2026-12-24 (on disk before the first upload)

**Question:** do turned or mirrored copies of c's training pictures, with the joint names set by us, make the model better? In particular on leaning bodies and on swapped legs.

- Base: c's 253 training pictures. Validation (40) and the two test copies are c's, unchanged. Same request.
- **R:** each training picture also in three turned copies: one of +30 or -30 degrees, one of +60 or -60, one of 90, 180 or 270. They take turns through the list of file names. 253 + 759 = 1,012 pictures, one in four upright. Three copies and not all seven, so that upright bodies are not drowned.
- **M:** each training picture also mirrored, left and right names exchanged by us. 506 pictures. Kept, because the recipe has no flip and a probe says c was not shown mirrored pictures (`mirror_probe.json`).
- **RM:** c, R's copies, M's copies, and R's copies mirrored. 2,024 pictures.
- Turned copies are cut from the crop, black where there are no pixels. The canvas is set around the turned body with the original margins, so the body is always inside at its original scale. The box goes round all turned joints (also unlabelled ones, from the proposals) with the usual margin of 7% of his box height.
- `seriea_6_02803` and `seriea_3_01797` name the legs of one moment in opposite ways. Both stay as they are, in every set.
- Each of the three is trained twice. "Better" is defined in `plan_spread.md`: both trainings outside the range of c, c2, c3, c4 on the good side. The five deciding measures are those of `plan_d.md`. Leaning over 40 degrees, ankles over 10%, is read beside them for R and RM.
- One more variant on c's plain set, twice: the larger pose head, `rfpose-large`.
- **Known confound:** Roboflow counts patience in epochs, and an epoch is four or eight times as many pictures here. So R and RM also train for more steps.
