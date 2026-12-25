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

## Added at 14:55, before any variant was scored

- Two ranges are read side by side: the four identical trainings (c, c2, c3, c4) and the five whose data differ (run C, a, b, c, d). **"Better" means outside both on the good side, for both trainings of a variant.** Reason: the pose head trains almost the same each time on the same data, so the first range alone is likely too narrow.
- R1 was cut short when the credits ran out: its pose head stopped after 2 epochs. R3 replaces it, so R is R2 and R3. R2's pose head ended by itself (21 epochs, best at 6), but its detector ended in the same second as R1's and may have been cut.
- The mirrored / turned probe (`probe.py mirror RUN`) is run on every new model.

## Fixed number of epochs (X1, X2), written before M, RM or R3 were scored

- Pose head: 12 epochs, early stopping off. Detector: left at the defaults.
- Why 12: in the four c trainings the head's validation loss is best at epoch 5 and its score at epoch 7, and both get worse after that. In R2 the best are 4 and 6; in L they are 6 and 3 to 5. Twelve passes all of these and stops well before the 18 to 22 epochs of the default runs.
- This changes two things at once: when the training stops, and possibly how the learning rate falls, if the service scales it to the number of epochs asked for. It is not known whether the service keeps the best epoch or the last one.
- Set: the best of c, R, M, RM by the rule above. If none is better than c, the set is c.
- Trained twice, which uses trainings 13 and 14 of 14.

## RM with one epoch (E1, E2), written before the training

- Set: RM, version 6, 2,024 training pictures, unchanged. Pose head `rfpose-medium`: `epochs` 1, `early_stopping` false. So it sees 2,024 pictures; the kept c model had seen about 1,800, if the service keeps the best epoch.
- Detector: the same request as for RM1 and RM2 (`rfdetr-small`, defaults). It is trained again and differs a little each time, as in every pair here. The API can give it a starting checkpoint but has no way to reuse a finished detector untouched, so no checkpoint is set.
- What else changes: probably the learning-rate schedule. If the service scales it to the number of epochs, the rate falls within this one epoch, while c and RM stopped early in a schedule made for 100. A warm-up, if there is one, also takes a larger share. And with one epoch each picture is seen once: c saw 253 pictures seven times, this sees 253 pictures in eight versions.
- Read as: legs in the Yamal motion at RM's level = 10 or 11 of 96, or fewer; at c's level = 14 to 16; 12 or 13 = undecided. Pulisic's front view inside the identical range = 31 or fewer of 324; RM's level = 42 or more; between = undecided. Both trainings must agree.
- Legs stay, loss goes: the copies help and the loss was length. Both go: the gain was length. Both stay: the copies cause both.
