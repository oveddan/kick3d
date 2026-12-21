## 1. Order: A first, then a modified B

**Train on A now, but treat it as a pilot, not a production model.** Free training credits make this worthwhile. It establishes whether the platform, skeleton definition, annotation format and training recipe work, and whether fine-tuning transfers at all.

193 pictures are not 193 independent examples. Expect substantial overfitting to appearance, camera geometry and action. Nevertheless, even negative transfer versus a pretrained stock model is useful information.

I disagree with B's premise that generating more labels is necessarily the next bottleneck. The automatic chain's reported accuracy is agreement with an imperfect reference, not independent accuracy. Establish evaluation quality before scaling annotation.

I wouldn't choose C as framed. Launch training, then spend the unattended training time improving evaluation rather than generating more training data.

## 2. Evaluation: useful, but not yet trustworthy

Keep B entirely held out. Its camera problems need not invalidate **2D** evaluation.

Minimum protocol:

- Freeze the 61 images and define joint locations, visibility rules and left/right conventions.
- Obtain a second independent annotation pass, blind to the first.
- Personally review ten images: five stratified across shots and action phases, five with the largest annotation disagreements. Correct all joints in those images.
- Flag unresolved disagreements elsewhere as uncertain; report coverage alongside accuracy.
- Report PCK at 5% and 10% of player height, per-joint results, and separate results on the ten reviewed images.

Compare stock and fine-tuned models on identical crops and shared anatomical landmarks. Report toes separately if the stock skeleton lacks them. Don't claim football-wide generalisation from one held-out kick.

## 3. Training labels

Use **hand-guided projections for A initially**, correcting obvious errors. For subsequent clips, prefer robust multi-view fitting and reprojection once calibration and synchronisation pass checks.

Use raw single-view predictions as independent evidence, not unquestioned truth. Filter using:

- Cross-view reprojection residuals and triangulation geometry.
- Left/right consistency, limb lengths and temporal discontinuities.
- Visibility, blur and segmentation agreement.

Mask unreliable individual joints from the loss where supported. Don't silently turn smooth interpolations into confident labels. Resolve licensing before incorporating generated labels into a releasable model.

## 4. Crops versus frames

Use single-player crops initially, with variable padding and scale augmentation. Players at 60–180 pixels lose detail under whole-frame resizing. Include overlapping-player cases and use equivalent target selection at inference. Move to fully annotated tiles if multi-player detection becomes a requirement.

## 5. Best two-day result

**A credible cross-match comparison of stock, A-fine-tuned and hosted mesh predictions against independently checked B labels**, including kicking-foot failures around contact. That would directly inform whether to invest next in training, annotation or multi-view reconstruction.

cost: $0.0307