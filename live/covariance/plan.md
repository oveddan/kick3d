# Plan, fixed on 2026-12-24 before any score of this test was seen

**Which model.** Run C (`3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1`) needs its weights here; that call is not approved yet. Until it is, everything runs with the
**stock** RF-DETR keypoint model (`rfdetr` package, local). The same files then run for run C without a change of settings.

**Same answers in every arm.** One local model answers each crop once. All arms use those joints; only what is done with the covariance differs.

## Units
1. Same picture enlarged 2x: a covariance in pixels grows 4x, box fraction unchanged.
2. Same person, more background round him (box fraction falls, person the same size in pixels): in pixels it should not change. If it grows as 1 / (box area / image area), it is per unit of box area.
Rule: whichever scaling is the more constant over test 2 is used everywhere. (Result, stock: multiply by box area / image area. `units_stock.json`.)

## (a) Honest?
Truth: 36 hand-marked Pulisic pictures (ankles; no model toes), and the person-checked pictures. Spread = sqrt(mean of the two variances), % of his height. Miss in the same unit.
- Rank correlation (Spearman), spread against miss; the same for 1 - confidence.
- Share of misses inside the 1-sigma and 2-sigma ellipse (honest: 39 % and 86 %).
- Kicking ankle within 6 pictures of contact against planted ankle. Wrong leg: nearer to the marked other ankle; its spread against that of right ones.
- 90 % ranges by drawing whole pictures again.

## Settings for (b), (c), (d)
- S = covariance in the picture + (3 cm at the player)^2 on both axes. 3 cm = `sequence.TRUSTED`: cameras and timing are not perfect, so no joint is trusted beyond that.
- Miss of a joint: r' S^-1 r in the picture. Gating (15 cm) and the softening of far-off views stay as they are.

| arm | what changes |
|---|---|
| plain | nothing: the present code |
| cov | the last least-squares step of each joint uses S^-1 in place of the scalar weight; the scalar part kept is the camera's score |
| cov-all | cov, and the scalar weights that choose between points and namings are multiplied by 9 / (9 + spread^2), spread in cm |
| flat | as cov, but with every covariance zero, so all views count the same but for the camera's score. cov against flat is the covariance alone; plain against flat is only the change of solver |
| shuffled | cov, with the covariances dealt out at random among the joints of that picture (3 seeds): if this is as good, the numbers say nothing |
| drop | a view's joint whose larger sigma is over 10 cm at the player is not used (its weight falls below the limit), otherwise plain |

- In the motion: `--sides window` in every arm. The settling of sides is not touched except through the weights of cov-all and drop.
- Verdict on "helps": Pulisic against the hand-marked body, all 12 joints and the kicking ankle; elsewhere only internal signs (verdict, doubtful joints, miss, limb drift). No truth in 3D on the other clips.
- In the motion every arm starts from the plain arm's contact body, so only the motion differs.
- Nothing is chosen on Lamine Yamal.

## Changes after the plan
- 2026-12-24, stock run, after seeing the contact scores and one motion clip (Pulisic, hand-solved cameras): the other clips' motions get 5 arms, not 8 (no cov-all, one shuffle), to stay under 20 minutes of compute. No setting changed.
- A counting bug was fixed after the first look at (a): "moved by a person" had also counted joints a person only confirmed.
