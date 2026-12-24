**Run the 15-joint experiment. I like the configuration, but I don't buy most of the reasoning behind it.** Your biggest problem is label quality, not skeleton size.

### 1. Eyes and ears

Correctly labelled facial landmarks can provide useful auxiliary supervision for orientation. Removing their outputs doesn't prevent the backbone from recognising faces.

However, you've already established that the seven-clip dataset contains incorrect sidedness. That is a much more direct explanation for the swaps than incorrectly visible eyes and ears. The two datasets differ in too many ways to establish causality.

I'd expect dropping eyes and ears to help relative to **badly labelled** eyes and ears. Relative to correctly labelled ones, it's uncertain.

If retained, use anatomically correct occluded coordinates where reliably inferable, otherwise mask them from coordinate loss. Verify the actual loss implementation; don't assume COCO visibility conventions are respected.

### 2. Nose and neck

- **Keep nose:** pretrained, potentially useful orientation supervision, provided labels are sensible.
- **Drop neck:** unnecessary invented supervision. Derive it from shoulders downstream if needed.

### 3. Ankle initialization

**Absolutely copy the corresponding ankle.** Probably the highest-value change proposed.

Don't add fixed offsets. Foot direction varies enormously with viewpoint and kick phase. Knee-to-ankle extrapolation isn't a reliable toe predictor either.

### 4. Fewer joints

Mostly a myth here. Shared queries and features mean this isn't 20 independent learning problems. Removing noisy or conflicting supervision matters much more than removing four useful outputs.

Your limitations are:

- Pseudo-label accuracy and sidedness.
- Very little independent pose diversity (seven clips, not 281 independent examples).
- Small foot image resolution, motion blur and occlusion.
- Catastrophic forgetting of pretrained body knowledge.

### 5. Tonight's three runs

All with corrected sides, identical settings and ankle-initialized toes.

| Run | Skeleton |
|---|---|
| A | 15 — proposed configuration |
| B | 19 — stock COCO + toes |
| C | 14 — body + toes, no nose |

Evaluate on identical held-out kicks. Report **named toe error, named ankle error, side-forgiven error and swap rate**, split by front/back. Ignore aggregate mAP for this decision.

### 6. Better two-day solution

**Stock RF-DETR for body + whole-body ViTPose for toes.** Match persons and reconcile anatomical sides. You already have evidence this combination could outperform every fine-tune.

If single-model deployment is mandatory, try freezing the pretrained network and training only new toe parameters, preferably with more diverse teacher-labelled frames. Verify the architecture permits genuine isolation.

Don't sacrifice a proven body model chasing an unproven single-model solution.

cost: $0.0318
tokens: 964 in, 603 out