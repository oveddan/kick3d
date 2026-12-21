## Verdict

**Make the automatic chain the main engineering path, the hand-guided body the frozen reference, and the trained 2D model a challenger.** Your new findings change my earlier recommendation: training is still worth starting immediately, but it is no longer on the critical path to demonstrating 3D recovery.

## 1. Order and parallelism

Start six independent jobs now:

| Stream | Immediate assignment | Dependency |
|---|---|---|
| W1 | Finish fitting; compare raw versus fitted errors, including worst frames. | None |
| W2 | Train the 193-crop pilot; freeze predictions on B. | W3 before scoring |
| W3 | Blind second annotation, disagreement review, human audit. | None |
| W4 | Diagnose B's timing and camera geometry. | None |
| W5 | Prove platform integration feasibility; implement independent player selection/tracking. | None |
| W6 | Start a living capability/gaps matrix. | Update throughout |

Freeze clip A v1, joint definitions, coordinate conventions, evaluation metrics and observation-file schema before dispatching agents.

Then:

- **W1 + W4:** Run automatic reconstruction on B once geometry passes independently.
- **W2 + W3:** Score all three 2D approaches on identical crops, joint definitions and visibility rules.
- **W1 + W5:** Package the winning reconstruction method, then demonstrate B through the actual pipeline.

W3 need not wait for B's cameras: 2D evaluation is independent of calibration.

## 2. Drop or postpone

- **W7:** Postpone until B works. Reserve a third clip as a genuinely unseen acceptance test.
- Drop further crop-resolution experiments and direct monocular metric-position recovery.
- Postpone extensive training sweeps and bulk pseudo-labelling.
- Don't build every platform block before testing external API calls, payload limits, execution time, persistent storage and tracker deployment.
- Don't promise peak foot speed. Flag blurred intervals as unreliable; fitted motion is an estimate, not a measurement.

## 3. Where you're fooling yourselves

**The automatic chain isn't automatic yet.** Its target-selection prompt comes from the answer. Camera calibration, synchronisation and cross-view identity may also conceal manual labour.

The 4–6 cm figure measures agreement with a reconstruction sharing cameras and observations, not independent absolute accuracy. Report it accordingly.

193 correlated crops are not 193 independent examples. B's 61 images become a validation set if you repeatedly tune against them.

Don't assume B's height failure is timing. Compare fractional-frame offsets, camera residuals, distortion and correspondence errors separately. Avoid selecting timing merely because it produces plausible body proportions.

## 4. The decisive test

Run a **blind, held-out-camera reconstruction test on B**:

- Independently annotate difficult and ordinary frames in a withheld view.
- Reconstruct from remaining cameras, without body-derived prompts, using both automatic and hand-guided methods.
- Compare withheld-view reprojection errors, catastrophic failures, coverage and human minutes.

This tests generalisation without treating either reconstruction as truth. If automatic performance is comparable, adopt it for B and generate confidence-filtered training labels with manual review of failures.

## 5. What to show the platform team first

A **90-second side-by-side technical demo**: source views → segmentation → 2D joints → metric 3D replay → reprojection, including one failure.

Accompany it with a one-page architecture diagram colour-coded **native / custom / external / missing**, identifying manual interventions, runtime and cost.

Lead with the demonstrated reconstruction, not the training experiment. Ask the platform team specifically how they would support external inference, video ingestion, durable sequence state and hosted tracking. Those answers determine whether your promised deliverable is a platform pipeline or an externally orchestrated hybrid.

cost: $0.0440