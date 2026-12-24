## 1. The swap problem

Eyes/ears is plausible: hallucinated facial landmarks could teach the model misleading orientation cues. But I wouldn't make it the leading explanation.

My ranking, with cheapest tests:

| Suspect | Test |
|---|---|
| Inconsistent anatomical left/right labels | Manually inspect every back-view training image with color-coded skeletons. Start with the 13 stock disagreements. |
| Clip-specific shortcuts and insufficient diversity | Break swaps down by source clip, camera angle and pose. Try a different validation clip. |
| Catastrophic forgetting during fine-tuning | Evaluate early, middle and final checkpoints on Y. |
| Eyes/ears visibility | Run A versus original, exactly as planned. |
| Broken horizontal flips | Inspect augmented training samples or confirm flips are actually disabled. |
| Missing custom flip pairs | Verify toe permutation; neck maps to itself. Compare against COCO-17. |

With augmentation disabled, flip bugs are low priority. The forgiven-swap result (8.2 → 1.4) is excellent diagnostic evidence: **localization survived; anatomical identity failed.**

## 2. Overnight runs

Keep A and B. C is reasonable but lower priority given its detection recall problem.

Add, in order:

1. **One-stage COCO-17, seven clips, both fixes.** Biggest missing comparison.
2. Same, lower backbone learning rate.
3. Original seven-clip run repeated with another seed. You need a noise floor for interpreting A/B.
4. Best configuration with verified horizontal flips and modest scale/color augmentation.
5. Manually corrected back-view training subset, once available.

Evaluate intermediate checkpoints if possible. Don't spend tonight on longer training or mixing stock predictions into labels. Neither addresses the demonstrated failure directly.

A/B isolate incremental changes, not causality; six corrections explaining a 22-frame failure would warrant replication.

## 3. What you can claim

You've demonstrated **specialization to a familiar kick**, not general improvement. Stock agreeing better with ViTPose is concerning, not proof of superior accuracy.

Forty hand-checked pictures are enough for an exploratory comparison, not a broad claim. I'd prefer:

- Five completely unseen kicks × eight pictures.
- Stratify by front/back, contact/noncontact and occlusion.
- Select before examining model errors.
- Blind annotation; score common joints, ankles, swaps and missed detections.
- Report paired improvements per kick, not just pooled medians.

Y is becoming a development set through repeated model selection. Reserve fresh clips for confirmation.

## 4. The demo

**Keep ViTPose in production.** It's substantially better at the moment that matters most: contact.

Spend 30–45 seconds on fine-tuning:

- Show stock versus fine-tuned overlays with hand marks.
- Show the custom-checkpoint discovery.
- Report the held-out results honestly, including failures.

Stop pursuing custom toes, two-stage export workarounds and architectural experiments unless the overnight results are exceptional. Spend the remaining time on independent evaluation, demo reliability and a recorded fallback.

cost: $0.0422
tokens: 1588 in, 657 out