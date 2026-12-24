## 1. Is local diagnostic training worth it?

**Only part of it: (a), the pretrained-weight loading test. Stop everything else now.**

- **(a) Pretrained initialization:** Worth checking that the 17-to-20-joint adaptation preserves useful pretrained predictions. No training required.
- **(b) Overfit 20 pictures:** Redundant. You've already demonstrated that the hosted models can fit their training data.
- **(c) Local training curve:** Interesting research, but doesn't establish what happened on the hosted platform.
- **(d) Hyperparameter variants:** Premature.

The laptop is your production demo machine. Doubling its runtime during rehearsal is an unacceptable trade-off.

## 2. Where should training happen?

**On the hosted platform, through the web app, explicitly selecting the stock pose checkpoint.**

The cheapest way to settle the historical initialization question is to inspect the hosted training logs or ask the platform's training team to verify checkpoint loading. That costs zero training runs. `fromScratch: true` is suspicious, not conclusive.

A new explicitly pretrained run tests whether initialization fixes the problem; it doesn't prove what the previous runs did.

No local overnight training or cloud GPU needed.

## 3. Can fine-tuning succeed before the demo?

My subjective estimates, assuming correct pretrained initialization and reasonably accurate pseudo-labels:

| Outcome | Chance |
|---|---:|
| Beat stock on genuinely held-out kicks | 50–70% |
| Beat stock convincingly enough to showcase | 30–50% |
| Match ViTPose+ accuracy | <10% |

Seven clips are meaningfully better than two, but 400 correlated frames aren't 400 independent examples.

**Worth one bounded attempt, not worth making the demo depend on.** The stock model's poor baseline leaves substantial room for improvement.

## 4. Next 24 hours, in order

1. **Stop local training immediately.**
2. Rehearse and benchmark both working clips on a quiet laptop.
3. Complete the 40-picture hand-checked evaluation set. Hold out entire clips from training.
4. Verify hosted checkpoint initialization with the training team.
5. Launch one explicitly pretrained hosted run using the expanded dataset.
6. Build the four-minute story around the working ViTPose+ pipeline.
7. Evaluate the hosted result. Include it if compelling; otherwise present the findings and platform needs.

**The working end-to-end 3D reconstruction is already an excellent demo.** Fine-tuning is a potential bonus, not a prerequisite.

cost: $0.0275
tokens: 814 in, 525 out