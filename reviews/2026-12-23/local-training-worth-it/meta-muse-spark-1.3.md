1. **Only part of it: (a) only.** Load pretrained keypoint weights and eval, no training. Kill b/c/d on the laptop now.

Training on a hot Apple CPU at 2 min/epoch while you need to rehearse a 1-2 min live demo is self-sabotage. It already doubled rehearsal to 2 min and will kill you in a coffee shop on battery. (a) is minutes of inference and directly checks transfer. The rest duplicates what hosted already told you: fits train, dies on unseen narrow-player angle.

2. **Not on laptop now. Hosted web app, by hand.**

Cheapest settler for "fromScratch: true?": launch *one* identical 203-pic / 50-epoch job from the platform's **web app with the stock pose checkpoint manually selected**. 20 min hosted, zero laptop load. Eval both old and new on the held-out angle.

Local CPU re-runs prove nothing about the hosted bug - different stack, too slow to sweep LR/aug properly. If curious, run (a)+(b) overnight plugged in only.

3. **Low, don't bet the demo on it.**

Beating stock 21% ankle error is easy - stock is broken on kicks vs ViTPose+ 1.5% / 2cm vs 80cm in 3D. But a *convincing, held-out-angle* winner in days from 400 ViTPose+ pseudo-labels? ~25% to beat stock cleanly, <5% to match ViTPose+. You have no trusted test, unresolved init bug, and generalization already failed twice.

Present as: "end-to-end works today with ViTPose+, stock fails, fine-tune overfits, here's the platform gap + 412-pic path." Don't demo a half-baked student live.

4. **Next 24h, in order:**

1. Kill all laptop training now. Cool, quiet machine.
2. Do the 13-min 40-pic hand-checked test set. That's your credibility.
3. Lock and rehearse live demo 3x, timed. No background jobs.
4. In parallel, click-launch the one web-app from-stock job; ignore it.
5. Write 4-min story: works + numbers + what broke + what platform needs.


cost: $0.0133
tokens: 819 in, 2877 out