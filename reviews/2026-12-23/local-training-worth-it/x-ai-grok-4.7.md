No. Kill the laptop runs now. Only the zero-shot check is worth anything before the demo.

1. Only part (a), and it is inference, not training. Load the open-source pretrained keypoint weights and score them on the held-out angle before any gradient step. Skip (b), (c), and (d). They will not produce a demo model, and they are already making the demo machine slow.

2. Not on this laptop, not overnight on this laptop. The API already reports `fromScratch: true` and refused the stock pose checkpoint. Zero-shot eval is the cheapest confirmation: if pretrained weights are far better than the hosted runs on the unseen angle, the hosted jobs did not start from pose weights (or wiped them). If you still want a from-pretrained run, do it in the web app with the stock checkpoint selected by hand, or on a cloud GPU. Not the machine you will demo on.

3. Low, and not worth chasing for the demo. About 400 ViTPose-proposed labels from seven clips will not reliably fix a new-angle collapse in a day, and a half-trained model that draws the player narrow is worse live than the numbers you already have. Present it as: pipeline works; stock model is badly wrong on kicks (1.5% / 2 cm vs 21% / 80 cm); hosted fine-tunes overfit and the platform appears to train pose from scratch.

4. Next 24 hours, in order:
- Stop training. Cool the laptop. Demo from a quiet, plugged-in machine.
- Pin the two working clips, rehearse until the live path is ~1 minute, and keep a screen recording as backup.
- Spend the 13 minutes on the 40-picture hand-checked set so the gap numbers are defensible.
- If anything is left, run the zero-shot pretrained eval only.
- Write the 4-minute story around the working pipeline and the platform finding. Do not put a new fine-tune in the live path.

cost: $0.0124
tokens: 2074 in, 1668 out