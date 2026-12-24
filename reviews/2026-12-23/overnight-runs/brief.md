# Review wanted: a night of keypoint fine-tuning, and the three runs now training

## Setting
One engineer, six days before a 4-minute internal demo. The project turns a soccer highlight video into the kicker's 3D pose through the kick, from the broadcast replay angles, live in about 80 seconds. That works today; the 2D joints in the live chain come from ViTPose+ huge. A second goal is a fine-tuned version of the RF-DETR keypoint model, trained on a hosted training platform, that beats the stock COCO-17 RF-DETR keypoint model on kick pictures. Hosted training is free for this project and a run takes 20 to 30 minutes.

## Data
- "Two kicks" set: 246 pictures (203 train) of two overhead kicks (clip A, clip B), several replay angles each, 20 joints (COCO's 17 in COCO order + neck + two toes). Labels came from an earlier pipeline; eyes and ears mostly left blank when the face is hidden.
- "Seven clips" set: 321 pictures from six clips (95, 80, 48, 40, 29, 29); validation = one whole clip (40 pictures), train = 281. Labels are ViTPose+ huge proposals for the body and a whole-body ViTPose for toes. No person has checked them; 220 of 321 carry an automatic doubt flag (the flag is weak). Eyes and ears are marked visible in every picture, even when the face is hidden.
- Tests: (1) clip A's front replay angle, held out: 24 ankles and 21 toes marked by hand, plus 324 joints of our own labels. It is an unseen ANGLE of a kick whose other angles are in training. (2) Clip Y, a kick in no training set: 44 pictures with no hand marks yet; we can only measure agreement with ViTPose and count left/right swaps. 40 hand-checked pictures (24 from clip Y) are planned but not done.

## What was found
1. With no checkpoint named, the hosted platform keeps the pretrained keypoint weights for a COCO-17 skeleton and drops them for a custom one. Keypoint mAP50 at epochs 1/3/5: COCO-17 default 19.6/54.4/76.7; 20 joints default 0.06/0.06/0.39; 20 joints started from the open-source pose weights uploaded by hand 10.3/47.6/70.1.
2. A second, two-stage architecture on the platform (a detector, then a keypoint model per box) trains well but fails the platform's export check with a custom skeleton (3 of 3) and exports with COCO-17 (1 of 1).

## Results (median error as % of the player's height; lower is better)
Clip A front angle:

| | two-stage, COCO-17, two kicks | one-stage, COCO-17, two kicks | one-stage, 20 joints, two kicks | one-stage, 20 joints, seven clips | stock | ViTPose+ huge |
|---|---|---|---|---|---|---|
| Ankles, hand marks (n=24) | 2.8 | 3.8 | 4.5 | 8.5 | 4.0 | 1.5 |
| Ankles near contact (n=6) | 10.3 | 16.4 | 24.0 | 27.3 | 25.5 | 2.7 |
| Toes, hand marks (n=21) | none | none | 27.6 | 16.8 | none | none |
| Shoulders to ankles, our labels (n=324) | 3.9 | 5.1 | 6.3 | 4.7 | 6.6 | n/a |

Clip Y, the unseen kick (agreement with ViTPose, not truth; 44 pictures, 32 of them seen from behind):

| | two-stage COCO-17 | one-stage COCO-17 | 20 joints, two kicks | 20 joints, seven clips | stock |
|---|---|---|---|---|---|
| Shoulders to ankles vs ViTPose | 3.0 | 2.8 | 2.6 | 8.2 | 1.2 |
| Pictures with left and right swapped | 0 | 2 | 1 | 22 | 0 |
| Same error with swapped names forgiven | 3.0 | 2.6 | 2.6 | 1.4 | 1.2 |
| Kicker box confidence above 0.5 (of 30) | 11 | 25 | 25 | 25 | 25 |

All are single runs, 50 epochs, no augmentation, final checkpoint as the platform chose it.

The seven-clip model puts joints in the right places and names the wrong side in half of clip Y's pictures (20 of 22 swaps are views from behind). Checks so far: where a solved 3D body could settle the true side (35 pictures of clips A and B), 6 labels were swapped; the other four clips could not be checked that way; label and stock model disagree on whole-body side in 13 of 318 pictures; 71 to 102 of the 321 training pictures are from behind (the two-kick set had a similar share and its model swapped 1 of 44).

## The three runs training overnight
- A: the seven-clip run again, one change: eyes and ears handled as in the two-kick labels (blank when the face is hidden).
- B: A plus the 6 known side fixes.
- C: the two-stage architecture, COCO-17 joints, seven clips, both changes.
Pass marks: on clip Y, swaps in at most 2 of 44 pictures and agreement with ViTPose at or below 2.6; on clip A's front angle, hand-marked ankles near or better than stock's 4.0.

## Questions
1. Is the eyes/ears explanation for the left/right swaps plausible? What other causes would you rank above it (for example horizontal-flip handling on the platform, label noise from ViTPose's own left/right swaps on back views, the clip-wise split, missing flip pairs for the three extra joints)? What is the cheapest test for each?
2. Are runs A, B, C the right three? What would you drop, change or add for a night where runs are free and take 25 minutes each (augmentation, more epochs or early stopping, lower learning rate for the backbone, mixing the stock model's predictions in as labels, hard-negative back views, a COCO-17-only one-stage run on seven clips)?
3. The fine-tunes beat stock on an unseen angle of a seen kick but sit further from ViTPose than stock does on the unseen kick. How should that be read, and what is the minimum evaluation that would let us honestly say "our fine-tune beats stock on kicks"? Is 40 hand-checked pictures (24 on one unseen clip) enough, and how should they be chosen?
4. Given six days and a 4-minute slot, what would you show about the fine-tuned model, and what would you stop doing?

Be blunt and concrete. Under 450 words.
