# kick-pose-v6 (run A): plan, 2026-12-24

**Saved late.** This plan was meant to be on disk before the upload. The script that writes it failed and the training was started without it. It was saved minutes after the start, before any score or answer of the run was read. The text and pass marks were not changed because of that.

**Question:** v5 swaps left and right on 22 of 44 Yamal pictures. Is it because eyes and ears were labelled even when hidden?

## The one change from v5: eyes and ears

v3's rule: an eye or ear holds the **stock model's** point if that point scores at least 0.5 and lies within 20% of his height of the head centre. Otherwise the slot is left unlabelled.
These labels have no head centre, so the middle of ViTPose's two ears stands in for it. This is the one place the rule could not be copied exactly.
Filled in the 281 training pictures: left eye 121, right eye 112, left ear 143, right ear 139. In v5 all four were filled in every picture.

The nose is not changed: it stays ViTPose's nose, in every picture.

## What stays

The same 321 pictures as v5, which were checked against every held-out picture then. Nothing else is uploaded. Split by clip: 281 training, 40 Vinícius for validation, and the two copies Roboflow asks for as a test split.
Cut from the same crops at another JPEG quality, because Roboflow shares one label between identical pictures. That small difference cannot be avoided.
20 joints, `rfdetr-keypoint-preview`, 50 epochs, early stopping off, no augmentation, v5's recipe, and `checkpoint` = our upload of the stock pose weights.

## Pass mark

As v5, plus the last two. All must hold.

| | Pass |
|---|---|
| Pulisic front, ankles, a person's marks, n=24, median % of his height | at most 4.5 |
| Pulisic front, shoulders to ankles, our labels, n=324 | at most 6.6 |
| Pulisic front, reach, n=76 | 0.90 to 1.10 |
| Pulisic front, toes, a person's marks, n=21 | under 27.6 |
| Lamine Yamal, pictures with left and right exchanged | at most 2 of 44 |
| Lamine Yamal, shoulders to ankles, agreement with ViTPose | at most 2.6 |

Yamal is the unseen kick; those two are agreement with ViTPose, not truth. The Pulisic front angle is an unseen angle of a kick that is in training. Scoring rules are v5's, unchanged. Also reported: the kicker found on 30 Yamal pictures at 0.5 and at 0.05.

One training. A bad result is reported, not repeated.
