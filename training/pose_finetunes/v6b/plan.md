# kick-pose-v6b (run B): plan, 2026-12-24

**Saved late.** This plan was meant to be on disk before the upload. The script that writes it failed and the training was started without it. It was saved minutes after the start, before any score or answer of the run was read. The text and pass marks were not changed because of that.

**Question:** do the six side fixes add anything to run A (`training/pose_finetunes/v6/plan.md`)?

**The one change from run A:** the 6 swaps in `training/pose_finetunes/v5/sides_fix.json`. Three pictures exchange every left and right joint, eyes and ears included; three exchange knees, ankles and toes. All six are training pictures.

Six of 281 pictures is little. A difference this size from A could be chance: there is one run of each.

## What stays

Everything else is run A's: pictures, eyes and ears by v3's rule, joints, recipe, starting weights.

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
