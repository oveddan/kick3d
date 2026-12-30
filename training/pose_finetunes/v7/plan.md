# kick-pose-v7 (run C): plan, 2026-12-24

**Saved late.** This plan was meant to be on disk before the upload. The script that writes it failed and the training was started without it. It was saved minutes after the start, before any score or answer of the run was read. The text and pass marks were not changed because of that.

**Question:** does RF-DETR Pose, the strongest architecture so far, hold up when trained on more kicks than two?

- Model: RF-DETR Pose by API, `rfdetr-keypoint-two-stage`, detector `rfdetr-small`, keypoint head `rfpose-medium`, Roboflow's default recipe, no checkpoint named. The same request as the Pose COCO-17 run.
- Joints: COCO's 17. Neck and toes are dropped, so the toe mark cannot be scored.
- Labels: run B's (`training/pose_finetunes/v6b/plan.md`), cut to 17 joints. The nose is the real nose.
- The clips: five in training, Vinícius for validation, Yamal held out. Seven in all.

The same 321 pictures as v5, which were checked against every held-out picture then. Nothing else is uploaded. Split by clip: 281 training, 40 Vinícius for validation, and the two copies Roboflow asks for as a test split.
Cut from the same crops at another JPEG quality, because Roboflow shares one label between identical pictures. That small difference cannot be avoided.

Compared with the Pose COCO-17 run, both pictures and labels change. Compared with run B, the architecture, the recipe and the joints change.

## Pass mark

As v5, plus the last two. All must hold.

| | Pass |
|---|---|
| Pulisic front, ankles, a person's marks, n=24, median % of his height | at most 4.5 |
| Pulisic front, shoulders to ankles, our labels, n=324 | at most 6.6 |
| Pulisic front, reach, n=76 | 0.90 to 1.10 |
| Pulisic front, toes, a person's marks, n=21 | under 27.6 (not scored: no toes) |
| Lamine Yamal, pictures with left and right exchanged | at most 2 of 44 |
| Lamine Yamal, shoulders to ankles, agreement with ViTPose | at most 2.6 |

Yamal is the unseen kick; those two are agreement with ViTPose, not truth. The Pulisic front angle is an unseen angle of a kick that is in training. Scoring rules are v5's, unchanged. Also reported: the kicker found on 30 Yamal pictures at 0.5 and at 0.05.

One training. A bad result is reported, not repeated.
