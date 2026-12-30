# kick-pose-v7 (run C): RF-DETR Pose on seven clips, COCO's 17 joints

**It meets every mark that applies, and is the best hosted model so far. It has no toes.** Model `3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1`.

| Mark | Got | Met |
|---|---|---|
| ankles <= 4.5 | 1.6 | yes |
| shoulders to ankles <= 6.6 | 3.5 | yes |
| reach 0.90-1.10 | 0.98 | yes |
| toes < 27.6 | none | not scored |
| yamal exchanged <= 2 | 1 | yes |
| yamal shoulders to ankles <= 2.6 | 0.9 | yes |

Pulisic: % of his height, front angle. Yamal: 44 pictures, agreement with ViTPose, not truth.

- Against stock on the hand-marked ankles (n=24, 12 pictures): 1.6 against 4.0. Paired, the 90% interval is 12.4 better to 0.0, so "cannot tell" by our rule. Only 2 ankles of 24 are over 10% off; stock has 10.
- It scores the kicker above 0.5 in 29 of 30 Yamal pictures. The same model trained on two kicks did so in 11.
- Pulisic's kick is in training from other angles. Only Yamal is unseen, and there the reference is ViTPose, which also made the labels.
- `epochs.py` fetches both stages. A 20-joint RF-DETR Pose failed at Roboflow's export three times (`training/pose_finetunes/v3/rfpose_run.md`); a 19-joint one was not tried.

All runs side by side: `training/pose_finetunes/v6/README.md`. Plan: `plan.md`. Numbers: `results.json`, `run.json`, `epochs.json`.
