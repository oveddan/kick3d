# RF-DETR Pose, started from the Roboflow app (2026-12-23)

**It learned the joints fast, then failed when Roboflow exported the model. There is no pose model to ask, so nothing could be measured on the unseen angle.**

Training `320c17520967c8ff6ecb`, project `kick-pose-v2`, version 1 (203 / 21 / 22 pictures), "Train from COCO Pretrained Weights".

## The failure

- Parent: failed, `Stage "keypointHead": ONNX verification failed for sigmas: max abs difference 0.0107421875 > 0.001`.
- Detector stage (`rfdetr-small`): finished, 72 epochs, box mAP50 100, mAP50-95 92.6. Its model is `3d-sports/kick-pose-v2-1-rfdetr-small-t3`; it finds the player, not his joints.
- Keypoint stage (`rfpose-large`): failed with the same message, after 38 epochs. No model id.
- The best score was at epoch 22 and early stopping waits 15 epochs, so training had probably ended by itself. The message is about a check of the exported file.
- This is on Roboflow's side. A hosted run does not depend on our laptop or its network.

## Tried again: the same error

| Training | Started | Keypoint head | Joints | Epochs | Best mAP50 / 50-95 | Export error (limit 0.001) |
|---|---|---|---|---|---|---|
| `320c17520967c8ff6ecb` | app | Large | 20 | 38 | 100 / 90.0 | 0.0107 |
| `7a94e8bd5dc24ede4225` | API | Medium | 20 | 36 | 100 / 91.8 | 1.75 |
| `c19a8a6624fb82a84042` | app | Large, same recipe | 20 | 44 | 100 / 90.2 | 0.0022, then 0.0043 |

A fourth run, `97776fe8e69d95f7384f`, uses plain COCO-17 joints, to see whether the custom skeleton is the cause.

## The record

- One parent (`rfdetr-keypoint-two-stage`, `fine-tune-multi-stage`) with two trainings of its own.
- Both stages: up to 100 epochs, early stopping on (patience 15), no augmentation, 576 x 576. Learning rate 1e-4 for the detector, 5e-4 for keypoints. The Preview runs: 50 epochs, no early stopping, 1e-4.
- No `fromScratch` or checkpoint field on any of the three.

## Keypoint scores on 21 validation pictures, mAP50 / mAP50-95, %

| Epoch | RF-DETR Pose | App Preview | v2 (Preview, API) |
|---|---|---|---|
| 1 | 0 / 0 | 0.06 / 0.01 | 0.06 / 0.01 |
| 2 | 79.66 / 11.2 | 0.17 / 0.02 | 0.02 / 0 |
| 3 | 2.97 / 0.3 | 0.05 / 0.01 | 0.06 / 0.01 |
| 4 | 14.73 / 2.13 | 0.3 / 0.03 | 0.19 / 0.02 |
| 5 | 88.64 / 24.1 | 0.16 / 0.02 | 0.39 / 0.04 |
| 10 | 100 / 67.7 | 0.2 / 0.02 | 0.21 / 0.02 |
| 20 | 100 / 89.6 | 51.4 / 7.12 | 19.25 / 2.47 |
| 22 | 100 / 90 | 74.24 / 16.1 | 72.62 / 13.9 |
| 30 | 100 / 87.7 | 80.03 / 24 | 60.8 / 15.7 |
| 38 | 100 / 87.7 | 94.81 / 28.1 | 77.53 / 23.5 |

- It probably starts with pose knowledge: 80% at epoch 2 and 89% at epoch 5, where the Preview runs are under 0.5%. But epoch 1 is 0.
- Not strictly comparable. It is another model with another learning rate, and Roboflow does not say whether this stage is scored on whole pictures or on crops.
- These pictures are near-copies of the training ones. v1 also scored 96% here and still failed on the unseen angle.

Files: `epochs_rfpose.json`, `hosted_curves.jpg`.
