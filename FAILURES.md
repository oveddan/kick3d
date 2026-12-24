# Failures log

Every failure we hit, kept so each can be looked at again and fixed. One entry per failure: what we did, what came back (exact text where there is any), the ids someone can look up, and where it stands. Add new ones at the bottom of their section; do not delete entries, mark them fixed.

Workspace `3d-sports`. Dates are 2026. Details and numbers live in the folders named in each entry.

## Roboflow platform

| # | Date | What we did | What happened | Ids to look up | Status |
|---|---|---|---|---|---|
| R1 | 12-23 | Fine-tuned `rfdetr-keypoint-preview` through the API with no checkpoint, 20-joint skeleton (COCO's 17 in order plus 3), 246 pictures | Keypoint mAP50 near 0 through epoch 10; model worse than stock on an unseen angle (ankles 29.6% of height against 4.0). Same data trained with the open-source package from its pose weights reaches 87 by epoch 3 | `kick-pose-v2` v1, training `406c71b5b20e7f5aaf2c`; also `kick-pose-v1` v1 | Open. Asked in Slack (Dan) |
| R2 | 12-23 | Same model and data, started in the app with "Train from COCO Pretrained Weights" | Same curve as R1; ankles 25.1 against 4.0 | training `8437a6a89234ad5ae595` | Open, same cause as R1 |
| R3 | 12-23 | Named the stock COCO pose model as `checkpoint` through the API | 403 `checkpoint_access_denied`: private to another workspace, "start this training in the Roboflow app" | request and response in `kick_pose_v3/` | Open. The app cannot do it either (R4) |
| R4 | 12-23 | Looked for the stock pose model in the app's Checkpoint options | "Train from Public Checkpoint" is greyed out for RF-DETR Preview and for RF-DETR Pose: "No public checkpoints available for this model type." | training screen of `kick-pose-v2` | Open |
| R5 | 12-23 | Uploaded open-source `rfdetr-keypoint-preview` weights to the workspace (two variants of the class list) | Accepted and listed, no error shown, never servable (404). As a checkpoint: 400 `Model "kick-pose-v3-start" is not trained. Please train the model first.` | models `kick-pose-v3-start`, `kick-pose-v3-start-b` | Open |
| R6 | 12-23 | Uploaded the same weights to a dataset version (two variants of the class list) | Record created as `external-upload`, then failed after about 3 minutes: `max() iterable argument is empty` | `kick-pose-v2` v2, record `62564772932b7c2e89ca`; `kick-pose-v2` v3 | Open. A third variant (stock class layout) on v4 is being checked |
| R7 | 12-23 | Trained RF-DETR Pose (`rfdetr-keypoint-two-stage`: detector Small, keypoint Large) in the app | Trained well (keypoint mAP50 88.6 by epoch 5, 100 by epoch 14), then failed at export: `Stage "keypointHead": ONNX verification failed for sigmas: max abs difference 0.0107421875 > 0.001`. Detector usable, no pose model | training `320c17520967c8ff6ecb` | Open. Repeat `c19a8a6624fb82a84042` (Large) and `7a94e8bd5dc24ede4225` (Medium) running to see if it repeats |
| R8 | 12-23 | Read the record of an app-started run to see what it started from | The trainings API does not say. `fromScratch` and `checkpoint` exist only on the version record, which describes the first model on that version | `kick-pose-v2` v1 | Open |
| R9 | 12-23 | Read the docs, the API response and the app for what a keypoint fine-tune starts from | Three different descriptions ("default public checkpoint", `fromScratch: true`, "COCO pretrained weights"); none says what happens with a custom skeleton | links in `reviews/2026-12-23/docs-search/findings.md` | Open. Asked in Slack (Dan) |
| R10 | 12-23 | Read `map50` / `map5095` of a keypoint training | They are keypoint (OKS) scores; the field names do not say so and we reported them as box scores for a day. Per-epoch scores come only with `includeEpochs=true` | `kick_pose_v3/epochs_*.json` | Open (naming and docs) |
| R11 | 12-23 | Looked for the recommended keypoint architecture from the API and docs | RF-DETR Pose is starred "Recommended" only on the app's training screen; nothing read in the docs pointed to it. It can be started by API once you know the name | `kick_pose_v3/rfpose_api.md` | Open (discoverability) |
| R12 | 12-23 | Ran a custom Python block on hosted Workflows | A new `self` per call (state is lost, silently different from local) and pictures re-encoded as JPEG, which moved 3 shot changes by 1 to 4 frames | `cuts_cloud/hosted.md` | Open. Worked around with stateless overlapping chunks |
| R13 | 12-23 | Used the public `football-players-detection-3zvbc` v20 to find the ball in replay close-ups | 13 of 123 pictures, 0 of 10 contact frames | `ball_model/` | Open. SAM 3 with a text prompt does better (71 of 123) |
| R14 | 12-23 | Asked for the keypoint model's covariance output through inference | Not returned | roboflow/inference#3714 | Waiting on maintainers |

## Ours

| # | Date | What | What happened | Where | Status |
|---|---|---|---|---|---|
| O1 | 12-23 | Fine-tune on two kicks (203 training pictures) | Even started from the pose weights locally, it does not beat stock on an unseen angle (7.7% joint error against 6.7; hand-marked ankles 13.9 against 4.0). The model learns the two kicks, not kicking | `kick_pose_local/` | Open. Needs pictures from more clips (`labels/` has 412 from seven) |
| O2 | 12-23 | Extra joints (neck, toes) started as copies of nose and eyes | In local fits the toes stay on the eyes | `kick_pose_local/README.md` | Open. Needs a better start for added joints |
| O3 | 12-23 | Ran local training on the demo laptop | Slowed a live run from about 1 minute to 2 | n/a | Fixed: local training stopped; clean run 78 s |
| O4 | 12-23 | Live chain on the Lamine Yamal clip | 3D body and sequence come out "rough", not "good"; one contact frame 4 frames late (shot 5: 2477 against 2473) | `live/checked/` | Open |
| O5 | 12-23 | Live chain on the Serie A clip | 2 of 13 contacts not found, 1 four frames late | `live/checked/` | Open |
| O6 | 12-23 | Rule that flags doubtful label proposals | Catches 4 to 6 of 12 real misses on the 36 hand-marked pictures | `labels/README.md` | Open |
| O7 | 12-23 | Agent worked from the API and docs only | Missed the recommended model and the checkpoint options for most of a day | `training/agent_friction.md` | Practice changed: look at the app early, act by API |
