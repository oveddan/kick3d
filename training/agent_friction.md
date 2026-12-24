# Where an LLM agent struggled with Roboflow keypoint training

Noted 2026-12-23. An agent (Claude) ran keypoint fine-tuning for this project through the API and the docs, without opening the app. These are the places it went wrong or lost time, written as feedback for Roboflow. Items marked "ours" are the agent's own mistakes; the rest are things the platform could make easier.

The common thread: an agent works from the API and the docs. Anything that exists only in the app is invisible to it.

## What happened

1. **The recommended model is only visible in the app.** The app's training screen stars "RF-DETR Pose" as recommended for keypoint projects. Through the API the agent named `rfdetr-keypoint-preview`, the model it already knew, and nothing in the API or the docs it read said a different one is recommended. It found RF-DETR Pose a day later, by opening the app.

2. **Three descriptions of the starting weights, none of them complete.**
   - Docs: a run with no checkpoint starts from "the default public checkpoint".
   - API: the trained model comes back with `fromScratch: true`.
   - App: "Starts from COCO pretrained weights. RF-DETR Keypoint automatically uses COCO pretraining for best results."
   None says whether that means pose weights or detection weights, or what is kept when the skeleton is not COCO's 17 joints. Measured: on a 20-joint project the keypoint score sits near zero for the first 7 to 10 epochs (API run and app run alike), where the open-source package started from its pose weights reaches 87 mAP50 by epoch 3 on the same data.

3. **The error message points to a route that does not exist.** Naming the stock COCO pose model as `checkpoint` through the API returns 403 `checkpoint_access_denied`, with the advice to start the training in the app. In the app, "Train from Public Checkpoint" is greyed out for both keypoint architectures: "No public checkpoints available for this model type."

4. **Score fields do not say what they score.** For a keypoint training, `map50` and `map5095` are keypoint (OKS) scores. The field names do not say so, and the agent reported them as box scores for a day. The API reference does say it; the response does not.

5. **Per-epoch scores exist but are easy to miss.** They come back only with `includeEpochs=true`. The agent concluded hosted training gave no per-epoch keypoint numbers, and ran local training to get a curve it could have fetched.

6. **Custom skeletons are undocumented.** Nothing found says how extra joints are initialised, whether joint order must match COCO's, or how blank joints are treated by the loss (in the open-source code they are not ignored).

7. **The keypoint fine-tuning cookbook does not name its starting weights.** It shows the recipe and the timings, not what the model starts from.

## Ours

- The agent did not open the app's training screen until the user pushed for it. Two minutes there showed items 1 and 3.
- The agent assumed the default checkpoint would behave as it did for object detection in an earlier project, and spent two runs before questioning it.

## What would have helped

- An API call that lists the architectures available for a project type, with the recommended one marked, and the checkpoints each can start from.
- The trained model's record naming the weights it started from.
- Score fields that name what they measure (`keypoint_map50`), and per-epoch scores returned by default or advertised in the response.
- One page on custom skeletons: what transfers from the pretrained pose model and what does not.
- An error message for the 403 that matches what the app can do.

## Still open

- Whether RF-DETR Pose starts with pose knowledge on a custom skeleton (a run was started in the app on 2026-12-23; see `kick_pose_v3/`).
- Whether uploading the open-source pose weights into the workspace and training from them works (the SDK lists the model type as uploadable; not yet tried).
