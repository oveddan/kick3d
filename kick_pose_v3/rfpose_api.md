# Starting RF-DETR Pose through the API

**It works. The documented fields were accepted on the first try (2026-12-23); no browser is needed.** The run itself then failed at Roboflow's export, like the ones from the app. See `rfpose_run.md`.

## The request

`POST https://api.roboflow.com/3d-sports/kick-pose-v2/1/v2/trainings`

```json
{
 "modelType": "rfdetr-keypoint-two-stage",
 "stages": {
  "detector": {
   "modelType": "rfdetr-small"
  },
  "keypointHead": {
   "modelType": "rfpose-medium"
  }
 }
}
```

Answer: 200, training `7a94e8bd5dc24ede4225`, status running. To repeat: `rfpose_api.py start` (it refuses a second request). `rfpose_api.py start coco17` sends the same request to `kick-pose-v4`, version 1 (17 joints): also 200, training `97776fe8e69d95f7384f`, which finished with a working model.

- One parent training with two stages of its own: `detector` and `keypointHead`. Each has its own training id.
- With no recipe sent, Roboflow uses its defaults.
- Each stage may also carry `checkpoint`, `hyperparameters` and `trainRecipe`. We did not try them.

## Where this is written

- The trainings API spec describes `stages` and names `detector` and `keypointHead`: https://docs.roboflow.com/assets/models/.gitbook/assets/trainings.yaml
- **The spec does not give the model type names.** Its only example is `rfdetr-small`.
- The names come from the API: ask for a recipe with a wrong type and the error lists the valid ones. `GET /{workspace}/{project}/{version}/v2/trainings/recipe?modelType=rfdetr-small` on a keypoint project answers `invalid_model_type` with `availableModelTypes`.
- That list has `rfdetr-keypoint-two-stage` ("Roboflow RF-DETR Pose") and `rfpose-nano`, `-small`, `-medium`, `-large`. It does not say which of them go in which stage; we took that from the record of the run started in the app.
- The Python SDK (1.7.5) has no mention of stages in its source.

Watching: `watch_pose.py`.
