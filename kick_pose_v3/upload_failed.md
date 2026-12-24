# The first upload of our weights, which failed

Moved out of `upload.md`, unchanged.

## The first upload, step by step (Pacific time)

| Time | Step | Answer |
|---|---|---|
| about 17:32 | `POST api.roboflow.com /3d-sports/models/prepareUpload` through our first key helper | 403 from the helper, not from Roboflow |
| 17:46 | The same call, helper widened: `modelType=rfdetr-keypoint-preview`, `modelName=kick-pose-v3-start`, `projectIds=kick-pose-v2` | 200, one field: a signed address |
| 17:46 | `PUT` of the 151 MB zip to that address | 200 |
| 17:46 | `GET /3d-sports/kick-pose-v2/models` | listed as `3d-sports/kick-pose-v3-start`, with an empty `train` and no metrics |
| 17:47 to 18:05 | hosted inference on one training picture, repeated | 404 "Requested Roboflow resource not found" every time, up to 19 minutes after the upload |
| 18:06 | `POST /3d-sports/kick-pose-v2/1/v2/trainings` with `checkpoint=3d-sports/kick-pose-v3-start`, otherwise v2's request | 400 `Model "kick-pose-v3-start" is not trained. Please train the model first.` |

- **The planned check of hosted against local joints did not pass before the training request.** It could not run at all: there was no hosted answer to compare.
- For comparison, the app run's model was listed at 17:53:18 and answered at about 17:55.
- No other id was tried: the 400 names our model, so the id was found.
- `kick-pose-v3-start` is left in the workspace. It is unusable, and Roboflow gives no reason.

