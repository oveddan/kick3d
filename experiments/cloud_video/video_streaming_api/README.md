# Which hosted video route our streaming test uses

Read from source and public documentation on 2026-12-28. No session was opened.

**Our test is already on what the docs call the Serverless Video Streaming API.** Its Python block still ran in the external sandbox, not in the stream's own.
That API is now marked deprecated; its successor for live cameras is Cloud Streaming, a different API.

Paths: `SP` is `pipeline/workflow/.venv/lib/python3.12/site-packages` (inference and inference_sdk 1.10.2). `modal/modal_app.py` is in `inference_pr` (1.12.0), since the package does not ship
it. Which version Roboflow hosts is not known.

## What our test calls

| Fact | Source |
|---|---|
| `InferenceHTTPClient(api_url=helper + "/sdk/serverless.roboflow.com")`, then `sdk.webrtc.stream(...)` with `VideoFileSource` and `StreamConfig` | `pipeline/workflows_hosted/video/stream_test.py:285-295` |
| The SDK posts to `{api_url}/initialise_webrtc_worker`, so `https://serverless.roboflow.com/initialise_webrtc_worker` | `SP/inference_sdk/webrtc/session.py:1385-1389` |
| The file goes over a data channel: `video_file_upload: true`, `webrtc_realtime_processing: false` | `SP/inference_sdk/webrtc/sources.py:513-514` |
| Relay addresses come from `api.roboflow.com/webrtc_turn_config` | `stream_test.py:214` |
| We send `processing_timeout`, and no `requested_plan`, `requested_region` or `declared_fps` (each defaults to None) | `stream_test.py:292-293`, `SP/inference_sdk/webrtc/config.py:26-64` |
| The helper allows this POST and this GET. It refuses `requested_plan`, `requested_region` and a saved Workflow | `tools/keyhelper/keyhelper.py:81`, `:84`, `check_video_session` |

## Where a Python block runs on it

1. If the server has credentials for Modal (the external provider), the whole session is started there; otherwise in a local process. `SP/inference/core/interfaces/webrtc_worker/__init__.py:54`, `:123-128`, `:131`.
2. `WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE` is `local` (the default) or `modal`: `SP/inference/core/env.py:1159-1163`. The server hands its own value to the streaming worker: `SP/inference/core/interfaces/webrtc_worker/modal.py:189`.
3. With `modal` the block is sent to a separate sandbox on every call; otherwise it runs inside the worker: `SP/roboflow_workflows/execution_engine/v1/dynamic_blocks/block_scaffolding.py:433-455`, `:476-504`.

It is a setting of the server. We found no field of the request that changes it.

**`MODAL_REGION` proves nothing alone.** The streaming worker is on Modal too and reads the same variable (`SP/streamvision/webrtc_worker/modal_session.py:30`, `:142`).

**What does show the external sandbox: `self` was new on every call.** The sandbox makes a new `self` for each call (`inference_pr/modal/modal_app.py:969-974`); in the worker the same block
object is passed each time (`block_scaffolding.py:504`). Our count on `self` broke on all 6603, 2235 and 7518 changes of frame (`pipeline/workflows_hosted/video/out/run0_acks_full.json`,
`run1_noacks_full.json`, `run2_noacks_320.json`). The extra 17 ms a frame fits.

So the region we read was most likely the sandbox's, not the worker's. The sandbox's region is a server setting, by default the broad `us` (`modal_app.py:35`, `:457-458`), which fits seeing both
us-central and us-west.

## What the docs say

| Fact | Source |
|---|---|
| "(Deprecated) Serverless Video Streaming": Inference SDK WebRTC client, `api_url` `https://serverless.roboflow.com`. No shutdown date | [1] |
| It takes webcams, RTSP cameras and video files | [1] |
| Regions `us`, `eu`, `ap`; 10 streams at once; 0.75, 1 or 2 credits an hour by plan | [1] |
| The Serverless Cloud API is for individual images or requests | [2] |
| Cloud Streaming replaces it for live cameras: registered sources and jobs, and "not an `api_url` substitution" | [1] |
| Cloud Streaming plays a file only as a looping live source, through a connector, and can skip frames | [3] |
| Cloud Streaming costs from 0.1 credits an hour; previews last at most an hour | [4] |
| Cloud Streaming checks Python blocks before a run and refuses code that probes the platform | [5] |
| Its results come over a WebSocket, with `latencyMs` for each frame | [6] |
| For stored files that should finish, the docs point to Cloud Jobs | [1], [7] |

**Silent:** where a Python block runs, on either streaming API, on the pages read.

- [1] https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api/serverless-video-streaming-api
- [2] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming
- [3] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source
- [4] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/pricing-and-limits
- [5] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/run-a-workflow
- [6] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/live-results
- [7] https://docs.roboflow.com/deployment/roboflow-cloud/cloud-jobs

## What would have to change

For the API of that name: nothing. If Cloud Streaming was meant, no parameter of `stream_test.py` gets there. It needs a source (a connector that loops the file, or a temporary session we
publish to), a job on a Workflow (`POST /{workspace}/video-sources/v1/{sourceId}/jobs`), and a reader of the results feed. The helper allows none of these calls.

To ask Roboflow: was Cloud Streaming meant? If not, why does a block in a `/initialise_webrtc_worker` session still go to the external sandbox?

## The script

`time_stream.py` repeats the timing on the current route: no Python block, a Python block, and a block (`look_around.py`) that reports its own milliseconds, the names of telling environment
variables, and the values of the region ones only. `WEBEXEC_WS_MAX_CONNECTION_SECONDS` is set in the external sandbox (`modal_app.py:450`), `WEBRTC_MODAL_IMAGE_NAME` on the worker (`modal.py:214`).

Only `--dry-run` has been run. A real run opens three billed sessions of up to 240 s each. Do not take `look_around.py` to Cloud Streaming as it is: listing environment names may count as probing.
