# Cut detector on Roboflow's hosted service (first run, 2026-12-23)
`cut_chunk.json`, sent inline to `POST serverless.roboflow.com/workflows/run`. Nothing was saved in the workspace.
Frames were sent as 64x36 pictures. `run_cloud.py` was not changed. 25 hosted requests, all HTTP 200. No refusals.
Each request's frames also went through the local engine, for comparison.
Custom Python ran: the Workflow returned our block's scores and cuts.
## Results
| video | run | transitions found | missed | false alarms |
| --- | --- | --- | --- | --- |
| 7fq5 (labels: 14) | hosted | 14 | 0 | 0 |
| 7fq5 | local | 14 | 0 | 0 |
| pulisic bicycle kick (labels: 12) | hosted | 12 | 0 | 1 |
| pulisic bicycle kick | local | 12 | 0 | 1 |

On 7fq5 the transitions are the same frame for frame. On pulisic three differ, all still within the scoring tolerance (5 frames):
| type | local frame | hosted frame | label |
| --- | --- | --- | --- |
| cut (the false alarm) | 1884 | 1886 | inside a sting (animated graphic), 1842-1889 |
| dissolve | 3357 | 3356 | dissolve 3349-3361 |
| dissolve | 4585 | 4589 | dissolve 4582-4595 |
The change scores differ slightly on almost every frame (largest difference 0.25; 1.0 is the cut threshold).
## Cause
The README predicted this. `--sandbox` (local, pictures re-encoded as JPEG) gave the same candidates and transitions as hosted,
in every request, on both videos. So JPEG re-encoding explains the difference. We did not see inside the hosted service.
## Times and sizes
| run | requests | size per request | time per request | total |
| --- | --- | --- | --- | --- |
| first try, 212 frames | 1 | 1.3 MB | 10.7 s | 10.7 s |
| 7fq5, 6244 frames | 13 | 1.7 to 4.0 MB (44.3 MB in all) | first 7.5 s, then 2.0 to 4.4 s | 46.7 s |
| pulisic, 5310 frames | 11 | 2.4 to 4.1 MB (39.7 MB in all) | first 6.8 s, then 2.2 to 4.9 s | 40.8 s |
Requests were sent one after another. Totals are request time only, without reading the video. Times include the local key helper.
Both videos run at about 59.94 or 60 frames per second, so this was faster than playback (104 s and 89 s of video).
## What this means for Roboflow
A custom Python Workflow sent inline ran on the hosted serverless endpoint with this account, with no change to the code.
Requests of about 4 MB were accepted. Hosted results were close to local but not identical, and the local engine only
reproduced them with our own imitation of the JPEG step. A way to run locally with the same image handling would have shown
this before spending hosted requests. We did not test state kept on `self`, larger requests, parallel requests or credit cost.
