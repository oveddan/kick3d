# Can a hosted Workflow read the video itself? (2026-12-24)

**Yes, in pieces: a piece of the file goes in as text and a custom Python block decodes it. Tested on one clip. A whole file needs Cloud Jobs, which the key helper does not allow.**

`KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/video_in/video_block.py 0 30 431`

One request: the block decodes the piece, runs our cut finder on every frame, and hands frame 431 to our hosted ball detector as a picture.

| Piece of the Ronaldo video | size | frames | cuts found | ball in frame 431 | request |
|---|---|---|---|---|---|
| 16 to 24 s (starts at the key frame before, 13.2 s) | 3.8 MB | 270 | 506, 578 | found, 0.89 | 8.0 s |
| 0 to 30 s | 10.3 MB | 750 | 506, 578 | found, 0.89 | 13.4 s |

- Pieces are cut without encoding again. A request may be about 20 MB, so about 14 MB of video. This 52 MB file would take at least 4 pieces.
- Not done: joining the cuts of several pieces (they need some overlap, as in `pipeline/cuts_cloud/`), other clips.
- The picture handed on differs from our own reading by 1.3 grey levels of 255 on average. The cause was not looked into.
- `decoders.py`: cv2 and ffmpeg in the sandbox both open the stored VP9 file.

## Roboflow's own ways to take a video (from the docs, not tested)

| Way | Whole file | Note |
|---|---|---|
| Cloud Jobs (was Batch Processing) | yes | Needs a published Workflow with one image input, which gets one frame at a time. Results as JSONL or CSV, kept 7 days. Models at half price; Python blocks at 500 s a credit, at least 0.1 s a run |
| WebRTC with a video file | yes | Marked deprecated, still running. 0.75 to 2 credits an hour |
| Cloud Streaming | no, live cameras | |

Whether a Python block keeps state from frame to frame in a Cloud Job is not promised: the docs say module variables persist, but may be lost at any time.

Refused by the key helper (read from its list, not sent):
- `POST https://api.roboflow.com/data-staging/v1/external/3d-sports/batches/{batch}/upload/video`
- `POST https://api.roboflow.com/batch-processing/v1/external/3d-sports/jobs/{job}`
- `GET` on that job, and on `/data-staging/v1/external/3d-sports/batches/{batch}/parts` and `/list`
- WebRTC: `POST https://serverless.roboflow.com/initialise_webrtc_worker`
