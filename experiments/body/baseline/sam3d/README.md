# SAM 3D Body baseline (single image, hosted) against our multi-camera body

Meta's SAM 3D Body estimates a 3D human body from ONE picture. fal.ai hosts it as `fal-ai/sam-3/3d-body`. This folder sends crops of
Pulisic (live and side replay views) to it, then measures how far its answer is from our reconstruction (`scene/kick.json`, built from
several cameras). It is a baseline: "what you get from one picture and a paid API, without our cameras."

**Status: prepared and rehearsed only.** No real key was read, no real call made, no money spent. The rehearsal used a stub server and a fake key.

## What fal's public pages confirmed (fal.ai/models/fal-ai/sam-3/3d-body, its /api page and /llms.txt, read 2026-12-21)
- Endpoint `POST https://queue.fal.run/fal-ai/sam-3/3d-body`; header `Authorization: Key <FAL_KEY>`; queue flow: submit, poll status
  (`IN_QUEUE`, `IN_PROGRESS`, `COMPLETED`), fetch result. Submit returns `request_id`, `status_url`, `response_url`; we use those URLs as given
  (fal's queue page warns that status and result paths use owner/app, not the full model id).
- Input: `image_url` (required, "URL of the image containing humans"), `mask_url` (optional binary mask, white = person; skips automatic detection;
  the box is computed from the mask), `export_meshes` (default true, one .ply per person), `include_3d_keypoints` (default true),
  `include_mhr_params` (default true; false returns keypoints and camera parameters only). There is no box or text prompt.
- Output: `model_glb`, `visualization`, `meshes` (files with `url`, `content_type`, `file_name`, `file_size`), and `metadata` with `num_people`,
  `keypoint_names` (70 MHR names, index i matches index i of both keypoint arrays) and `people[]`: `person_id`, `bbox [x_min,y_min,x_max,y_max]`,
  `focal_length`, `pred_cam_t [tx,ty,tz]`, `keypoints_2d` ("image coordinates"), `keypoints_3d` ("camera space"), `pred_joint_coords` ("world space"),
  plus optional MHR parameter fields.
- Price: $0.02 per unit. Files: "URL that fal can access" or upload with the SDK.
- A "Commercial use" tag is shown on the model page.

## What the pages do NOT say (so the code does not rely on it)
- Units of any coordinate, `focal_length` or `pred_cam_t`; the axis convention of `keypoints_3d`; whether `pred_cam_t` must be added to the 3D points; the origin of image coordinates.
- The 70 keypoint names and their order (the page only says they exist). We use the response's own `keypoint_names`; only if absent do we fall back to
  an order written from memory of Meta's repo (marked "assumed" in the output).
- What a "unit" is for pricing; image formats or size limits; whether a data URI is accepted for `image_url`; rate limits; what happens when nobody is found.
- The licence or usage rights. The page shows only the "Commercial use" tag and no licence text, terms or link.
- The shape of `people[]` entries beyond the field list: the example response on the page has empty `people`. (The page's example also lists `meshes` as a .png and `model_glb` as a bare string, contradicting its own schema.) The parser therefore looks for `people`, `keypoint_names` anywhere in the answer and accepts `keypoints_3d` or `pred_keypoints_3d`.

## What is assumed (each is a switch or is detected, and is printed in the report)
1. **Sending files**: as a base64 data URI in `image_url` (`--send data-uri`, default). Not confirmed for this model. If fal answers 422/400 at the very first image, rerun with `--send storage` (fal's upload route; endpoint taken from fal's client libraries, never exercised here) and only one $0.02 call is lost.
2. One image = one billing unit = $0.02 (`--est` changes it).
3. `keypoints_2d` are pixels of the image we sent, `focal_length` is in the same pixels, principal point at its centre.
4. Axis convention and units: `compare.py` tries four (OpenCV axes or y/z flipped, with or without adding `pred_cam_t`) and keeps the one whose projection with `focal_length` best matches the model's own `keypoints_2d` over all images; units are guessed from skeleton size. Override with `--conv`, `--units`.
5. The model's camera looks at the middle of the crop; we rotate its frame onto our camera with the smallest tilt (no roll).
6. Our `head` is the model's mean of the two ears (else nose); `toe` is the big toe; `neck` is its neck point.
7. Several people in a crop: the one whose 2D centre is nearest our reference body is used.

## Files
- `run_sam3d.py` picks frames, cuts crops, calls the API, saves raw answers. `compare.py` makes the report. `common.py` shared helpers.
- `rehearse.py` stub server + fake key proof. `out/` (crops, index.json, raw answers, meshes, cost.log) and `report/` (summary.json, summary.md, compare.png) appear after runs.
- The default frame choice: 20 instants spread over -110..+90 frames from ball contact (60 fps), the nearest offset where the live view's camera verdict is "good"; the same 20 in the side view where its verdict is also good. That is 40 images (crops of at least 256 px, padded 35% each side around his joints, native resolution).

## How to run
```
cd <project folder>
uv run -q python experiments/body/baseline/sam3d/run_sam3d.py --dry-run              # crops + count + estimated cost; no key, no network
uv run -q python experiments/body/baseline/sam3d/run_sam3d.py                         # the real run: one 1Password prompt, 40 calls, cap $1.00
uv run -q --with matplotlib python experiments/body/baseline/sam3d/compare.py        # report/summary.json, summary.md, compare.png
uv run -q --with matplotlib python experiments/body/baseline/sam3d/rehearse.py       # the rehearsal (stub, fake key)
```
The key comes from the 1Password item named by `KICK3D_OP_FAL_ITEM` in the account named by `KICK3D_OP_FAL_ACCOUNT`, field
**`credential`** (`tools/keyhelper/README.md`), read once per process and held in memory only.
Other options: `--view live,side,front`, `--offsets -60,-20,0` / `--offsets -8:8` / `--offsets all`, `--n 20`, `--range -110 90`, `--full`
(whole 1080p frame plus a rectangle mask over him, the only box-like prompt the API has; needs a second file per call), `--cap`, `--glb`, `--pad`.
Kicking-foot speed (part f) needs images at most 4 frames apart, e.g. `--offsets -8:8 --view live` (17 images, $0.34).
Reruns skip finished images; the cap counts everything already in `out/cost.log`.

## Three variants of the same 40 images (native, zoom, full frame)
Each variant has its own `--out` folder, so its own crops, raw answers, `cost.log` and cost cap ($1.00 each). A folder that already holds answers
refuses a run with a different `--zoom`, `--full` or `--pad`; crops cached with another zoom are rebuilt, not reused.
```
cd <project folder>
uv run -q python experiments/body/baseline/sam3d/run_sam3d.py --zoom 4 --out experiments/body/baseline/sam3d/out_zoom4   # padded crop enlarged 4x (Lanczos): 1024 px
uv run -q python experiments/body/baseline/sam3d/run_sam3d.py --full --out experiments/body/baseline/sam3d/out_full      # whole 1920x1080 frame + rectangle mask
uv run -q --with matplotlib python experiments/body/baseline/sam3d/compare.py --runs native=experiments/body/baseline/sam3d/out zoom4=experiments/body/baseline/sam3d/out_zoom4 full=experiments/body/baseline/sam3d/out_full
```
`--zoom` with `--full` is an error. The compare writes per-run reports and `side_by_side.json/.md` and `runs.png` under `experiments/body/baseline/sam3d/compare/` (never inside an out folder);
one folder alone still goes to `report/`. Pixel mapping in compare.py: the model's `keypoints_2d` and `focal_length` are in pixels of the image sent, so
frame pixel = keypoint / zoom + crop corner, focal in frame pixels = focal / zoom; full frame = no offset, zoom 1.
(`--offsets -60,-20` now works; argparse used to read it as a flag.)

## Cost (at $0.02 per call, if one image is one unit)
- 40 images (default): **$0.80**, under the $1.00 cap.
- All good frames of one view, offsets -110..+90 = 201 images: **$4.02** (raise `--cap`).
- `--full` mode may bill the same per call; unknown.

## Rehearsal (22 of 22 checks passed)
Stub server imitating the documented shape, built from our body plus 5 cm noise per axis, a different focal length, flipped y/z, injected 0.30 m
depth error and 3 swapped-leg frames. Proved: dry run reads no key and makes no call; one key read per process (none when nothing is left);
fake key in no file or output even when a 503 reply echoed the Authorization header; cap $0.30 stopped after 15 calls; the rerun sent only the other 25;
the cap counts earlier runs; `compare.py` found the axis convention, the injected joint error (8.69 cm, measured 8.69 cm), the 0.30 m depth error, and exactly the 3 swapped frames.
This proves the pipeline, not what the real model will do.

## Licence
The model is released by Meta under the SAM License (Meta's own terms; read them before using results beyond this comparison). fal's page
for the hosted endpoint states no licence text; it shows only a "Commercial use" tag, and the pages we read say nothing more about usage rights
of the outputs. Our footage is broadcast video: treat the crops and outputs as private test material.
