# Review request: staging of a video-to-3D-pose pipeline, and whether depth models help

## Context
- Goal: drop in a sports highlight video (several broadcast angles and replays of one action), get a 3D pose sequence of a player in metres with per-joint uncertainty. It should be built from small reusable blocks in Roboflow Workflows (custom Python blocks first, later proposed as built-ins) and use Roboflow models where they exist.
- Facts checked today: Roboflow's existing video blocks (ByteTrack, SAM video trackers, time-in-zone) run one frame at a time under a video pipeline; each frame carries video metadata (video id, frame number, fps, total frames for files) and the block keeps state per video id. Custom blocks can also be declared to take a whole batch in one call. In the cloud, a custom block's memory can be lost when a container restarts. No built-in blocks exist for cut detection, camera solving from field lines, replay time-sync, triangulation or fitting across time.
- Accuracy so far came from: per-frame cameras solved from pitch lines and checked; 2D joints from several angles; one fit across time with constant bone lengths, smoothing and left/right identity checks.

## Staging being considered
Stage 1, frames to observations (streaming, one frame at a time, Roboflow's pattern): field keypoints, player detection, tracking, 2D pose, cut detection, a first-pass camera. Output per frame: a small record (camera, error scores, tracks, 2D joints with confidence, ball).
Stage 2, observations to sequence (one call, no images): refine each shot's camera jointly over its frames, line up replays in time, match the player across angles, triangulate, fit across time, run checks, output the 3D sequence.
Alternatives considered: (a) send every frame into one block at once; (b) everything streaming with per-frame memory only; (c) a collecting block that runs stage 2 when the last frame arrives, inside one Workflow.

## A separate question: depth or 3D models
Known weak spot: in one clip, for the first half second only two cameras 29 degrees apart see the player, so depth along their shared line of sight is uncertain by about 15 cm, and no other camera in that footage can help. Fitted hip joints also come out slightly narrow (15 cm apart).
Ideas raised: monocular depth estimation models; single-image 3D human pose or body-mesh models (which give a full 3D body with human shape priors from one view); using a large vision-language model's depth or spatial judgement. It was suggested these may be overkill.

## What we want judged
1. Is the two-stage split right? What would you change? Which alternative is better and when?
2. What exactly should the per-frame record contain so stage 2 never needs the images again, and what is the risk in dropping the images (for example, refinement that needs paint pixels)?
3. How should stage 1 and stage 2 be connected in a block-based workflow system: one workflow with a collecting block, or two workflows? Consider reruns, debugging, cloud restarts and partial results.
4. Depth and 3D models: would monocular depth, single-view 3D pose or body-mesh models, or a vision-language model's spatial judgement actually reduce the 15 cm depth uncertainty and fix narrow hips? Which is worth trying first, how should it enter the fit (as a prior, with what weight), and what are the traps (scale ambiguity, bias on unusual poses such as an overhead kick, upside-down bodies, motion blur)? Say plainly if it is overkill.
5. The single most valuable next step.

Do not assume Roboflow features beyond those stated. Name specific models or papers only if you are confident, and flag uncertainty. At most 400 words, numbered to match. Be blunt.
