# Review request: how to split a video-to-3D pipeline between a hosted workflow platform and a laptop

Please judge the plan below. Say where it is wrong or wasteful and what you would do instead. Do not be polite about it. At most 500 words. Number your points and put the most important first.

## What exists

A pipeline that takes a broadcast clip of one soccer kick with its replays (several camera angles of the same kick, about 60 to 110 s of video, 25 to 60 fps) and produces a 3D skeleton of the kicker in metres, a short 3D motion around the kick, and the ball's 3D position and launch speed. Steps:

1. Cut the video into shots.
2. Pick the shots that show the kick (a vision LLM looks at contact sheets).
3. In each picked shot, find the exact frame where the boot meets the ball. This frame is the time alignment between the camera angles.
4. Solve each view's camera from the pitch markings: two pretrained networks (265 MB each, PyTorch, find pitch keypoints and lines), then about 1,200 lines of our own solver and checks.
5. Find the kicker's 2D joints in each view. Two options: a large open pose model that also gives toes (runs on the laptop), or our own fine-tune of the platform's keypoint detector (hosted, 17 body joints, no toes; as good on ankles as the large model on hand-marked pictures, worse at naming left and right, which a later multi-view step corrects).
6. Find the ball in each view (our hosted detector, a hosted segmentation model as backup).
7. Triangulate the body, settle left and right over all views and the whole time window, build the motion, the ball track and its speed. Pure numeric code.

All of it works on a laptop today, in about 50 to 110 s a clip. It is to be shown in a 4-minute internal demo in six days, to engineers of the company that makes the hosted platform. About two working days are left. The aims of the demo: show how much of this the platform can already do, and say precisely what it is missing.

## The hosted platform, as measured

- A workflow is a graph of blocks sent as JSON and run on the platform. Blocks: hosted models (our fine-tunes included), a vision-LLM block (one picture per question), crop/resize/draw, and custom Python blocks (numpy and OpenCV run; whether PyTorch, a GPU or large weights are available is being checked now).
- No video file as input: frames are cut on the laptop and sent as pictures. No state between requests. No loops.
- Already running hosted and matching the laptop: steps 1 (in overlapping chunks joined by a script), 2, 5 with our fine-tune, 6, and the single-instant 3D body of step 7.
- Not hosted: step 3 exact (only a rough single-question version: right to within one tile of a 36-tile sheet on 16 of 35 known kicks), step 4, the motion and ball part of step 7.
- The two pitch models the platform hosts publicly were tested earlier: 46 to 376 px off, against about 5 px for the two networks we use.

## Step 3 today, on the laptop

A decision-style LLM is asked on every 10th frame "has the ball already been kicked?" and the no-to-yes jump gives a rough frame. The kicker is boxed in three frames. Then every frame from 0.75 s before to 0.05 s after, cropped on the kicker, is laid out as numbered tiles and a vision LLM names the tile where the boot strikes the ball; under 0.85 stated confidence no frame is given. Within 2 frames of the known frame on 29 of 32 kicks with good labels; no answer on about 12 of 64 picked shots; answers vary a little between runs.

## The plan under review

A. Two workflows. A hosted one with everything the platform can run (cuts, shot picking, contact frame, ball per picture, the 3D maths with joints as an input). A local one, run with the platform's open-source engine on the laptop, for what it cannot: the large pose model with toes, and the camera networks and solver unless a hosted route is found. A thin script passes results between them.

B. Step 3 hosted as a bracketed search: once the kick is known to lie between two frames, show the LLM a short strip of consecutive frames around the middle (a single frame cannot show whether the ball has been struck), ask "before, in tile k, or after", and halve until the frame is found. One picture per question, so it fits the LLM block. Either one request per round driven by a script, or the rounds unrolled inside one workflow.

C. Step 7's motion and ball maths as a custom Python block, in chunks if one request cannot carry about 46 instants times up to 6 views.

D. Step 4: only find out what stops it (sandbox contents, whether custom weights can be hosted, what a pitch model trained on the platform would need). No training of a pitch model before the demo.

## Questions

1. Is the two-workflow split (A) the right shape for this demo, or is there a better one given two working days?
2. Is the bracketed search with strips (B) sound? What would you change: strip length, how to handle answers that are not consistent, a non-LLM signal (ball track, foot speed from pose, audio) instead of or beside the LLM?
3. For the camera (D): is "find out only" right, or is one of the routes worth building now?
4. What in this plan is not worth doing before the demo?
5. What is the most likely way this goes wrong in front of the audience?
