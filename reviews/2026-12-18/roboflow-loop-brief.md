# Review request: how to run a pose-label and training loop on Roboflow

## What is true today
- Goal: a fine-tuned 2D pose model (16 joints incl. toes) for soccer players in broadcast footage, good on blurred, upside-down and partly hidden players. A second goal is that the pipeline is reusable and uses the Roboflow platform (Workflows, Annotate, Train) as much as possible.
- One goal clip is fully reconstructed in 3D: 213 instants at 60 fps, 2 to 4 broadcast replay angles per instant. Cameras were solved per frame from pitch lines. 2D joints were marked by large vision-language models, hard frames were re-marked by eye, then one fit over the whole movement (constant bone lengths, smoothing, left/right identity tracking) gave 3D joints. Held-out error of the fit against by-eye marks is about 3 to 6 cm. Projecting it back gives roughly 600 to 800 labelled crops of ONE player in ONE match.
- An off-the-shelf pose model failed on this player when upside down (missed him, or legs 24 to 80 px off).
- A second clip (another player, another stadium, 7 angles, 25 fps with slow-motion replays) is downloaded, not processed.
- A local Workflow prototype exists with custom blocks: triangulate joints from several views, project a 3D skeleton into a view. Roboflow has blocks for VLM keypoints, a pitch-keypoint model, dataset upload, and no blocks for cut detection, replay time-sync, camera solving or triangulation.
- A Workflow processes one instant at a time; the accuracy so far came largely from the fit across time and from by-eye correction.

## Two options being considered
A. Train first on the best labels: use the Workflow only to project the finished 3D result into each view and upload images plus keypoint labels to a Roboflow project; review in Annotate; train. Then run the full per-instant loop (pitch model -> camera solve -> pose model -> triangulate -> reproject -> upload) on the second clip using that first model.
B. Run the full per-instant loop inside the Workflow on the first clip from the start, accept rougher labels, and iterate.

## What we want judged
1. Which option, or a different one, and why. Be concrete about order of steps.
2. Is 600 to 800 crops of one player worth training on at all, and how should it be split/augmented and evaluated so the result is not misleading?
3. Where should the across-time fit live if the Workflow is per-instant? Is forcing it into Workflows a mistake?
4. The biggest risk we are not seeing.
5. What you would cut.

Do not assume facts about Roboflow features beyond those stated; flag anything we must verify. Answer in at most 350 words, numbered to match.
