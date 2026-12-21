# Second opinion wanted: our findings, our plan, and what to run in parallel

Answer in at most 550 words. Be concrete. Say what you would drop, what you would reorder, and which workstreams can safely run at the same time. Do not assume our plan is right.

## Project
From broadcast replay footage of one football action, recover the player's 3D pose sequence in metres on the pitch, using a commercial computer-vision platform (hosted models, training, visual pipelines with custom Python blocks) as much as possible. Wanted outputs: (1) a "drop in a video, get the 3D pose sequence" pipeline on that platform; (2) a fine-tuned 16-joint 2D pose model for footballers in broadcast footage; (3) a written list of what the platform can do, what is missing, and what we had to build; (4) a demo of a second clip. One person directing; work is done by AI agents that can run several jobs at once; a few dollars per experiment; platform training credits are free.

## Findings so far
1. Cameras: each replay camera is solved per frame from pitch lines (named line features + distortion, joint solve per shot). Paint error 1–3 px. Replays are synchronised by ball contact; clip A is 60 fps, clip B 25 fps.
2. Clip A (one bicycle kick, 5 cameras): a hand-guided 3D body for ~210 frames (by-eye joint marks in several cameras + fit with bone-length/smoothness priors). A withholding test showed depth is ±7 cm early on with two cameras 29° apart; priors add under 2 cm. This is the v1 demo and must not change.
3. A hosted single-image 3D human mesh model (70 keypoints, 2 cents/picture): from one picture its 2D joints are about as good as our marks (better arms in at least one frame), its pose is ~10 cm off ours upright and ~23 cm mid-kick, and its depth/position are metres off. Enlarging the crop 4× changes nothing. Without a player outline it merges overlapping players; with an outline from promptable segmentation (text + one point) it finds the right player in every hard frame tested.
4. Automatic chain, no hand marks: segmentation outline → mesh model 2D joints → three-camera triangulation with our cameras. Over 31 moments through the kick it is 4–6 cm (median) from the hand-guided body (toes 9 cm), hip height within 2 cm, pitch position within 4 cm; long tails (p90 ~20 cm for elbows, wrists, ankles, toes). Left/right swaps in single views were fixed by majority vote. It fails on the motion-blurred kicking foot in the 4–6 frames before contact, so peak foot speed is not measurable from it. A joint fit with shared bone lengths, smoothness and outlier rejection is being run now. The "which player" point still comes from our existing body; a tracker must supply it.
5. Clip B (another player's overhead kick): cameras solved for 5 of 7 shots; a player-height check fails our 4% limit (9–15%), suspected replay timing at 25 fps, untested. 61 pictures labelled by eye by one vision-language model, unchecked.
6. Platform facts: has promptable segmentation (hosted + pipeline blocks), a video tracker block (local GPU only), a field-keypoint model, DETR-style keypoint training; does NOT have the human mesh model; custom Python blocks run in its cloud but state is not durable; no video-file input kind; our design is two stages (per-frame observations streamed; then one call over stored observations for cameras, sync, triangulation, fit). A cut detector block exists and is tested. Camera-from-field-lines, cross-camera sync, player association and triangulation are not yet blocks.
7. An earlier review (yours, without this wider context) advised: train a pilot model on clip A now, keep clip B held out, and spend training time making B's test labels trustworthy (second blind annotation pass, human check of 10 pictures, PCK at 5%/10% of height) before generating more labels.

## Workstreams we could run
W1. Finish the fit of the automatic chain; decide how to handle the blurred foot.
W2. Pilot training on clip A (193 crops) on the platform; baseline against a stock pose model and the mesh model on clip B's 61 pictures.
W3. Make clip B's test labels trustworthy (second annotator model, disagreement sheet, 10-picture human check).
W4. Fix clip B's replay timing and camera check; run the automatic chain on clip B; build the clip B demo.
W5. Turn pieces into platform blocks/pipeline: camera from field lines, tracker-supplied player point, segmentation, mesh model call from a custom block (unknown whether cloud blocks may call an outside service), triangulation/fit stage.
W6. Write the gaps document (what the platform lacks: mesh model, video input, durable state, multi-view geometry).
W7. A third and fourth clip for variety.

## Questions
1. What order, and which of W1–W7 run in parallel without stepping on each other? Which depend on which?
2. What would you drop or postpone?
3. Where is the plan most likely fooling itself (circular evaluation, overfitting to one clip, hidden manual steps)?
4. Is the automatic chain a better foundation than the hand-guided method for clip B and for training labels? What one test would settle it?
5. What should be shown to the platform's team first, and in what form?
