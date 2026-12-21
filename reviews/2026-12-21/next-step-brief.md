# Second opinion wanted: what to do next (train a pose model, label a second clip, or both at once)

You are reviewing a small research project. Answer in at most 450 words. Be concrete and say where you disagree with the options as framed. Do not assume any option is preferred.

## Project
Goal: from broadcast replay footage of one football (soccer) action, recover the player's 3D pose sequence in metres on the pitch, using a commercial computer-vision platform where possible (hosted models, training, pipelines). One stated output is a fine-tuned 2D pose (keypoint) model for footballers in broadcast footage, 16 joints (head, neck, shoulders, elbows, wrists, hips, knees, ankles, toes), which the platform can train (a DETR-style keypoint model).

## What is true today
- Clip A (1080p60, one bicycle kick, 5 replay cameras, cameras solved per frame from pitch lines). A hand-guided 3D body exists for about 210 frames, built from by-eye joint marks in several cameras plus a fit with bone-length and smoothness priors. Projected into the cameras it yields 193 labelled pictures (crops around one player; 4 cameras; one player, one kit, one stadium, one evening). Known weak spots: toes; arms in some frames (in at least one frame a single-image model's arms were visibly better).
- Clip B (1080p25, a different player's overhead kick, different match): cameras solved for 5 of 7 shots; 61 pictures labelled by eye by one vision-language model, not cross-checked; no 3D body. Camera check on player height fails the project's own 4% limit in some shots, possibly replay timing.
- New today: an automatic chain with no hand marks. Promptable segmentation (text + one point) gives the player's outline; a single-image 3D human mesh model (70 keypoints, about 2 cents and 15 s per picture, hosted) gives 2D joints per picture; three-camera triangulation with the solved cameras gives 3D. On 31 moments through the kick of clip A it lands 4–6 cm (median) from the hand-guided body, 9 cm for toes, long tails (p90 about 20 cm for elbows/wrists/ankles/toes). It fails on the motion-blurred kicking foot in the 4–6 frames before contact. Left/right swaps in single views were fixed by majority vote over 3 cameras. A joint fit with bone-length and smoothness priors is being added now. Without the outline prompt the mesh model merges overlapping players.
- The licence of the mesh model does not forbid training other models on outputs but is silent on ownership; legal review is pending before anything is released.
- Budget: small (a few dollars per experiment on the hosted mesh model; training credits on the platform are free to the user). One person, limited time.

## Options being weighed
A. Train a first pose model now on clip A's 193 pictures, score it and an untrained stock pose model on clip B's 61 pictures, to get a baseline number.
B. First run the automatic chain on a second clip (B or a new one) to get more varied labels, then train.
C. Both in parallel.

## Questions
1. Which order would you take and why? Is a model trained on 193 pictures of one player worth training at all, even as a baseline?
2. Is the evaluation sound: test labels made by a single vision-language model by eye, on 61 pictures from one other clip? What is the minimum you would do to make the test set trustworthy, given the user will personally check only about 10 pictures?
3. Which labels should training use: the hand-guided body's projections, the automatic chain's per-picture 2D joints, or the automatic chain after triangulation and reprojection? How would you filter bad labels (blurred fast limbs, occlusion)?
4. Training on crops around one player versus whole frames or tiles with all players labelled: which, for a DETR-style keypoint model, given players are 60–180 px tall in 1080p?
5. What is the single most valuable thing this project could show in the next two days of work?
