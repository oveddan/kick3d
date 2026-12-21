# Review request: where to take a multi-replay 3D pose pipeline next

You are reviewing a small research project. Be direct and critical. Maximum 450 words. Do not restate the brief.

## Goal
Drop in a football highlight video (one live shot plus several broadcast replays of the same action) and get out the main player's 3D joint positions over time, in metres, on the pitch. We want as much as possible to run on a hosted computer-vision platform that offers object detection, segmentation (SAM 3), keypoint models, custom Python blocks and model fine-tuning, and we want a list of what that platform cannot do. A fine-tuned 2D keypoint model for acrobatic football poses is a hoped-for output.

## What exists and has been measured today
1. **Cuts.** Benchmarked on 8 hand-labelled highlight videos, 122 transitions. TransNetV2: F1 0.975. Our histogram/blend detector: 0.927, with false cuts from LED ad boards and pans. An audit of every disagreement upheld the labels.
2. **Picking the shots that show the action.** A vision-language model labels each shot independently from a 6-frame contact sheet; one consolidation call groups shots showing the same action. On 2 videos: 14 of 14 true action shots found, 0 false. Contact frame only to within about 0.5 s. A first design that told every call an early guess of "the main action" failed badly (1 of 5).
3. **Cameras.** Solved per frame from pitch lines marked by hand (pan, tilt, focal, one distortion term, shared position per shot). 1 to 3 px on the lines. Frames with too few lines are lost. No learned pitch-keypoint model has been tried yet.
4. **Sync.** Ball contact frame, or one ball flight fitted through all shots. Freeing each replay's clock by ±1 frame did not reduce cross-view disagreement.
5. **Player outline.** SAM 3 with a text prompt, plus one hand-placed point per shot to choose the player, then tracking by mask overlap and kit colour.
6. **Joints per picture.** A single-image 3D body model (SAM 3D Body) given the crop and the mask. Without the mask it merges overlapping players. It gives no pitch position and wrong absolute depth (2 m).
7. **Triangulation and fit.** The model's 2D joints from 3 to 5 cameras are triangulated with our cameras, then one body is fitted over continuous time (shared bone lengths, smoothness, robust loss), which handles replays at different speeds.
   - Clip A (bicycle kick, 3 cameras, 60 fps): agrees with an older hand-marked 3D body to 5 cm median. Arms look better than the hand-marked body in some frames. The blurred kicking foot is wrong in the 2 to 3 frames before contact, when two views agree on a wrong place.
   - Clip B (overhead kick, 5 replays, 25 fps, two at one-third speed, no hand-marked joints at all): recognisably correct motion. Leave-one-shot-out error 2.6 to 5.1% of body height (median), ankles and toes 5 to 14%. Free-fall acceleration of the centre of mass comes out at -9.9 m/s². Foot speed is not stable enough to quote.
8. **A check that failed.** Scoring bodies against the segmentation outline does not catch the known bad foot (the outline drops the blurred leg) and is biased, because the body model was given that same outline as input.

## Still done by hand
Pitch lines for the camera; one point per shot to choose the player.

## Questions
1. What is the single most valuable next step, and what should we stop doing?
2. The kicking foot near contact is the measurement people care about most and the one we get wrong. What would you try: a ball-contact constraint in the fit, a physics or kinematic prior, per-view confidence from motion blur, a different 2D detector for feet, higher frame rate sources, something else?
3. Is it sound to fine-tune a 2D keypoint model on labels made by this pipeline (reprojected fitted 3D joints)? What would make those labels trustworthy enough, and how should the result be evaluated without hand-marked ground truth?
4. For the camera, would you replace hand-marked lines with a learned pitch-keypoint model, optical-flow carry between frames, or both? What accuracy is needed for triangulating a foot to a few centimetres?
5. What is the most convincing way to show accuracy to sceptical computer-vision engineers when no ground truth exists?
