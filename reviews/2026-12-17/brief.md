# Review request: 3D pose of a soccer kick from broadcast replays

You are an independent reviewer with expertise in multi-view geometry and sports biomechanics. Be direct and specific. Say when the evidence is not enough. Maximum 900 words.

## Goal
Take a public highlight video of a goal seen from several replay angles, solve each camera from the pitch markings, and reconstruct the scorer's 3D pose, with leg measurements. Longer term: use the cross-camera check to make and filter keypoint labels, then fine-tune a single-image pose model (RF-DETR Pose) for hard poses such as kicks. Pieces that work would move into Roboflow Workflows.

Test case: Christian Pulisic's bicycle kick, USA v Haiti. Broadcast video, 1080p, 60 fps file, no sound, replays possibly slowed. One moment so far: ball contact.

## What has been done
1. Contact frame picked by eye in six angles. Each could be about one frame off.
2. Cameras solved from hand-marked pitch lines and goal frame. World axes: x into the pitch, y along the goal line, z up, metres.
   - live: single frame, line fit 0.4 px. 69 m away, sight direction to player (-0.65, 0.75, -0.14), 0.79 px per cm.
   - side: single frame, 0.6 px. 53 m, (-0.18, 0.97, -0.18), 0.78 px per cm.
   - front: 12 frames of one pan-tilt-zoom shot, shared position, 1 px. 104 m, (-1.00, -0.07, -0.07), 1.41 px per cm. Leave-one-line-out moves sight lines near him by 1 cm at most.
   - low: 34 frames, shared position, 1.6 px. 31 m, (-0.19, 0.98, -0.01), 3.28 px per cm. Pre-contact-only or post-contact-only solves move sight lines about 3 cm. Possibly a slightly moving camera.
   - in-goal: wide angle, static, 14 m, (0.65, -0.76, -0.03), 0.69 px per cm. Not accurate enough; check only, not in the fit.
   - close-up: not solved, no pitch lines at contact.
   - Check never used in solving: the penalty spot from live + side is about 7 cm off.
3. Joints: a stock pose model missed him in upright crops; on rotated crops the kicking leg was 24 to 80 px off. An AI agent then marked all joints by eye in two blind passes, without seeing any 3D result. The passes agree to about 2 to 5 px in live, side and front, and 3 to 19 px in low. No human has marked joints.
4. Weighted triangulation, no body constraints (live, side, front, low):
   - Thighs: kicking 30 cm, trailing 35 cm. Shins: 33 and 35 cm. Typical for a man of about 1.78 m: thigh 40 to 46, shin 40 to 45.
   - Upper arm 33 cm, forearm 30 cm, hip width 20 cm (all plausible).
   - Leave one view out, median error: live 10.0, side 6.9, front 12.6, low 7.6 cm. Target about 5 cm.
   - Kicking knee 153 degrees, 5-95% range 114 to 170. Trailing knee 114, range 96 to 126. Target within 10 degrees.
   - A version with soft bone-length priors gives almost the same knee angles.

## Residuals: projected 3D joint minus the mark, converted to cm at the player (right, down)
- live: head (3,-3), shoulder (8,-5), elbow (10,-6), wrist (8,2), kick hip (-7,-5), trail hip (1,-1), kick knee (0,1), trail knee (16,1), kick ankle (1,5), trail ankle (7,-6), kick toe (0,-1), trail toe (9,-5), ball (4,1)
- side: head (1,2), shoulder (2,4), elbow (1,6), wrist (2,5), kick hip (3,-2), trail hip (6,-2), kick knee (0,-1), trail knee (-2,-1), kick ankle (-1,5), trail ankle (-2,-1), kick toe (0,1), trail toe (-1,-1), ball (-7,3)
- front: all within about 1 cm sideways; down: -4 to +5
- low: head (-5,1), shoulder (-6,-2), elbow (-5,0), wrist (-4,1), trail hip (-9,-8), trail knee (-2,-1), trail ankle (4,1), trail toe (5,-4), ball (6,-5)
- in-goal (not in the fit): mean (-14,-9), every joint left, nearly all up

Low's marks have large assigned uncertainty, so it has little weight. Side and low look in almost the same direction.

## Explanations considered, none tested
A. The contact frames are out of step by up to about a frame. B. Remaining camera errors. C. Biased joint marks, especially hips and ankles. D. Weak geometry. E. Something else.

## Ideas for moving forward, in no order
- Mark frames either side of contact in every view and solve for time offsets
- A person marks the joints independently
- Fit a body model with constant bone lengths over many frames
- Solve the close-up from other evidence
- Run a large vision model or a different pose model on the same frames
- Film our own kick with several phones, where the truth can be measured
- Move to an easier clip, such as a penalty

## Images
1. The six contact frames. 2. Top: raw crops. Below: marks and reprojected skeletons, without and with bone priors. 3. The 3D skeleton.

## Questions
1. What best explains the short leg bones and the residual pattern? Rank A to E with the evidence for each, and say what the numbers rule out.
2. What single experiment next would best separate these explanations? State the result that would change your mind.
3. Are the targets (5 cm, 10 degrees) realistic for this footage?
4. Is the overall approach sound, and what would you do differently? Give your own way forward as the next three steps, with a point at which to stop and change approach.
5. Is the plan to fine-tune a pose model from cross-camera-checked labels sensible? What is its biggest flaw?
6. What have we missed or got wrong, including in the pictures?
