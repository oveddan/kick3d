# Review request: design of a per-frame camera block for sports broadcast video

## Context
- Goal: a reusable block (a custom Python block in Roboflow Workflows, later perhaps a built-in one) that takes broadcast video frames of a field sport and outputs, per frame, the full camera (position, rotation, focal length, lens distortion) plus an error score. Downstream uses: placing players on the pitch, combining several broadcast angles into 3D joint positions, and projecting 3D joints back into each angle as 2D pose training labels. Label accuracy needed: a few pixels on a player about 130 to 400 px tall.
- It must run frame by frame over a shot, keep memory between frames, and cope with cuts between shots, replays (including slow motion), zooming and panning cameras, cameras that may also move (rail, handheld, crane), wide-angle fixed cameras inside the goal, players occluding lines, advertising boards and shadows.
- Inputs available per frame: the image; keypoints from a field-keypoint model (noisy, sometimes few); player boxes or masks from a detector; a field template in metres with lines, corners, penalty spot, posts and crossbar.

## What exists today
- Our solver: start from corners where traced lines cross (PnP), then scipy least_squares with a soft-L1 loss on the distance from marked paint pixels to the NAMED template line each belongs to. A whole shot is solved together with one shared position and one radial distortion term, rotation and focal per frame; background feature matches tie neighbouring frames. Principal point fixed at the image centre. It needed lines traced by hand. An angle with no traced lines got one camera reused for all frames, and labels there were visibly shifted.
- Reference code we compared with ("Soccer On Your Tabletop"): first frame from clicked correspondences (focal grid search + solvePnPRansac); then per frame: edge map with players masked out, distance transform, render the ground-plane field template through the starting camera, and minimise the sum of distance-transform values at the projected template points over 3 rotation angles, focal and 3 translation numbers with scipy minimize (Powell). Each frame starts from the previous frame's result. No distortion, no robust loss, no temporal smoothing, no failure check.

## Design being considered
1. Start: camera from the field-keypoint model (PnP with focal search) on the first frame of a shot.
2. Refine every frame against a distance-to-paint map (players masked out), starting from the previous frame's camera, with position free.
3. Keep from our solver: robust loss, lens distortion (shared per shot), posts and crossbar in the template, smoothness over time.
4. Score every frame by the remaining distance between drawn lines and paint. If the score is bad, do not pass that camera forward; restart from the field model's keypoints. The same rule handles cuts.
5. Decide per shot, on held-back features, whether position is fixed (tripod) or moving.
6. Only frames whose camera passes supply training labels.

## What we want judged
1. Is this the right design? What would you change, and what is the most likely way it fails in practice?
2. Correspondence-free distance-map refinement versus named points and lines: which should be primary, and how should they be combined? How to stop the refinement locking onto the wrong parallel line, a board edge or a shadow?
3. Parameterisation: free position per frame, fixed per shot, or a prior? How to handle the focal length / distance ambiguity when few lines are visible (for example only the penalty area)? Should principal point and distortion be estimated, and when?
4. The error score: is line-to-paint distance enough to certify a camera for labelling players, given that it only measures the ground plane and the goal frame? What else is cheap and automatic?
5. Frame-by-frame filtering versus solving a whole shot at once (smoother, but not streaming): what is the right split for a block that runs per frame?
6. Published methods or known pitfalls we should check our design against. Name them, and flag anything you are unsure of.

Answer in at most 400 words, numbered to match. Be blunt.
