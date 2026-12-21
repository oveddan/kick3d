**1. Next step & what to stop**
**Next:** Automate camera calibration and scale testing from 2 clips to 20+. At $N=2$, your VLM and triangulation numbers are anecdotal. Keep detection, SAM 3, pitch keypoints, and 2D fine-tuning on the hosted platform; offload what it cannot do natively—global bundle adjustment, continuous-time triangulation, and sub-frame sync—to custom Python or external compute.
**Stop:** Drop your histogram cut detector (TransNetV2 won) and mask-overlap scoring. Stop tuning smoothness until you fix the input bug below.

**2. Fixing the kicking foot**
Your pipeline causes this failure: SAM 3 drops the motion-blurred leg, and passing that truncated mask to SAM 3D Body blinds it to the foot.
* **Unblind the detector:** Dilate masks heavily around limbs or run an unmasked 2D detector (e.g., ViTPose) on a loose crop so it actually sees the blur streak.
* **Use the ball:** You already fit the 3D ball—add a foot-to-ball contact constraint at impact.
* **Fix time and smoothness:** A kicking foot (~25 m/s) moves ~40 cm per 60 fps frame and hits an impulse. Smoothness priors pull it off-peak, and integer-frame sync fails here: optimize *continuous* sub-frame clock offsets per replay, relax smoothness at impact, and down-weight views by local motion blur. Do not count on higher-fps broadcast sources.

**3. Fine-tuning on reprojected 3D labels**
Sound as multi-view bootstrapping *only* with ruthless filtering: keep frames with $\ge 3$ views, <3 px reprojection residual, and low leave-one-out variance. Explicitly exclude blurred pre-contact frames until Q2 is solved, or you will train the model to reproduce your worst errors.
Do not evaluate without ground truth. Hand-labelling 200 hard, blurred acrobatic frames takes one afternoon; skipping it will get the model dismissed.

**4. Camera calibration**
Use **both**: a learned pitch-line/keypoint model (e.g., SoccerNet/PnLCalib architectures) for absolute anchoring, plus feature tracking or optical flow (e.g., LightGlue) to bridge sparse-line frames, solved jointly via per-shot bundle adjustment with a fixed camera centre.
At broadcast ranges (~40 m, $f \approx 2000$ px), 1 px $\approx$ 2 cm. Triangulating a foot to 3–5 cm requires **1–2 px** calibration error *and* sub-frame sync.

**5. Convincing sceptical CV engineers**
CoM gravity does not validate limbs. Present:
* **Held-out view reprojection error** (pixels, stratified by joint and blur) from leave-one-shot-out fits.
* **Mocap or synthetic validation** (e.g., AthletePose3D, or rendered replays with simulated broadcast optics and motion blur) to establish true metric error.
* **Unconstrained physical checks:** planted-foot ground contact ($z=0$), foot-ball distance at impact, and raw bone-length variance *before* imposing constant-bone constraints.
* **Unfiltered overlays:** 3D skeletons projected onto held-out broadcast views, including your worst 10% of frames.

cost: $0.0803
tokens: 1077 in, 5141 out