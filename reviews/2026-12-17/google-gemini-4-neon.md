### 1. Ranking Explanations (A–E)

1. **C — Biased joint marks (primary cause of short leg bones).**  
   All four leg segments are 18–30% short while upper arm (33 cm) is spot-on and forearm (30 cm vs ~26 cm expected) is slightly long. Neither camera shifts nor geometry can shrink four differently oriented leg bones by ~25% while keeping the vertical arm accurate. In `side 3206` and Image 3, both hips are marked distally along their thighs: `kick hip` sits at the upper thigh crease (~15 cm too high) and `trail hip` sits out on the trailing thigh, stretching the shoulder-to-trail-hip torso to ~60+ cm (expected ~51 cm) while cutting ~10 cm off both thighs. The "plausible 20 cm hip width" is an artifact: the hip vector is roughly `(dx=+17, dy=-2, dz=-11)` cm—separated along the legs, not across the pelvis. Ankles are similarly marked slightly proximally on the dark socks/motion blur, and in `live 273` `trail knee` is badly mis-marked (+16 cm error) against the defender.

2. **B — Remaining camera errors (primary cause of systematic residual shifts).**  
   `live` + `side` already miss the *static* penalty spot by 7 cm. Nearly every joint in `live` has a positive horizontal (+3 to +16 cm) and negative vertical (-1 to -6 cm) residual (the reprojected arm sits visibly right of his arm in `live 273`); `low` shifts opposite (-4 to -6 cm); `in-goal` shifts (-14, -9) cm everywhere. Pitch-line fits on $z=0$ poorly constrain extrinsics/focal length/distortion at $z=1\text{–}1.9\text{ m}$. B cannot explain 25% uniform bone shrinkage, however.

3. **A — Time offsets (~1 frame, secondary contributor to fast joints/ball).**  
   `side` and `low` have nearly identical sight lines (~9° apart) yet disagree on the ball by 13 cm horizontally (-7 vs +6) and 8 cm vertically (+3 vs -5)—larger than their ~6 cm upper-body shift. At 15–25 m/s ball/foot speeds, even half a 60 fps frame is 12–20 cm (less if replays are slowed; evidence on exact replay speed is missing). A cannot explain the static penalty-spot error or consistent shortening of both legs.

4. **D — Weak geometry (ruled out globally; severe locally on kicking ankle/toe).**  
   `front` vs `side` is an ~83° baseline—strong globally. However, `kick ankle` and `kick toe` appear unmarked in `front` (and are absent in `low`), leaving only `live` + `side` (a **29.5°** convergence angle). That lets small errors push the kicking foot ~20 cm sideways off the ball in `front 2664` and Image 3, explaining the 56° kicking-knee uncertainty (114–170°).

5. **E — Something else (minor).**  
   Motion blur on the ball/boot and unmodeled lens distortion add error, but standard anthropometry for 1.78 m (~43–44 cm thigh and shin) confirms the targets are not wrong.

---

### 2. Single Best Next Experiment

Have a biomechanics-literate human mark **±2 frames around contact** in `live`, `side`, `front`, and `low` using strict anatomical joint centers (hip acetabulum, knee epicondyle, ankle malleolus), explicitly marking `kick ankle`/`kick toe` in `front` and the penalty spot in all views. Re-triangulate with and without per-view integer/sub-frame time shifts.

This separates C (same-frame human marks immediately test whether leg bones recover to ~40–45 cm), A (ball/foot residuals drop sharply at the true sync offset), and B (constant-sign residuals on slow torso joints and static pitch points isolate camera error).

**What would change my mind:** If careful human anatomical marks on the same frames still yield leg bones <36 cm, or slow torso residuals remain >6 cm without camera-wide directional bias, then C/B are not primary and I would investigate camera scale/distortion failure or larger replay-sync mismatches.

---

### 3. Are 5 cm and 10° Realistic?

**Borderline at contact, and only with multi-frame solving.** At ~0.78 px/cm (`live`/`side`), 2 px marking error (~2.5 cm) plus ~2 cm camera error puts 3–5 cm within reach on slow, visible joints. At ball contact, unsynchronized broadcast feeds can differ by ±0.5 frame (~8–15 cm on a kicking foot at real-time 60 fps), which breaks 5 cm unless solved across frames. For knee angles, 4 cm joint error on a 42 cm bone gives $\sim5.5^\circ$ per joint—making 10° achievable only once bones are ~42 cm, calibration is <2 cm, and `front` constrains the kicking foot.

---

### 4. Overall Approach, Next 3 Steps, and Stop Criterion

The core idea is viable for approximate kinematics, but single-frame triangulation + blind LLM marks + ground-plane-only calibration discards your two strongest constraints: **temporal continuity** (constant bone lengths, smooth trajectories) and **3D calibration cues**.

**Next 3 steps:**
1. **Recalibrate and sync:** Include 3D goal-frame features and lens distortion; require static check points (e.g., penalty spot) to agree to <2 cm across `live`/`side`/`front`. Solve replay speed and sub-frame offsets from the ball trajectory over ±5 frames.
2. **Human multi-frame fit:** Human-label ±5 frames (all joints in `live`/`side`/`front`), then fit a multi-frame skeleton with shared constant bone lengths. Drop `low` unless its calibration stabilizes—it is nearly collinear with `side` and misses the kicking leg.
3. **Ground-truth validation:** Test the pipeline on a multi-phone kick with measured bone lengths before automating.

**Stop/pivot point:** If static pitch checks stay >3–4 cm off after 3D recalibration, or human multi-frame leave-one-view-out errors stay >7 cm / bone lengths remain >10% off anatomical norms, stop pursuing precision biomechanics from zoomed broadcast pans and pivot to either multi-frame mesh fitting (SMPL) for qualitative pose or controlled capture.

---

### 5. Fine-Tuning RF-DETR Pose from Cross-Camera Labels

The multi-view pseudo-labeling paradigm is proven in principle, but **your current pipeline should not feed a pose model.**

**Biggest flaw:** Triangulation measures *cross-view consistency*, not *anatomical accuracy*—and breaks silently under shared bias or low redundancy. An annotator that consistently marks the hip crease across views yields low residuals on anatomically wrong keypoints, baking bias into RF-DETR Pose. Worse, residual-based filtering keeps easy/slow frames and discards the occluded, blurred kicks you want to learn, while 2-view points (like `kick toe`) show near-zero residuals even when 20 cm wrong in 3D. You need ≥3 well-separated views, a multi-frame body prior, and human QA.

---

### 6. Missed or Wrong Details (Including in the Images)

* **Kicking foot misses the ball by ~20 cm:** In `front 2664` and Image 3 (`from the pitch`), the red kicking toe sits ~20 cm left of the ball at "contact" because `kick ankle`/`kick toe` aren't constrained by `front` or `low`.
* **Degenerate torso & missing right arm:** Only the left arm/shoulder is modeled (`Close-up` shows his right hand near his right thigh), hiding torso twist and the longitudinally distorted hip vector.
* **Wrist placed on hand:** Forearm is 30 cm (~4 cm too long); in `side 3206` the wrist dot sits on his hand.
* **False comfort from soft priors:** Dashed lines barely move from solid lines; priors were too weak to fix 25% bone shrinkage, so unchanged knee angles are not validation.
* **Unverifiable replay speed:** Without knowing each replay's slowdown factor, timing errors cannot be properly bounded.

cost: $0.3821