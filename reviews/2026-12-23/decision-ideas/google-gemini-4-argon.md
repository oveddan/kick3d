### 1. Step-by-Step Fit
*   **Step 1 (Shot cuts):** **Not worth it.** Your cheap detector is already ~90–100% accurate; only use this model to verify ambiguous slow-dissolve windows.
*   **Step 2 (Shot selection):** **Good fit (cost/speed replacement).** Your current setup gets 10/10, so accuracy won't improve, but replacing multi-step text descriptions with one batched binary call ("Does Clip X show the kick?") will be faster and cheaper.
*   **Step 3 (Contact frame):** **Good fit.** Instead of asking a generative model to read tiny grid numbers, asking a yes/no state question per cropped frame avoids "no answer" refusals on wide shots.
*   **Step 4 (Camera solve):** **Poor fit.** Close-ups fail because pitch lines aren't visible in the frame, a geometric constraint a decision model cannot fix.
*   **Step 5 (2D joints):** **Good fit.** Excellent as a post-filter to catch left/right swaps and occluded-foot hallucinations using targeted crops.
*   **Step 6 (3D combine):** **Poor fit.** This is a mathematical optimization problem, not a visual classification task.

### 2. Three Best Concrete Uses

**A. Step 3: Contact Frame Localization**
*   **Media:** 25 individual 200×200px tight crops around the kicker and ball (labelled `Image 1` to `Image 25`), bypassing video subsampling.
*   **Questions:** 25 binary questions: *"In Image [N], has the player's kicking foot already made contact with or kicked the ball? (Yes/No)"*
*   **Probability to Answer:** This forms a step function from 0 to 1. Fit a step template $S(k)$ where $p_i = 0$ for $i < k$ and $1$ for $i \ge k$, or find $\arg\max_i (P(\text{Yes}_i) - P(\text{Yes}_{i-1}))$. If $\max P(\text{Yes}) - \min P(\text{Yes}) < 0.4$, reject the shot.
*   **Likely Failure:** On wide shots (60px kicker), motion blur and foreshortening make the ball appear to overlap the foot 1–3 frames before physical contact.

**B. Step 5: Pose Chirality & Visibility Auditing**
*   **Media:** 1 crop per frame of the kicker (`Image N`) with the pose model's predicted left ankle drawn as a red dot and right ankle as a blue dot.
*   **Questions:** Two questions per image: 1) *"Is the red dot on the player's anatomical left ankle and the blue dot on the anatomical right ankle? (Yes/No)"* 2) *"Choice for red dot: [Clearly visible foot, Motion-blurred foot, Hidden behind player/ball, Placed on background/turf]."*
*   **Probability to Answer:** If Q1 $P(\text{Yes}) < 0.3$, swap left/right coordinates. Drop any joint from 3D triangulation if Q2 $P(\text{Hidden}) + P(\text{Background}) > 0.5$.
*   **Likely Failure:** Drawing dots directly over a 60px player's ankles obscures the tiny visual cues needed to judge visibility.

**C. Step 2: Single-Call Shot Filtering**
*   **Media:** All 15–20 candidate shots sent in one request as low-res video clips (`Clip 1`..`Clip K`), or 6-frame sprite sheets per shot.
*   **Questions:** One choice per shot: *"What does Clip [K] primarily show? [Live or replay of a soccer kick, Dribbling/running with no single strike, Celebration/crowd/coach, Broadcast graphic/other]."*
*   **Probability to Answer:** Keep shots where $P(\text{Kick}) > 0.6$.
*   **Likely Failure:** A long shot containing a 5-second dribble followed by a kick splits probability mass between the first two options.

### 3. Frame Localization Without Timestamps (6s @ 60fps = 360 frames)
Never send raw video for frame-exact tasks; undocumented internal FPS sampling will ruin precision. Use a **2-Call Coarse-to-Fine CDF Search** using individual frames:
*   **Call 1 (Coarse):** Send 36 full/mid-cropped frames (every 10th frame: `F0, F10... F350`). Ask the 36 binary questions from **2A** (*"Has the ball been kicked yet?"*). Find the transition bracket `[F_k, F_{k+10}]` where $P(\text{Yes})$ jumps from $<0.3$ to $>0.7$.
*   **Call 2 (Fine):** Send the 15 consecutive high-res crops around that bracket (`F_{k-2}` to `F_{k+12}`). Ask the same binary question per frame to pinpoint the exact transition index.
*   **Cost:** **2 API calls** (51 images and 51 questions total, fraction of a cent).

### 4. Unconsidered Use: Synchronizing Hidden-Foot Replays
You currently drop replays where the kicking foot is occluded. Instead, align them via **secondary rigid phase events**. Send candidate frames from the solved primary view and the occluded replay. Ask binary questions for shared environment milestones: *"Has the plant foot touched the turf entirely?"*, *"Has the ball fully crossed the white penalty arc line?"*, or *"Has the goalkeeper's right foot left the ground?"* Aligning two such sub-events anchors the replay's time offset and speed without ever seeing the kicking foot touch the ball.

### 5. One-Afternoon Test & Kill Criterion
*   **The Test:** Take the 4 wide-shot replays where Step 3 currently gives "no answer," plus 6 working shots (10 shots total). Extract the 25-frame kicker crops around the true contact frame. Run the **2A** cumulative binary prompt (*"Has the ball been kicked yet?"*).
*   **Kill Criterion:** Plot $P(\text{Yes})$ across the 25 frames for the 4 wide shots. If the curves are flat/noisy rather than clean S-curves, or if the steepest jump lands more than $\pm 2$ frames from ground truth on more than 1 of the 4 wide shots, **drop the model**. It means its vision encoder lacks the spatial resolution to beat your current model on small targets.

cost: $0.0328
tokens: 899 in, 1460 out