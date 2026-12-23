# 3D kicks from replay angles: plan

Written 2026-12-16. Roboflow details come from reading its source code, not from running the blocks.

## Goal

Drop in a highlight clip of a goal and get a 3D skeleton of the scorer, with measurements of how the legs move. Use the pitch markings to find each camera. Build it so other sports can use it too.

### What we want to end up with

1. **A fine-tuned pose model** for soccer kicks: RF-DETR Pose with heel and toe points, good on upside-down, blurred and partly hidden players.
2. **The labelled dataset** behind it, with every label checked across cameras.
3. **The Workflow** that checks labels in 3D, reusable for other sports.
4. **The demo:** a 3D skeleton of a famous goal, with leg measurements.

The model only needs one camera to run, so it is useful to people who never do 3D.

## Order of work

1. **Get the 3D pose right on one kick, by hand.** In progress: Pulisic's bicycle kick against Haiti. Nothing else starts until this works.
2. **Get outside opinions** on the result and on this plan, from other models such as Astra and Gemini Neon. Dan said on 2026-12-16 that the brief can include names and footage.
3. **Test a decision model** on labels we broke on purpose.
4. **Build the clip splitter.**
5. **Move the working steps into Workflows,** one at a time.
6. **Collect more goals and fine-tune** the pitch and body models.

### What counts as "right" for step 1

Proposed targets, not yet agreed:

- Thighs and shins come out at realistic lengths, and left matches right, **without** forcing them to.
- Leaving out one angle and predicting it from the others lands within about 5 cm. The first skeleton was typically 12 to 20 cm off.
- The knee angle is known to within about 10 degrees either way.
- The skeleton, drawn back onto every angle, sits on his body.

## Where the bicycle kick stands

Updated 2026-12-17. Details and pictures are in the [journal](journal/README.md).

- Five cameras solved: live, side, front, low and in-goal. The in-goal one isn't accurate enough, so it is only used as a check. The close-up is not solved.
- Best pose so far uses a consensus of five models' marks. Thighs are 33 and 45 cm, shins 37 and 37 cm, and a left-out angle is 7.4 cm off. The kicking leg is still short.
- Kicking knee: about 151°, with 128° to 169° plausible. Trailing knee: about 107°, with 95° to 120° plausible.
- The low view disagrees with the others, because of its camera, its timing or both.
- Next: have the cheaper models mark a few frames either side of the kick, to tell timing errors from camera errors. Marks from a person are still needed to know how accurate the models are.
- After that: film our own kick with several phones and measured leg lengths, to learn how accurate the method can be.
- If measured phone footage can't recover leg lengths within about 5%, stop and fix the method before using more broadcast clips.
- RF-DETR missed him in upright crops. With rotated crops it found him, but put the kicking leg 24 to 80 px off.

## Plan: split a clip into angles

**Stage 1, a Workflow run on the whole video.** Output: start, end and type of each segment.

1. Find cuts, both sudden ones and gradual fades. Roboflow has no cut detector. Try its Identify Changes block against a simple custom block.
2. Label each segment from one or two frames: wide, close-up, crowd or graphic, and whether the goal is visible.
3. Drop crowd shots, celebrations and graphics.

**Stage 2, a script at first.** Workflows handle video one frame at a time, but matching replays needs every segment at once.

4. Group segments that show the same moment, then confirm with player positions and the ball strike.
5. Find the kick in each segment and line the angles up in time, allowing for slow motion.

**Test:** in `video/pulisic-bicycle-kick.mp4` the kick is at about 4.6, 44.4, 53.4, 60.9, 65.2 and 72.7 seconds. Those must land in six separate segments. Use the Napoli video as a second test.

Steps 4 and 5 are the hard part.

## Plan: fix labels using the cameras

1. RF-DETR finds joints in each angle, also trying rotated crops.
2. Triangulate them, and flag joints where the angles disagree.
3. A big model answers simple questions about the flagged crops only.
4. Save the results as draft labels with the dataset upload block, which supports keypoints.
5. A person approves them. Retrain and repeat.

Who does what: **cameras fix positions, the big model answers yes-or-no questions, a person settles disagreements.** Updated 2026-12-17: an AI agent may also place joints on hard frames, see the fine-tuning plan.

| What we see | What to do |
|---|---|
| All angles agree | Keep |
| One angle disagrees | Replace it with the projected point |
| Left and right fit better swapped | Swap and flag |
| Every angle disagrees | Reject: timing or a camera is probably off |
| Bones change length between frames | Reject or send to a person |

Limits:

- With two angles you can see a disagreement, but not which one is wrong. Use three or more.
- All angles can be wrong in the same way, and the filter will pass it.
- Keeping only agreement favours easy poses. Track how many hard poses survive.
- This only works if the cameras are more accurate than the pose model.

## Plan: quick answers from a decision model

- **First try: OpenAI Decisions** (GPT-6 Luna). It takes images, returns probabilities and is already a Workflow block.
- **Second: Gemini,** which also has a block. Better when we want a reason.
- **Jev:** checked 2026-12-17: Jev 1.16 on OpenRouter does take images, and can also draw a box around a player. It costs far less than the marking models. No Roboflow block found.
- **Also image-capable:** Gemini Decision 2, plus several smaller decision models.

**Use it before marking too** (Dan, 2026-12-17): ask whether the player is in the shot, which joints are hidden and how blurred the foot is. Skip useless crops and trust hidden joints less. Being tried on the seven-frame kick with Jev, Gemini Decision 2 and GPT-6 Luna.

Questions to ask about a crop with the skeleton drawn on it: Is it on the right player? Is the red leg the one kicking the ball? Is the knee hidden? Is the ankle dot on the ankle?

**Test:** swap left and right or shift a knee in labels we trust. Count the bad labels caught and the good ones wrongly rejected, and check that the probabilities are honest. This sends footage crops to OpenAI and Google, so ask Dan first.

## Plan: fine-tuning

**Main idea (Dan, 2026-12-17): an AI agent fixes the keypoints, then we fine-tune the model on them.**

1. RF-DETR marks every frame.
2. Pick out the frames it probably got wrong: no player found, angles disagree, or bone lengths look wrong.
3. An AI agent fixes those marks. It zooms in, checks nearby frames, marks twice and doesn't see the 3D result.
4. The cameras and bone lengths check the fixes. Marks that fail go back to the agent or to a person.
5. Fine-tune RF-DETR on the marks that pass.
6. Run the new model and repeat. The agent should have fewer frames to fix each round.

We first planned for big models only to answer yes-or-no questions, not place joints. It still has to prove itself: the first agent's hip marks were wrong.

**Roboflow already has most of this** (checked in its docs and source on 2026-12-17):

- Auto Label places keypoints with Gemini 4 Argon, GPT-6.2 Astra or GPT-6.2 Sol, using the skeleton we draw. It can show the model up to 10 of our labelled images as examples.
- The Gemini and OpenAI Workflow blocks also have a keypoint task.
- Its suggested loop is: label a batch with a big model, review it, train RF-DETR Pose, then label the rest with that model.

So don't build steps 1, 3, 5 or 6 from scratch. **Our part is steps 2 and 4: the check across cameras.** Because Auto Label doesn't take Workflows on keypoint projects, use a Workflow: big-model keypoint block, our 3D check, then dataset upload.

First test: Gemini 4 Argon on our bicycle-kick frames, next to RF-DETR and the AI agent's marks.

Docs: https://docs.roboflow.com/datasets/annotate/annotate/ai-labeling/auto-label and https://roboflow.com/blog/auto-label-keypoints-with-vlms

**Measure it on frames marked by a person,** from matches the model never trained on. Otherwise we only learn whether the model copies the agent.


| Model | Why | Train on |
|---|---|---|
| Pitch markings (do this first) | The current model is trained on wide main-camera views | Replay angles, goalposts and crossbar, labelled by the solved cameras |
| Body joints | Stops at the ankle and struggles upside down | Kicks, heel and toe points, rotated images |

- Start with about 20 to 30 goals from different matches. That number is a guess.
- Keep a hand-checked test set of about 100 frames from matches we never train on. Split by match, not by frame.
- Compare before and after on 2D error and on the 3D result. Starting point for the kicking leg: 24 to 80 px off.

### Noted 2026-12-23, not to build yet (Dan: "just note that. Don't build it yet")

Read in the roboflow/inference source on 2026-12-23 (commit cf13cfcd9), not run:
- A Workflow block `roboflow_core/decision_model@v1` exists ("Answer a yes/no, multiple-choice or scoring question about an image or clip"). Models: GPT-6 Luna and Gemini Decision 2. There are also `openai_decisions` and `openai_decisions_switch` blocks.
- Its input is an image or a recorded clip. The clip is the window of frames just before the frame that triggers the block, taken from a buffer the video pipeline keeps (up to about 14 MB). GPT-6 Luna refuses clips; Gemini Decision 2 takes them.
- Limits seen in the code: one question per call (the Decisions API itself takes up to 1,000); the clip is "the seconds before now" in a running video, not a chosen range such as one whole shot.

Ideas for it in this project (from Dan, and from asking Gemini; brief and answer in `reviews/2026-12-23/decision-ideas/`):
- Contact frame: ask "has the ball been kicked yet?" on each frame around the kick and take the frame where the answer jumps from no to yes. Never silent, and a weak jump says not to trust the shot.
- Slow motion: ask "is this clip in slow motion?" per shot (needs a clip). A choice question can give a rough speed; the exact speed still has to be measured.
- Hidden kicking foot: line a replay up from other moments ("has his standing foot landed?", "has the ball crossed the arc?").
- Joint checks: left or right foot, dot on a hidden foot.
- Not for cutting: the cheap detector already works.
- Possible feedback for Roboflow: many questions in one call; a clip made from a chosen frame range or a whole shot.
- Truth to test against: contact frames and slow-motion labels for 23 kick shots in `fresh/7fq5/truth/` and `fresh/4ow3/truth/`.

## What Roboflow is missing, so what we could contribute

1. Solving a camera from known markings
2. Triangulating joints from several cameras
3. Checking and fixing labels across cameras
4. Using a Workflow to auto label keypoints (Auto Label accepts Workflows, but not on keypoint projects)
5. Detecting cuts and lining up replays
6. 3D joint measurements, such as knee angle and leg swing speed

Separate idea: make COLMAP available in Roboflow.

## Open questions

- **Footage rights.** There is no "4-second rule". Ask Roboflow's lawyers about both publishing and training on match footage. For public demos, show the 3D skeleton rather than the video.
- Can the close-up be solved? It has the best leg detail, but no pitch lines at the moment of the kick.

## Order confirmed, 2026-12-18
1. Get this goal right first: Pulisic from before the jump to the landing, checked on every frame. The crosser is optional.
2. Then try training a pose model on the corrected marks.

## Source videos
The files in `video/` are not in git. They were downloaded from these links, which Dan sent:
- `pulisic-bicycle-kick.mp4`: https://www.youtube.com/watch?v=bM_RcEnE_9c (the clip everything here is built on)
- `pulisic-goal.mp4`: https://www.youtube.com/watch?v=_neQ3Wt8g5g (a single goal, used for the earlier Napoli test)
- `napoli-milan-highlights.mp4`: https://www.youtube.com/watch?v=ZG1jMW41BUk (full highlights; that goal starts at 4:12)

The file-to-link matching was written down afterwards from the order the links were sent, so check it before relying on it.
- `Nt8198a0acA/source.f616.mp4`: https://www.youtube.com/watch?v=Nt8198a0acA (Ronaldo's overhead kick v Juventus, UEFA "from all angles", 148 s, 1080p, 25 fps, video only). Shots by frame: live 0-506, high wide 947-1228, high behind far goal 1228-1514, tight follow 1514-1934, side close 2571-2859, low behind goal 2859-3099, pitch level 3099-3354. Surveyed 2026-12-18, nothing solved yet.
- To try later (added 2026-12-21, not downloaded or looked at yet): https://www.youtube.com/watch?v=4ow3pfN9g88
- To try later (added 2026-12-21, not downloaded or looked at yet): https://www.youtube.com/watch?v=nQh0yHggxbQ&t=22s (link starts at 22 s)
- Added 2026-12-21, for the step 1 test set: https://www.youtube.com/watch?v=yfbTTmvIGG0
- Added 2026-12-21, for the step 1 test set: https://www.youtube.com/watch?v=6VGnwUTpIVg
- Added 2026-12-21, for the step 1 test set: https://www.youtube.com/watch?v=Y1YgnpYyQfc (shared from playlist PLKHdj0BT9oN6cZ23e8pfRqaYVBRjTo-pJ, item 6; the playlist may hold more candidates)
- Added 2026-12-21, for the step 1 test set: https://www.youtube.com/watch?v=PfofPAS4M2I (same playlist, item 26)
- Chosen by Dan 2026-12-23 as the fresh test clip: https://www.youtube.com/watch?v=7fq5-PfVlCg (Lamine Yamal v France, FOX "Every Angle", 104 s, 1080p, 59.94 fps). Downloaded to `video/7fq5-PfVlCg/`. Never used for development. Frozen run in `fresh/7fq5/`.
- Chosen by Dan 2026-12-23 as the second test clip: https://www.youtube.com/watch?v=4ow3pfN9g88 (already in the step 1 test set, so only its contact and camera steps count as unseen).

### Saved to review later (Dan, 2026-12-23; nothing run on them)
- https://www.youtube.com/watch?v=RNVDMLhgVbk (Kevin De Bruyne v Brazil, FIFA "All the Angles", 2018 World Cup, 54 s, 1080p, 25 fps). Downloaded to `video/RNVDMLhgVbk/`, not looked at.
- https://www.youtube.com/watch?v=rN_q1AD_Hwg (Luka Modric v Argentina, same FIFA series, 57 s). Not downloaded.
- https://www.youtube.com/watch?v=eQQH8fV1Mi0 (David Villa v Australia, same FIFA series, 2014 World Cup, 64 s). Dan: "this is cool". Not downloaded.
- https://www.youtube.com/watch?v=3pCPQDxZzfY (Andres Iniesta v Netherlands, same FIFA series, 2010 World Cup, 52 s). Dan: "another good one". Not downloaded.
- https://www.youtube.com/watch?v=HniHdTRH8Bc (Felipe Baloy v England, same FIFA series, 2018 World Cup, 45 s). Added by Dan. Not downloaded.
- https://www.youtube.com/watch?v=yfbTTmvIGG0 (Jude Bellingham's bicycle kick v Slovakia, FOX "Every Angle", 80 s). Sent again by Dan 2026-12-23. Already downloaded and in the step 1 test set since 2026-12-21, so only its contact, camera and 3D steps would count as unseen.
- https://www.youtube.com/watch?v=PfofPAS4M2I (Vinicius Junior's goal, Brazil v Morocco, 2026 World Cup, FOX "Every Angle", 62 s, 59.94 fps). Sent again by Dan 2026-12-23: "this ones great". Already downloaded and in the step 1 test set since 2026-12-21, so only its contact, camera and 3D steps would count as unseen.
- The FIFA links above came with playlist PLCGIzmTE4d0j5b6jLy7YD-oTHyV8-knYn (FIFA "All the Angles", 32 goals, 33 s to 71 s each). Dan chose only the ones listed here; the rest of the playlist is not his selection.
- By-eye notes on the FOX "Every Angle" playlist (22 videos screened 2026-12-23, not Dan's selection): `step1/candidates/screen.md`.

## Target: drop in a video, get a 3D pose sequence (noted 2026-12-18)
Dan's aim: one Workflow-style pipeline, using Roboflow wherever it fits, that takes a highlight video and outputs the 3D pose sequence.
1. Split the video into shots and label each (angle, replay or live, useful or not). Custom block that remembers the previous frame, plus a vision-model block. Not in Roboflow today.
2. Per frame, in a Workflow: pitch-line model (Roboflow) -> camera solve (custom); player detector and tracker (Roboflow); crop; pose model trained on Roboflow.
3. Line up the replays in time. Whole-clip step, outside the per-frame Workflow.
4. Combine angles into 3D and fit across time (bone lengths, smoothing, left/right identity). Whole-clip step, outside.
   - **Body fit fills in what the keypoint model can't place (decided 2026-12-22, issue 50).** Drop joints below a confidence cut-off, then let the skeleton fit (fixed bone lengths, joint limits, other cameras, neighbouring frames) supply them. Reason: the keypoint model has no "in the picture but can't say where" label, so blurred feet at contact come out low-confidence or missing; we accept that as a limitation and do not train around it. Light version (numpy only) is a candidate Workflow block; open question is how a block gets several cameras and frames at once.
5. Output the 3D sequence with per-joint uncertainty; send unsure frames to Annotate; retrain; repeat.
Steps 3 and 4 need a thin wrapper that calls the Workflows and runs the whole-clip steps. Missing Roboflow pieces (possible contributions): shot splitter, camera from pitch lines, multi-view time sync, triangulation and fit across time.
Checks that must run automatically (from the 2026-12-18 left/right error and reviews): anatomical side must never change sign; knees and elbows must not bend backwards; flag left/right joints within 25 cm together with an acceleration spike; flag uncertainty spikes and narrow camera angles; uncertainty judged in pixels relative to player height (about 5%), not a flat centimetre cutoff.

## Deliverable: the missing pieces as Workflow blocks (Dan, 2026-12-18)
"Making these available as workflow blocks would be ideal." Build each as a custom Python block first (no Roboflow change needed; SciPy is in the runtime via supervision), prove it on two clips, then propose the proven ones as built-in blocks.
1. Cut detector: remembers the previous frame; outputs shot number and a new-shot flag.
2. Camera from field keypoints: field template per sport; outputs position, rotation, zoom, lens distortion and an error score per frame; uses the previous frame's camera as a start.
3. Players on the pitch: detections + camera -> pitch positions; and a match-across-angles block for several images of one instant.
4. Body fit after keypoints (added 2026-12-22, issue 50): keypoints with confidence from several cameras and frames -> skeleton with fixed bone lengths; low-confidence joints are filled in by the fit.
Already custom blocks in workflow/: triangulate pose, leg metrics, project skeleton.
For built-in versions Roboflow would need: a camera data type, 3D joint data type, field templates, tracker reset at cuts. Whole-clip steps (replay sync, fit across time) stay outside.
To verify first: custom blocks keeping memory between video frames; where custom blocks may run (hosted vs self-hosted); supervision 0.34 `Detections.from_key_points` with the upload block.

## After the call with Alexei (2026-12-21)
Notes: journal/2026-12-21-alexei-call.md.
- Try Meta's SAM 3D Body as a single-view prior and as a baseline to compare our multi-view result against. Earlier advice (Astra, and our two-camera test) says a body prior adds little when several cameras see him; the open question is how good it is alone on an overhead kick.
- Try masks plus McByte for tracking through crossings; read shirt numbers for identity.
- Talk to Leo about the drop-in-broadcast-footage initiative; sports may be next there.
- Deliverable to write: the list of gaps that keep this out of Workflows (camera and 3D data kinds, camera from field lines, replay sync, triangulation and fit, a 3D body model block), each with a proposed block or mock.
- Use cases to frame the demo: scouting and recruitment first, then social posts and coaching breakdowns; single-camera input matters for reach.
