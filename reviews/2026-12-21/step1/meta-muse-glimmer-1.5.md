## Verdict

The cut detector is a plausible prototype. The rest of the plan is backwards: shot usefulness, action matching and replay speed all depend on cameras, pose and sync that do not exist yet. Build a ranked, human-checkable shortlist first, not full automation.

## 1. Cut detector

Sound as a first pass, not as production code. Requiring *both* histogram and grey jumps is too strict: a same-scene camera cut, flash, or low-contrast cut will miss; a replay wipe, sting or picture-in-picture will likely fire as a cut, which may be acceptable if you then classify it. Your dissolve blend test is the right idea, but 0.45 was tuned on two videos — expect pans with changing zoom, camera shake, rain, and compressed broadcast to move the scores.

Use a standard baseline for comparison: PySceneDetect's ContentDetector or, better, TransNetV2, which handles cuts and dissolves, wipes and flashes far more robustly than hand thresholds. Keep your detector only if it beats it on *your* labelled set.

Do not port the whole-clip form to the cloud yet. It needs the whole 1080p clip in memory. Downscale/decode once, run offline in batches, and only then design the frame-by-frame / accumulate forms. Record frame numbers, not timestamps — fps varies and is often lying in containers.

## 2. Which shots show the kick?

Build neither pitch-coordinate tracking nor ball tracking first: both need solved cameras and sync, i.e. they are downstream.

Build first: one representative frame per shot, embedded with a vision model (CLIP / a VLM prompt: "footballer striking ball, close-up, replay"), plus cheap geometry: largest person height in pixels, person centred, shot duration. Rank by that, show the human a contact sheet. That gets 90% of selection with no tracking.

Next, if needed: per-shot pose + ball detection, find the frame of foot-ball contact, and cluster shots by contact pose / ball position in image space. Only then triangulate and match. Pitch tracking is last, not first.

## 3. What is missing

- **Ground truth and evaluation:** labelled cuts, kick shots, usable/unusable, on $\ge$10 videos from different broadcasters. Two videos proves nothing.
- **Shot rejection rules:** $<0.5$ s shots, duplicate/near-duplicate angles, PiP inset shots, shots where the player enters/leaves frame.
- **Sync primitives:** inter-shot time offset, frame duplication in slow motion, dropped frames. Early speed from pixels alone is largely guesswork — slow-mo is detectable only via duplicated frames / motion statistics, and reliably via the ball fit. Defer it.
- **Graphics handling beyond "never changes":** static pitch, ad boards and score bugs also never change. Mask by *temporal variance + location + OCR/logo detection*, only if it affects pose/ball detection. Replay badges are useful metadata, not a mask priority.
- **Camera solvability proxy before solving:** field of view, pitch-line visibility count from a line detector, not just player height.

## 4. Order

Now: (1) label 10 videos, benchmark TransNetV2 vs your detector; (2) shot representative + ranking contact sheet; (3) minimum viable usability score (duration, person height, line visibility).

Premature for a two-clip project: pitch-coordinate cross-shot matching, early per-shot speed, automatic graphics masking, and cloud deployment. Do those only after the ranking demonstrably replaces manual picking on unseen broadcasts.

cost: $0.0018