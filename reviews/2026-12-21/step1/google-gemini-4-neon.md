**1. Cut detector**
Drop the custom detector. A 0.45 threshold tuned on two clips will not generalize. Use **TransNetV2**—it is fast, open-source, and handles hard cuts and dissolves natively. Your heuristic will break on camera flashes (false hard cuts), animated replay wipes and logo stings (non-linear blends that fragment or merge shots), and picture-in-picture overlays (corrupted global histograms).

**2. Action matching**
Build the **VLM approach first**. Pitch-coordinate player tracking creates a circular dependency (requiring solved cameras before you have filtered out crowd and coach shots), and ball tracking breaks under broadcast motion blur. Better than feeding raw video to a VLM: build a 4–6 frame contact sheet per shot and prompt a VLM to classify gameplay vs. non-gameplay, confirm the kick is shown, and flag wide vs. tight framing. For ~30 shots per highlight, this costs pennies and requires zero calibration.

**3. What is missing**
* **Runtime mismatch:** Forcing whole-clip cut detection into a stateless, frame-by-frame tool with no video type fights the platform. Run shot splitting outside the tool (or pass a video URL to one batch Python block), then ingest only selected shots.
* **Evaluation set:** Two videos is not validation. You need 15–20 labeled clips across broadcasters *before* tuning anything.
* **Transition trimming:** Logo stings and wipes last 0.5–1.5 s; output clean `[start, end]` intervals with transition frames stripped, not just cut timestamps.
* **VFR and duplicate frames:** Broadcast rips often have variable frame rates or duplicated frames. Track real timestamps explicitly—checking duplicate-frame runs also cheaply flags non-interpolated slow-mo if you ever need it.

**4. Build order: Now vs. Premature**
*Build now:*
1. **Dataset first (Issue 7):** Gather and hand-label 15–20 football clips across broadcasters (ignore other sports for now).
2. **Shot splitting (Issue 2, rethink Issue 1):** Run TransNetV2 outside the frame-by-frame runner to emit trimmed shot records.
3. **Shot selection (Issue 3):** VLM over shot contact sheets to isolate kick angles with visible pitch lines.

*Premature—defer:*
* **Usefulness scoring (Issue 4):** You cannot compute inter-camera angles or true solvability before solving cameras. Drop close-ups via the VLM and let your camera solver reject unsolvable shots.
* **Early replay speed (Issue 5):** Ball-flight fitting already solves this; skip visual estimation unless temporal sync fails without it.
* **Graphics masking (Issue 6):** TransNetV2 and VLMs ignore scorebugs. Mask graphics only if downstream line or pose detectors actually break on them.

cost: $0.0878