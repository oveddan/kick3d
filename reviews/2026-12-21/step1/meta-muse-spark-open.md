Your two-video test proves nothing. Fix evaluation before automation.

**1. Cut detector: clever but fragile, not production.**
Dual cue helps but histogram+luma at 64x36 will miss/misfire on wipes, logo stings, PiP, flashing crowd LEDs, and fast whip-pans with motion blur. Your dissolve fit - 0.45 threshold between 0.40/0.53 - has no margin; other broadcasters' dissolves, fades-to-white, and compression will cross it.

Don't ship custom. Use a standard: TransNetV2 or even PySceneDetect + embedding distance as baseline. Run it *outside* the frame-by-frame tool if possible. If forced inside, whole-clip form is incompatible with "no memory guarantee". You need per-frame with explicit state store / ring buffer of +/-0.1s. Accumulate-then-finalise just moves the memory bomb to the end.

Graphics/wipes are not "masks" - they *are* cuts. Treat them as cut types, not noise to remove.

**2. "Same action": don't start with pitch tracking.**
Issue 3 option 1 is circular: you need solved cameras to map to pitch, but you are scoring if camera is solvable. Ball tracking at 1080p broadcast is unreliable. 

Build first: shot embedding clustering + kicker re-ID. Crop detected player with jersey/pose signature, compare across shots within ~2 min window. VLM labeling is second - cheap to prompt `is this the same free kick from another angle?` - but verify with geometry, don't trust it. Ball is last.

**3. Missing:**
- Kicker identity, not just "any player"; duplicate replay angles of same moment.
- Normalization: 25/30/60fps, de-interlace, letterbox.
- Pre-solve usefulness proxy: line visibility/pitch area estimate, blur, resolution *before* solving cameras.
- Evaluation harness: labelled shots + usable/not decision metric.

**4. Build order for 2 clips:**
Now: 7 - collect 10-20 diverse clips, 2 - shot records out, 6 - treat wipes as cuts. 
Next: lightweight usefulness filter + shot clustering for same action.
Defer: 5 - early replay speed from pixels is premature; your late ball-fit already works. 4 - full angle scoring only after you have more data.

cost: $0.0056