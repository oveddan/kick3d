**Build a high-recall shot shortlist, not a fully automatic usability classifier yet.** The expensive mistake is discarding the only useful second angle. Keep uncertain shots, rank them, and let downstream camera solving reject them.

## What I would build, in order

1. **Define the output and execution model.** Whole-clip processing contradicts the frame-only interface unless the block can fetch the original video. Otherwise, emit timestamped thumbnails and features per frame, then run a separate grouped finalisation job. Verify that the platform supports this before porting anything. Store original presentation timestamps, frame indices, transition intervals and clean shot boundaries.

2. **Keep the cut detector; benchmark it.** Your two complementary hard-cut tests are sensible. The dissolve threshold is calibrated on very little data. Compare against PySceneDetect’s AdaptiveDetector and a pretrained TransNet V2 on the same annotations before replacing anything.

   Expect failures from:
   - Wipes and logo stings: neither instantaneous cuts nor uniform blends.
   - Similar-looking pitch views: insufficient histogram change.
   - Flashes: two apparent cuts around one bright frame.
   - Picture-in-picture: multiple cameras within one shot.
   - Moving-camera dissolves: poor pixelwise blend fits.

   Mark transition spans as unusable rather than forcing a precise cut frame.

3. **Find the action using a video-capable model first.** Give it the full highlight for context, then ask for per-shot labels, approximate contact timestamps, kicker identity cues and uncertainty. Include an explicit “different kick” class. Test against manual labels. Add ball and player detections to verify candidates, not as mandatory gates. Pitch-coordinate tracking introduces a circular dependency on camera solving; ball-only matching is fragile under blur and occlusion.

4. **Rank candidates around contact**, not over the entire shot. Measure visible pre/post-contact duration, kicker size, foot visibility, occlusion, blur and pitch-line geometry. Line count alone is weak: three parallel markings may constrain less than two intersecting ones. Defer actual solvability and angular diversity to camera solving.

5. **Evaluate end to end.** Annotate more football broadcasts now. Measure usable-shot recall, false candidates per video, contact-time error and, most importantly, whether enough distinct usable views survive.

## Defer

Early replay-speed estimation, exhaustive player tracking, general graphics masking and other sports. Picture-only speed estimation is ambiguous; flag repeated frames, freezes and speed ramps instead. Keep the joint ball-flight fit as the speed authority.

cost: $0.0274