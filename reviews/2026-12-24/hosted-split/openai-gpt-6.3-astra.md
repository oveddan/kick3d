1. **A is the wrong split for this demo.** You are optimising for architectural completeness rather than demonstrating platform capability. Keep the existing laptop pipeline as the orchestrator. Call hosted workflows for independent stages. Do not port working laptop code into the open-source engine merely to make the diagram symmetrical. That adds integration risk without demonstrating anything new about hosting. Use the hosted pose fine-tune by default; show what losing toes actually costs in the reconstruction. Keep the large model as a comparison.

2. **B is a reasonable experiment, not a sound replacement yet.** Binary search assumes a reliable, monotonic oracle. You have a stochastic visual classifier. One wrong early answer permanently excludes the correct frame. Worse, each round adds serial network latency. Your existing method scores 29/32; your hosted alternative has not earned the right to replace it.
   - First reproduce the existing coarse-to-fine method using hosted LLM calls and local orchestration.
   - If testing brackets, try 7–11 consecutive frames, overlapping search intervals, an explicit “uncertain” answer, and a final independent verification strip.
   - Use ball displacement relative to the ankle as corroboration where detections exist, not as a prerequisite. Skip audio and foot-speed engineering this week.
   - Benchmark accuracy, abstention, repeatability and latency on the same labelled examples. Stated LLM confidence is not calibrated probability.

3. **C is the best remaining engineering investment.** It demonstrates that the platform can do substantive geometry, not just invoke detectors. Send compact numeric observations and camera parameters, not images. Even 46 × 6 × 17 joints is only 4,692 joint observations. Test actual payload and execution limits before inventing chunking. Chunking may break global left/right assignment, temporal smoothing and speed estimation. Run the whole window in one block or leave it local.

4. **D is exactly right.** Establish whether the platform supports the required dependencies, weight loading, persistent model caching, GPU execution and custom model serving. Distinguish confirmed limitations from unanswered questions. The public models' measured errors already justify rejecting them. Do not train anything. Even successful weight loading would leave solver integration and numerical validation.

5. **The biggest live-demo risk is silently wrong synchronisation.** A plausible-looking skeleton with an incorrect launch speed is worse than an explicit failure. Replay slow motion, duplicated frames and differing playback rates mean that even perfect contact alignment does not establish a common time scale. Verify that separately. Show reprojection errors and contact-frame overlays.

6. **Spend the two days ruthlessly.** Day one: hosted motion block and contact-search benchmark. Day two: integration, timing, failure handling and rehearsal. Prepare cached intermediate results and a recorded successful run. In four minutes, show the reconstruction first, then the execution boundary, then a measured list of missing platform capabilities.

cost: $0.0364
tokens: 1280 in, 590 out