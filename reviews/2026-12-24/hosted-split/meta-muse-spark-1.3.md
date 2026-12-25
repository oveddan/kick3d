1. You will embarrass yourself live if you run B+C live. Your Step 3 no-answers 12/64 shots, jitters run-to-run, and needs multi-view agreement to triangulate. Add stateless no-loop platform + sequential LLM round-trips + 4-minute slot and the likely outcome is timeout / no-answer / wrong frame in front of the platform team. Precompute everything. Demo canned clip with cached intermediates, show hosted blocks replaying, not discovering.

2. B as designed is worse than what you have. Your laptop method already fits the constraint: one cropped tile-sheet = one picture = one vision-LLM question. Port that directly. Bracketed "before / in tile k / after" on strips throws away resolution, asks the LLM to do temporal comparison it is bad at, and compounds error: one wrong halve never recovers. Unrolled inside one workflow with no loops is brittle; driven by script is N sequential network hops for zero gain.

3. Don't use LLM as primary contact sensor. You already have hosted ball boxes and hosted/local pose per frame. Contact = foot-speed peak + ball-foot distance minimum + ball displacement onset. That is deterministic, cheap, testable, runs in numpy/OpenCV. Use it to get to ±3 frames, then one LLM tile question only to pick exact frame, with <0.85 = fall back to kinematic estimate. Strip length if you insist on halving: 5-7 tiles max, center tile overlapping, always re-query inconsistent branches twice and abort to kinematics, never halve blindly.

4. C is waste. You already proved hosted numpy can do single-instant body. Porting 46 instants x 6 views motion+ball velocity proves nothing new about the platform and will hit request size / no-state limits and force chunk-join hacks. Keep motion local. For the demo aim - "what it can do / what it's missing" - single-frame hosted triangulation is sufficient.

5. A is the wrong split. Don't build interdependent hosted <-> local-open-engine ping-pong with a thin script per clip. That doubles failure modes in 2 days. Do: 1) one hosted showcase workflow using only what already works: cuts, shot pick, ball, fine-tune pose, single-frame triangulate; 2) one laptop reference that runs end-to-end in 50-110s. Compare outputs. The gap list is the demo.

6. D "find out only" is the only sane part of the plan. Keep it. Do not port 1,200 lines solver + 2x265MB torch models when torch/GPU/custom-weights are still "being checked." Their public pitch models are 46-376px off vs your 5px - unusable. What to bring to demo instead: exact blockers list - custom weights hosting, torch+GPU in Python block, multi-image joint calibration, video input, loops/state.

7. Not worth doing before demo: hosting large toe pose, training any pitch model, chunked motion block, full bracket search. Most likely live failure besides 1: camera step - if you attempt it hosted you have nothing to show.


cost: $0.0109
tokens: 1278 in, 2195 out