# Would the chain be faster if every Workflow ran on this laptop?

Measured 2026-12-29, 10:20 to 10:35, on an Apple M5 Max (18 cores, 64 GB; torch sees `mps`), load 9 to 23: other jobs were running. Clip: Serie A (`4ow3pfN9g88`).

**The part that can run here today takes about 27 s off a run of about 190 s (one seventh). Most of the rest is waiting for Gemini, which is an outside call from either side.**

| Workflow | What is in it | calls a clip | hosted s a call: middle, most (calls) | local first / later, s | same output? |
|---|---|---|---|---|---|
| sheets | Python | 16 | 6.3, 23.2 (96) | 0.19 / 0.16 | yes, 32 of 32 JPEGs byte for byte |
| pick | Python, Gemini 4 Argon (one question a shot, then one) | 1 | 53.6, 67.4 (6) | refused; Python alone 0.29 / 0.18 | - |
| contact | Python, Gemini (1 question) | 16 | 4.8, 49.3 (96) | refused; Python alone 0.18 / 0.05 | - |
| contact-exact | Python, Gemini (3 questions, one after another) | 13 | 24.7, 70.7 (78) | refused; Python alone 0.61 / 0.38 | - |
| picture | Python, our RF-DETR pose (4 turns), our ball detector, SAM 3 if no ball | 5 | 1.5, 5.8 (32) | weights refused; engine here, models hosted: 1.1 / 1.0 | yes, but one bystander in one picture came out another way up |
| motion-joints | Python, our second RF-DETR pose (4 turns) | 15 to 18 | 1.6, 5.3 (96) | weights refused; engine here, models hosted: 0.68 / 0.66 (3 to 6 pictures) | within 0.3 px |
| body | Python | 1 | 5.4, 6.5 (6) | 1.0 / 1.0 | identical |
| motion-further | Python | 1 | 12.2, 12.9 (6) | 2.4 / 2.4 | identical |
| ball-looks | Python, our ball detector, SAM 3 now and then | 1 to 2 | 4.9, 17.1 (9) | weights refused; engine here, models hosted: 0.67, one call of 11 pictures (hosted 2.0) | identical |
| ball | Python | 2 to 3 | 1.6, 2.3 (16) | 0.10 / 0.08 | identical |
| ball-streaks | Python (reads pictures) | 1 to 2 | 1.2, 1.7 (10) | 0.17 / 0.07 | streaks up to 2.1 px apart |
| combine | Python | 1 | 0.7, 0.8 (6) | 0.08 / 0.01 | identical |

- Hosted seconds: six finished Serie A runs in the usual order (run4, rehearsal 3 and 4, `early/seriea/normal-1` to `-3`). `totals.py` also prints 14 runs of the other clips.
- Starting the engine takes 7 to 17 s once a process (beside other jobs); run.py does that already.
- "Python alone": Gemini's answers were made up to lead to the stored result, and given at once. This is not a run of the Workflow.
- Motion, ball, streaks and scene run here one after another: the same motion, contact point and 17.8 m/s as hosted. Of 11 points of the ball's flight ten are within 1 mm and one is 9.4 cm off; the streaks are the only step whose answers differ. In these two runs motion took 3.0 and 3.4 s and body 2.3 and 2.4 s, more than in the table; the laptop was busy, so take 1 to 2.4 s for body and 2.4 to 3.4 s for motion.

## Totals, six Serie A runs

| | s, each run | middle |
|---|---|---|
| as now | 137, 224, 202, 208, 180, 163 | 191 |
| sheets, motion-further, ball, streaks, combine and body local | 116, 187, 170, 177, 158, 129 | 164 |

The second row is calculated from each run's own timeline, not run. Of the middle run: sheets 18 s, pick 54, picked shots (contact, cameras, joints) 64, motion 12, ball looks 5, ball and scene 8. body runs beside view-to-numbers, which is longer, so it saves nothing.

## Several at once

| | one | four | eight |
|---|---|---|---|
| sheets, s a call | 0.16 | 0.36 | 0.27 |
| body (pure Python, threads of one process) | 1.0 | 5.3 | 9.8 |
| stand-in pose model on the GPU, s a picture as the caller sees it | 0.08 | 0.30 | 0.58 |

The chain asks for body and motion once, so the second row does not hurt it. The third does: 110 pictures in 4 turns are 440 looks, 31 s of the one GPU. Put into the six runs' timelines, joints on one GPU would end 0 to 11 s later than now.

The stand-in is the stock RF-DETR keypoint model in PyTorch, NOT ours. Ours is a two-stage model that the engine runs with ONNX.

## What could not run here

| What | Refused by the key helper, nothing was sent |
|---|---|
| Gemini, in pick, contact, contact-exact | `POST https://api.roboflow.com/apiproxy/gemini` |
| The weights of our two pose models and the ball detector | `GET https://api.roboflow.com/models/v1/external/stat`; then, by the code, `GET https://api.roboflow.com/models/v1/external/weights?modelId=...` and downloads from the addresses it gives |

- Whether Roboflow would give out the weights is not known.
- SAM 3: the engine's own block says that running it locally needs CUDA. This Mac has none.
- No definition would have to change; the helper's list would.
- Gemini from here would be asked through the same Roboflow address, so its thinking time would not change. contact-exact would send 28 MB of finished sheets instead of about 180 MB of pictures. What that saves was not measured.

## Run it

    record_inputs.py STORED_RUN VIDEO WORK     # plays a stored run again, keeps every input and answer; 30 hosted calls
    bench_local.py WORK RESULT DEFINITION...   # first and later calls, --together, --canned-gemini
    try_local_models.py WORK DEFINITION        # shows what the engine asks for when the models are to run here
    last_steps_local.py WORK VIDEO | standin_models.py RESULT | totals.py SCRATCHPAD

Figures: `results.json`. My hosted calls: 30 Workflow calls and 110 model requests.
