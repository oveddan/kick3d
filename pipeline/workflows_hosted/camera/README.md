# Can the camera step run hosted? (2026-12-24)

**The solver: yes, tested. The two PnLCalib networks: their code runs hosted, but nobody has run them there with their weights.**

Run with `KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/<script>`; answers are in `out/`.

| Script | Asks | Answer |
|---|---|---|
| `probe.py` | What the sandbox has | Python 3.11.17, numpy 2.2.6, scipy 1.17.1, cv2 4.12, torch 2.14.1 (CPU only), onnxruntime 1.21 (CPU, OpenVINO), ffmpeg. No GPU, no scikit-learn or numba. It can read public web addresses and write to /tmp |
| `limits.py` | Limits | Whole request: 19.5 MB works, 21.5 MB gives 413. A definition of 15 MB works. Time: 90 s works; 200 s or more is cut off at 125 s with HTTP 524. Memory: 4 GB works, more was not tried |
| `limits.py state` | What is kept between requests | On `self`: nothing. In a module and in /tmp: kept over 6 requests in a row, but only while the same container answers |
| `solve_hosted.py` | Our solver on stored keypoints, ten contact frames | Below |
| `parallel.py` | Five views at once | 56 s for all five; each solve took as long as alone |
| `net_speed.py` | The networks' code with random weights (speed only) | Both networks together: 5 to 7 s a picture with 4 threads, about 1.6 s with 16 |
| `profile_solve.py`, `cores.py`, `parallel_solve.py` | Can the solver's tries run on many cores? | Yes, below |
| `count_frames.py` | Frames with an accepted camera | 28 |

## The solver

The block (`solver_block.py`) carries 17 of our files, 97 k characters, and runs them in their own process.
Only the "learned" solve was tried. The classical fallback, the search in other frames (`elsewhere.py`) and the tracker (`ptz_track.py`) were not.

- Ten frames (Ronaldo and Pulisic, contact): the same accept or refuse as the laptop on all ten, 6 accepted.
- Picture sent as a file in a text input: the same camera, digit for digit, on nine; on Pulisic 2664 the last digits differ (0.0 px apart after rounding).
- Picture sent as a normal image input, which is encoded as JPEG on the way: 0.05 to 0.36 px apart; the camera's place moves 0.2 to 92 cm.
- Against the live run's stored camera (3 frames that match): 0.04 to 0.16 px.
- Time: 20 to 30 s hosted, 6 to 9 s on the laptop (one core each; faster below).
- One request per view: five solves one after another would pass the 125 s limit.

## The solver on many cores (2026-12-27)

**Hosted, a frame with a camera now takes 5 to 8.5 s instead of 18 to 29 s: as fast as the laptop on one core. The answers are the same.**

Where the time goes (`profile_solve.py`, laptop, one core). The solver is only partly made of tries:

- Frames that get a camera (6 of 10): 51 to 61% is independent tries: 48 of "name the lines, solve" (up to 0.05 s each) and 9 to 18 paint searches (up to 0.35 s each). 37 to 46% is one search of the picture for paint, which is not a try.
- Frames that get none (4 of 10): 100% is that search. The networks gave too few markings to start from, so the search was wasted.

What the sandbox allows (`cores.py`, three requests): 17 CPUs in the count and the affinity, a quota of 16.1. Processes work: 16 do 14 to 16 times the work of one.
Threads running small Python steps make it slower (4 threads: 0.2 to 0.3 times). numpy's matrix product used one core. One core is 2.2 to 4 times slower than the laptop's, and differs between requests.

What `parallel_run.py` does (now in `pipeline/live/cam/`, shared with the laptop chain), without any change to the solver: starting cameras are looked for at the same time as the paint, and with none the answer goes out at once;
the twelve directions of the paint search run in threads (big pictures, so threads do help there); the tries run in 16 processes. Results are put back in the serial order.

Seconds in the solver, two runs each. In brackets: the whole hosted request.

| Frame | Laptop, 1 core | Laptop, parallel | Hosted, 1 core | Hosted, parallel | Accepted (all runs) |
|---|---|---|---|---|---|
| Ronaldo 431 | 7.5 / 7.7 | 1.4 / 1.5 | 22.2 / 21.8 (24.4 / 23.6) | 5.2 / 5.1 (7.2 / 8.3) | yes |
| Ronaldo 1176 | 6.9 / 7.6 | 1.7 / 1.7 | 19.7 / 20.0 (21.8 / 22.1) | 6.2 / 6.5 (8.3 / 8.5) | yes |
| Ronaldo 1458 | 9.8 / 9.3 | 2.2 / 2.2 | 29.3 / 28.3 (31.3 / 30.4) | 7.7 / 8.0 (9.8 / 9.9) | yes |
| Ronaldo 2704 | 2.6 / 2.6 | 0.0 / 0.0 | 6.6 / 6.5 (8.4 / 8.4) | 0.1 / 0.1 (2.0 / 2.4) | no |
| Ronaldo 3160 | 2.8 / 2.7 | 0.0 / 0.0 | 7.2 / 5.5 (9.2 / 10.7) | 0.1 / 0.1 (1.8 / 1.9) | no |
| Pulisic 273 | 8.0 / 8.5 | 2.3 / 2.9 | 24.5 / 18.0 (26.7 / 20.6) | 8.1 / 8.4 (9.9 / 10.6) | yes |
| Pulisic 2664 | 7.0 / 6.6 | 1.3 / 1.3 | 20.0 / 20.0 (21.9 / 22.3) | 5.6 / 5.1 (7.4 / 7.2) | yes |
| Pulisic 3206 | 8.0 / 7.7 | 2.1 / 2.1 | 25.7 / 18.9 (27.7 / 20.9) | 5.8 / 7.9 (7.7 / 9.9) | yes |
| Pulisic 3654 | 2.5 / 2.5 | 0.0 / 0.0 | 6.9 / 6.9 (8.8 / 8.6) | 0.1 / 0.1 (2.3 / 2.1) | no |
| Pulisic 3912 | 4.3 / 4.4 | 0.0 / 0.0 | 11.7 / 11.8 (13.8 / 13.7) | 0.2 / 0.2 (2.0 / 2.4) | no |

- Camera against the laptop's serial one: 0.0000 m and 0.0000 degrees on all six, laptop and hosted. Digit for digit on five. On Pulisic 2664 the hosted last digits differ, in the serial run too, so that is the machine and not the splitting.
- The four frames without a camera are fast because of the early answer, not because of the cores. The serial solver could do the same.
- A whole clip, all views sent at once (two runs): 6 views 16 and 13 s, 13 views 20 and 18 s. This is the solver only, not the two networks. The test used the ten frames above (three of them twice), not one real clip.
- Views sent together are sometimes slower than alone (up to about 15 s in the solver).
- What is left: joining line pieces (`lines.merge`), one Python loop on one core. It is why the paint step still takes up to 4 s hosted. Testing all pieces in one numpy call should help the laptop too. Not tried.

## The networks: what is missing

- Their weights: 2 files of 265 MB. Too large for a request (20 MB), and Roboflow's weight upload lists only its own model types.
- The block could fetch them when it starts: they are public on PnLCalib's GitHub releases (CC BY 4.0; the code is GPL 2.0 or later). **Not tried**, because it is a download of weights. The sandbox read 26 MB from python.org in 0.15 to 0.36 s.
- Roboflow's docs describe module variables in a block as a place to cache loaded artifacts. A new container would fetch the files again.

## Training a pitch model instead: the plan, not started

- Labels we have: 28 contact frames with an accepted camera: Yamal 5, Pulisic 3, Ronaldo 5, Serie A 6, Bellingham 4, De Bruyne 4, Vinícius 1. Following those cameras gives 905 frames in 25 shots, but frames of one shot are near copies.
- So 28 different views. PnLCalib's paper uses a set of 22,816 pictures (SoccerNet). Ours alone is far too small.
- Points: PnLCalib's own 57 pitch points, placed by projecting them with the accepted camera. Our solver already reads those names. It would lose PnLCalib's lines, which the solver also uses.
- Roboflow takes a custom keypoint set, any number of points (docs). RF-DETR Keypoint training costs 1 credit per 30 minutes; answers 0.25 credits per 1,000 pictures.
- Public data: SoccerNet calibration (videos behind an NDA; no licence stated on the pages read), WorldCup 2014 (395 pictures) and TS-WorldCup (3,812): no licence found. WorldPose: academic research only. Universe `ifap/football_field_detection`: 739 pictures, CC BY 4.0 according to a search result, page not opened, quality unknown.
- It needs a project, and the workspace is at its limit of 20.
- Test: hold out whole clips, and count accepted cameras per clip against PnLCalib's 28.
