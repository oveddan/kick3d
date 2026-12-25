# Can the camera step run hosted? (2026-12-24)

**The solver: yes, tested. The two PnLCalib networks: their code runs hosted, but nobody has run them there with their weights.**

Run with `KICK3D_KEYHELPER=http://127.0.0.1:8796 workflow/.venv/bin/python -B workflows_hosted/camera/<script>`; answers are in `out/`.

| Script | Asks | Answer |
|---|---|---|
| `probe.py` | What the sandbox has | Python 3.11.17, numpy 2.2.6, scipy 1.17.1, cv2 4.12, torch 2.14.1 (CPU only), onnxruntime 1.21 (CPU, OpenVINO), ffmpeg. No GPU, no scikit-learn or numba. It can read public web addresses and write to /tmp |
| `limits.py` | Limits | Whole request: 19.5 MB works, 21.5 MB gives 413. A definition of 15 MB works. Time: 90 s works; 200 s or more is cut off at 125 s with HTTP 524. Memory: 4 GB works, more was not tried |
| `limits.py state` | What is kept between requests | On `self`: nothing. In a module and in /tmp: kept over 6 requests in a row, but only while the same container answers |
| `solve_hosted.py` | Our solver on stored keypoints, ten contact frames | Below |
| `parallel.py` | Five views at once | 56 s for all five; each solve took as long as alone |
| `net_speed.py` | The networks' code with random weights (speed only) | Both networks together: 5 to 7 s a picture with 4 threads, about 1.6 s with 16 |
| `count_frames.py` | Frames with an accepted camera | 28 |

## The solver

The block (`solver_block.py`) carries 17 of our files, 97 k characters, and runs them in their own process.
Only the "learned" solve was tried. The classical fallback, the search in other frames (`elsewhere.py`) and the tracker (`ptz_track.py`) were not.

- Ten frames (Ronaldo and Pulisic, contact): the same accept or refuse as the laptop on all ten, 6 accepted.
- Picture sent as a file in a text input: the same camera, digit for digit, on nine; on Pulisic 2664 the last digits differ (0.0 px apart after rounding).
- Picture sent as a normal image input, which is encoded as JPEG on the way: 0.05 to 0.36 px apart; the camera's place moves 0.2 to 92 cm.
- Against the live run's stored camera (3 frames that match): 0.04 to 0.16 px.
- Time: 20 to 30 s hosted, 6 to 9 s on the laptop.
- One request per view: five solves one after another would pass the 125 s limit.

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
