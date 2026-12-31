# The exact contact frame and the kicker's box, hosted

Kept: **`kick3d-contact-exact`** (saved in the private `3d-sports` workspace). One request a shot, after `kick3d-contact` has named the coarse frame.
In: every frame from 2.2 s before to 0.6 s after the coarse frame, their numbers, and the picker's description of the shot.
Out: `frame`, `confidence`, `kicker_box` (0..1000, `[ymin, xmin, ymax, xmax]`), `why` when no frame is given, `boxes_seen` (every box Gemini gave, with its frame number). `ball`: where Gemini sees the ball in the contact frame: "at the boot", "gone", "not yet" or "not seen". The live run (`workflows_run/run.py`) asks again with only the pictures before a frame in which the ball is gone.
Inside: six frames on one picture, Gemini boxes the kicker; 24 spread frames cropped on him, Gemini names a tile; the 24 consecutive frames round it, Gemini names the frame; that frame large, with four small ones from just before and after it, Gemini boxes the kicker. `kicker_box` is only ever that last box. Until 2026-12-30 it was drawn between the boxes of the six frames, which miss a player 40 pixels tall and can be of another player. The results below are from before that; the questions that name the frame are the same.

## Result (2026-12-24)

"Right" = within 2 frames of the known frame, out of the shots with a known frame. Seconds are without the coarse step (9.8 s) and were taken with 3 to 6 shots running at once.

| clip | live chain | halving, strips 1/20 s apart | sheets, by script | sheets, one request (kept) |
|---|---|---|---|---|
| Lamine Yamal | 10/10 given, 9/10 right | 9/10, 8/10 | 10/10, 8/10 | 9/10, 9/10 |
| Pulisic | 4/6, 4/6 | 6/6, 5/6 | 6/6, 6/6 | 6/6, 6/6 |
| Ronaldo | 6/8, 5/6 | 8/8, 5/6 | 8/8, 6/6 | 7/8, 6/6 |
| Serie A | 13/13, 11/13 | 13/13, 7/13 | 11/13, 7/13 | 13/13, 8/13 |
| Bellingham (weak labels) | 9/11, 3/10 | 11/11, 4/10 | 11/11, 4/10 | 10/11, 3/10 |
| Vinícius (weak labels) | 5/8, 0/3 | 7/8, 0/3 | 6/8, 0/3 | 6/8, 1/3 |
| De Bruyne (no labels) | 6/8 | 7/8 | 7/8 | 7/8 |
| strong labels, tuned on (13) | 10 right | 10 | 11 | 11 |
| strong labels, only scored (22) | 19 right | 15 | 16 | 18 |
| model calls a shot, coarse included | 3 | 5.1 | 4.9 | 4 |
| seconds a shot, coarse not included | about 19 in all | 27 | 22 | 31 (10 MB of pictures) |

Tuned on: Pulisic and the even-numbered Serie A shots. Every shot: `results.json`.
One run each. The two sheet columns are the same method with small differences (picture size, a second boxing), and differ by 2 of 35: that is the size of the noise.

## Halving

- A single frame is not enough: on 8 shots it said "already struck" for the frame just before contact in 5. Stopped there.
- Strips of 3, 5 and 9 consecutive frames ("before / in tile k / after"), 169 strips each at known distances from the contact: 129, 132 and 136 right. All three are weak within 8 frames of the contact (64 to 66 of 91): 9 frames are 0.15 s, in which a rolling ball barely moves.
- So the searching strips have their tiles 1/20 s apart, and only the last look is at consecutive frames: 10 of 13 instead of 8, with fewer calls.
- Contradicting answers: the found frame is asked again in the middle of a new strip. It did not catch every wrong one.

## Known faults

- The coarse frame decides. Serie A shot 9: it names an earlier kick, 3.4 s off, and every design here follows it with 0.9 confidence.
- Confidence does not tell right from wrong (mostly 0.9 for both).
- When the boot stays on the ball (Serie A shot 4: on it from 2029, ball gone about 2037) the answer is late by up to 9 frames; the labels mean the first touch.
- A request over about 19 MB is refused (HTTP 413 at 24 MB). `run_exact.py` lowers the picture size until it fits.

## Files

`build.py` writes `kick3d-contact-exact.json` from `pictures.py` and `blocks/exact.py`; `save.py` saves it; `run_exact.py` runs it; `designs.py` and `score.py` are the two designs by script; `table.py` prints the table from stored answers. Needs `KICK3D_KEYHELPER`. Pictures and answers are in `out/` (not in git).
