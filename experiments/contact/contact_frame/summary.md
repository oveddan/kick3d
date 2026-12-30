# Finding the contact frame automatically (issue 38)

**These 11 shots are both the development set and the test set.** v2 was made after seeing v1 fail. Nothing was tuned per
shot. Hand frames are 0-based decode order (the same as `experiments/ball/ball_track/common.py`), and may themselves be off by one.

## Result
When the vision model names a frame it is usually right. Often it names none, and one shot (in-goal) never gets one.
It is not yet good enough to replace the hand work without a person checking.

Errors in frames for each of 3 runs (model minus hand). `-` = the model said no contact, `x` = not run.

| shot | speed | target | hand | A v1 | A v2 | B |
|---|---|---|---|---|---|---|
| P live | real | 1 | 273 | - - +69 | - - +3 | +16 |
| P front | real | 1 | 2664 | - - - | - 0 - | -560 |
| P side | real | 1 | 3206 | 0 - 0 | 0 - 0 | +27 |
| P low | real | 1 | 3654 | - +2 0 | 0 - - | -101 |
| P in-goal | slow | 2 | 3912 | - - - | - - - | +20 |
| P close-up | unknown | 1 | 4361 | +1 +1 +1 | +1 +1 +1 | none |
| R live | real | 1 | 431 | - - 0 | 0 0 0 | n/t |
| R high_wide | unknown | 1 | 1176 | 0 0 0 | 0 0 0 | n/t |
| R behind | unknown | 1 | 1458 | 0 0 0 | 0 0 0 | n/t |
| R side_slow | slow | 2 | 2704 | -1 -1 0 | -1 -1 x | n/t |
| R pitch_level | unknown | 1 | 3160 | 0 0 0 | 0 0 x | n/t |

| | v1 | v2 |
|---|---|---|
| runs that gave a frame | 21 of 33 | 21 of 31 |
| of those, within target | 19 | 20 |
| shots with at least one frame | 9 of 11 | 10 of 11 |
| shots with the same answer in all runs that were made | 4 | 6 |
| cost, all runs | $0.60 | $1.21 |
| cost per shot per run | about $0.018 | about $0.039 |

In real time, for the shots whose speed is known: one frame is 16.7 ms (Pulisic) or 40 ms (Ronaldo live). The misses
are +1150 ms (P live v1), +50 ms (P live v2) and +33 ms (P low v1). All other answers on real-time shots are 0 ms.
Speeds of the close-up and three Ronaldo replays are not established, so they have no ms figure; they were held to 1 frame.

## Method A (`method_a.py`, `google/gemini-4-argon`, temperature 0)
- v1: 36 evenly spaced full frames on one sheet (the model also boxes the kicker), then 25 consecutive frames cropped to
  that box.
- v2: the same frames and questions in bigger tiles over several pictures, and the box from a separate call on the one
  chosen frame.
- Which step failed. The second step only sees 12 frames each side of the first step's frame, so when contact is outside
  that window the first step is at fault, whatever the second one answers.

  | runs | v1 | v2 |
  |---|---|---|
  | first step wrong: window misses contact | 7 | 2 |
  | ... of which the second step said no contact / gave a frame | 6 / 1 | 2 / 0 |
  | window had contact, second step said no contact | 6 | 8 |
  | window had contact, second step gave a frame (within target) | 20 (19) | 21 (20) |
  | total runs made | 33 | 31 |

- First step misses: v1 on P live (69 to 83 frames late), P in-goal (31 to 43 late) and one R live run (101 early); v2 on
  two P front runs (23 late).
- The usual failure differs by version. In v1, "no contact" came as often from a window that missed contact (6 of 12) as
  from the second step missing a contact it was shown (6 of 12). In v2 it is mostly the second step (8 of 10), including
  all three P in-goal runs. Why the second step says no contact is not established. In the one v1 case looked at
  (P front), the box missed the ball.
- Taking any frame from any of the three v2 runs would give 10 of 11 shots, 9 within target. That rule was thought of
  after seeing the results, and v1 shows a lone answer can be badly wrong.

## Method B (`method_b.py`): tried, does not work
Yellow blobs, camera motion removed, largest change in velocity. 0 of 6 Pulisic shots within target (nearest +16 frames).
The colour score also picks up other yellow things (on P low 44 blobs a frame on average, up to 118) and gives almost nothing on the
close-up, and picking the kicker's ball needs to know where the kicker is. Ronaldo was not tried: a white ball among
white kits and lines. `experiments/ball/ball_track/detections.json` was not used, because it was seeded from the hand frames.

## Strips (`figs/`, frames hand-3 to hand+3)
Read by me, not by a second person:
- `P_close-up.jpg`: ball and boot touch in both 4361 and 4362.
- `R_side_slow.jpg`: 2704 (hand) looks right; 2703 is just before or at the touch.
- `P_low.jpg`: 3654 (hand) looks right; 3656 is late.
- `P_live.jpg`: 273 (hand) is plausible; 276 looks late. The ball is small and partly hidden.

## Limits
- Two v2 runs (R side_slow run 3, R pitch_level run 3) were not run: the key helper's limit of 300 OpenRouter calls a
  session, shared with other work, was used up. Restarting the helper is needed for more calls.
- Shot ranges come from our cut finder (`pipeline/step1/pick/out/*/shots.json`); the shots themselves were chosen by hand here.
- The prompts say the shot has an overhead kick.
- Temperature 0, so three runs understate how much answers would vary across other frame samplings.
- No held-out clip.

Run: `uv run python experiments/contact/contact_frame/method_a.py --version v1|v2` (needs `KICK3D_KEYHELPER`), `method_b.py`, `score.py`.
Every number is in `results.json`.
