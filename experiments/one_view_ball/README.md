# The ball in 3D from one camera view

Three ways of placing the ball from ONE view, measured on stored runs against the place that three or more views agree on.
An experiment: the live chain does not use it.

- **A, physics**: one free flight (gravity, optionally air drag) whose picture passes through the ball's pixels; or, if that explains
  the pixels better, a ball rolling on the grass. It says how unsure it is along the view and declines above 1 m.
- **B, size**: the ball is 22 cm wide, so the width of its stored box gives the distance. The box is 10 to 50 pixels wide.
- **C, a vision-language model** asked for x, y, z: the Workflow `kick3d-ball-xyz-one-view` (private, `3d-sports`).
- "From the foot": A, started at the kicking ankle. The ankle comes from the body placed by several views, so this is not one view alone.
- Yardstick: pretend the ball is always on the grass.

## Result

Middle distance from the several-view answer; nearly all of it is along the view, 2 to 3 cm is across it.

| ball in the air | long tracks, every fit | long tracks, answers it stands by | first 0.2 s of a shot, every fit | first 0.2 s, answers it stands by |
| --- | --- | --- | --- | --- |
| A, with drag | 22.2 m | 8.6 m (12 of 120 views) | 8.6 m | 1.0 m (43 of 102, every one through the grass model) |
| B | 6.7 m | the same, it never declines a box | 6.2 m | the same |
| A and B together | 17.7 m | 7.9 m (11 of 120) | 2.5 m | 1.8 m (17 of 62) |
| A from the foot | - | - | 1.3 m | 0.9 m (10 of 102) |
| on the grass | 9.9 m | | 2.4 m | |

A ball that really is on the grass: A and the yardstick are 7 to 8 cm off (middle). The several-view answer's own error, from two
separate tracks of the same frames: 1 to 12 cm (middle), 36 cm on nQh0.

C: see "The model" below. All tables, one row a clip: `tables.md`. One row a clip, view and method: `results/per_view.jsonl`.

## Why physics fails in the air

The solver is right: on made-up flights with plain gravity, the real cameras and 1 pixel of noise it is 8 cm off for flights over
0.9 s (0.7 m for 0.6 to 0.9 s, 2.8 m for 0.35 to 0.6 s). The real balls do not fall with 9.8 m/s2: in the several-view tracks they
fall with 6.6 to 7.7 (backspin on long passes) up to 13 m/s2 (dipping shots). One view reads that as a ball further away or
nearer, fits the pixels to about a pixel, and reports itself sure. Its own uncertainty does not cover this. The simple drag term
changes little. In the first 0.2 s the flight is too short to tell the distance at all, and the grass model is taken for low shots.

The stretches were cut at touches found by several views. One view alone finds 23 of the 29 and invents 43, so a real one-view
method would do worse than these tables.

## What is compared

`sources.py` reads the stored runs and says which are left out. De Bruyne and Vinícius have no long track with three views; in the
live runs De Bruyne has at most two such instants and Vinícius none. They are in the table of two-view runs. Replays of only the first 300 to 900
frames are not matched to a clip and are skipped. The box's usual size against the ball is learnt from the other clips.
The rules for declining were fixed before scoring.

## The model

One flight a clip, 26 views, up to 6 frames each on one sheet; every view asked plainly and with help (camera position, where known
pitch points fall, the ball's pixel), each twice. 104 answers in 108 calls (three hit the workspace's rate limit, one a server
error before the model was asked). The same frames for every method, three or more views, middle / 9 in 10:

| method | distance | along the view | across it | height |
| --- | --- | --- | --- | --- |
| C, plain question | 3.1 / 15.7 m | 2.4 / 13.6 m | 2.0 / 6.5 m | 0.40 / 1.45 m |
| C, helped | 2.9 / 6.1 m | 2.6 / 5.1 m | 0.7 / 2.1 m | 0.30 / 0.85 m |
| A, with drag | 16.6 / 34.0 m | the same | 0.02 m | 3.0 / 7.3 m |
| B | 5.1 / 25.9 m | the same | 0.02 m | 0.9 / 7.3 m |
| on the grass | 4.6 / 20.4 m | the same | 0.02 m | 1.3 / 3.2 m |

Only 3 to 5 in 100 of its places are within half a metre. Asked twice, its two answers are 0.9 m (plain) and 0.8 m (helped) apart
(middle), 3.5 and 2.8 m for 1 in 10. The heights follow the shape of a flight (1.4 m middle height in these frames), but some views
are answered as a ball on the grass all the way (Serie A shot 6, Vinícius shot 1), and never say so. With help it is given the ball's
pixel and still places the ball 0.7 m beside the line through it. This is one flight a clip: the order of the methods is less
sure than the size of the errors.

## Running it

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/score_one_view.py          # A and B, 3 minutes
    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/control.py        # made-up flights
    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/ask_model.py      # draws the sheets; `ask` asks, paid
    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/score_model.py    # C
    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/tables.py
