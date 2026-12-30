# Why did the two fine-tunes come out worse? Three checks, no training

**The fine-tunes mostly learnt their own pictures. They fail on new ones, above all on the unseen camera angle.**

"Reach" is how far a wrist or ankle is from the hips, compared with the label. 1.00 is right, lower is pulled in.
Errors are medians in % of the player's height. n counts joints.
## 1. Are our labels themselves pulled in? No sign of it. Wrists are only weakly checked.

- Ankles against a person's marks: reach 0.99 (n 31, 24 pictures), error 1.9%. Feet were marked without seeing our label. Toes: 0.97 (n 13).
- Wrists: 1.00 (n 15), but 12 of the 15 are our own label, shown to the person and accepted. The 3 they moved were off by 3.4%.
- On 40 training pictures the stock model's reach against our labels is 1.01 (n 125). It is a noisy judge (wrist error 16.5%), but not a pulled-in one.

## 2. Is it a geometry bug (resize, padding, coordinates)? Very unlikely.

On the 31 pictures of the unseen angle (n 273 joints), model distance = a x labelled distance:
| model | a sideways | a up-down | reach |
|---|---|---|---|
| stock | 0.69 (0.86 once left and right are untangled) | 0.71 (0.78) | 0.97 |
| v1 | 0.21 | 0.83 | 0.69 |
| v2 | 0.17 | 0.83 | 0.69 |
- A scaling bug would shrink every picture alike. On training pictures v2 gives 0.90 sideways and 0.92 up-down.
- Undoing the shrink as if it were a scaling makes the error worse (v2: 19% to 42%).
- The boxes are right (0.96 to 1.00 of the labelled box). All three models answer with the same fields, in pixels of the picture sent.
- What happens instead: he is drawn narrow. Shoulder width on the unseen angle is 0.18 of his height. v1 draws 0.05, v2 0.04, stock 0.18.
- Training shoulder widths are mostly smaller (median 0.13). The models may be guessing a side-on body. That is a reading, not a test.

## 3. Do they fit their own training pictures? Mostly yes.
| 40 training pictures | v1 | v2 | stock, same pictures |
|---|---|---|---|
| reach, wrists and ankles (n 125) | 0.95 | 0.94 | 1.01 |
| reach, wrists only (n 80) | 0.90 | 0.90 | 1.02 |
| error, wrists (n 80) | 7.0 | 9.5 | 16.5 |
| error, ankles (n 45) | 8.2 | 6.4 | 18.6 |
- On 43 pictures v1 never trained on, from angles it did train on, wrist reach is already 0.77 (n 86) and wrist error 11.5%.
## What this says about the suspects
- **Less likely:** a coordinate or scoring bug. Wrong joint order. Contracted labels. Too few steps as the main cause.
- **More likely:** too little variety. Two kicks, few angles, near-copy frames. The models do not carry to a new view.
- **Cannot tell:** whether the stock pose weights were loaded at the start. Fitting 203 pictures is possible either way.
- **Still open:** wrists and toes sit a little short even on training pictures (about 0.9). Some under-training is possible.
## What this does not show
- It does not show that more pictures or a named checkpoint will fix it. Nothing was trained.
- One clip's unseen angle, one run per model. Training pictures were sampled, not all run.
- The service reports the same "model package id" for stock, v1 and v2. Their outputs differ. We do not know what the id means.

Run: see the top of `diag.py` (72 new model calls, 8 kept answers reused). Numbers: `results.json`. Picture: `reach.jpg`.
