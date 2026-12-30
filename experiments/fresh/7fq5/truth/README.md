# Hand labels for 7fq5-PfVlCg

15 shots, 14 transitions (13 cuts, 1 dissolve at 5397-5410), 10 shots that show the kick. 6244 frames, 59.94 fps.

| shot | angle | contact frame | slow motion | markings visible at contact | kicker height (px) |
|---|---|---|---|---|---|
| 164-887 | live wide | 734 +/-1 | no | penalty box, arc, six-yard box, goal, touchline | 100 |
| 1564-2132 | behind kicker, close | 1832 +/-1 | yes | penalty box, arc, six-yard box | 715 |
| 2133-2459 | high side wide | 2323 +/-1 | no | penalty box, arc, six-yard box, touchline | 95 |
| 2460-2860 | behind goal, low | 2473 +/-2 | yes | six-yard box | 60 |
| 2861-3191 | high behind play | 3067 +/-1 | no | penalty box, arc, six-yard box, goal, centre circle | 125 |
| 3192-3596 | close front side | 3252 +/-1 | yes | penalty box, arc | 690 |
| 3597-3880 | high behind kicker, diagonal | 3737 +/-1 | no | penalty box, arc, six-yard box, goal | 110 |
| 3881-4198 | top down, behind goal | 4000 +/-1 | no | penalty box, arc, six-yard box, goal, touchline, centre circle | 35 |
| 4199-4661 | close behind kicker, high | 4276 +/-1 | yes | none | 600 |
| 4662-5091 | close side, ground level | 4739 +/-1 | yes | penalty box, arc | 755 |

## Unsure
- 2460-2860: the kicker is about 60 px tall and partly behind a defender, and the kicking foot cannot be made out at the
  strike. The contact frame is read from when the ball speeds up. Weakest contact label.
- 1564-2132: the foot overlaps the ball in the picture for about three frames before the ball moves.
- 164-887: the foot overlaps the ball for two frames before the ball moves.
- Which painted lines are visible in 1564-2132, 2460-2860 and 4662-5091.
- Slow motion in 5411-5643 (a reaction close-up). Elsewhere it was judged by eye from the pace of the action.
- Dissolve ends: +/-1 frame.
- Kicker heights are rough, read off enlarged strips (about 10%).

## How the labels were made
- By eye, by one agent (Claude), following `pipeline/step1/testset/README.md`. No detector, shot picker, contact finder or outside
  model was run. Nothing in the pipeline's run folder, `pipeline/step1/candidates/` or `video/_screen/` was read.
- `make_sheets.py` (unchanged copy of the test set's script): every 10th frame of the whole video, the every-frame
  timeline picture, then every frame around each candidate boundary. Frames read in order, never by seeking.
- `kick_strip.py`: every frame around each strike, cropped and enlarged on the kicker.
- Contact is the first frame where the foot is judged to touch the ball; where the foot overlaps the ball in the picture,
  the last frame with the ball still at rest or the first frame it moves decided it (see `contact_note`).
- Second look: each boundary got a fresh strip, each contact a tighter one around the ball. The same agent did both
  looks, so this is not an independent check. No boundary changed; provisional contact frames were settled then.
- Frames are 0-based decode order. `sheets/` holds footage; do not add it to git.
