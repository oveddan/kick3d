# The ball round the kick, in 3D

`ball.py` takes a run with cameras and a 3D foot and writes one `ball` event: where the ball is at contact, and how fast and which way it leaves.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python pipeline/live/ball.py RUN_DIR --out FILE
    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python pipeline/live/ball_check.py yamal pulisic seriea

Who looks for the ball: `--finder sam3` (default), `detector` (our RF-DETR Small) or `both` (the detector, then SAM 3 where that is not good enough); in
`run.py` it is `--ball-finder`. Compared on all seven clips in `ball_finder.md`. Everything below was measured with SAM 3.

`--centre circle` (`run.py`: `--ball-centre`) takes the middle of a circle on the edge of the mask instead of the middle of the mask. It changed no verdict on
seven clips, so it is off: `ball_centre.md`.

## How
1. In each view, 17 pictures (4 before to 12 after contact) are cropped round the kicking foot and sent to SAM 3 ("soccer ball").
2. Masks that are not a ball's size at that distance go. So does anything that stays put after the kick, and anything on an ankle: **SAM 3 often
   takes the kicking boot for the ball.** Before that rule the Yamal launch came out as 8.8 m/s, with a "good" verdict. It was the boot.
3. Contact: the point near the foot that most views agree on (within 15 cm).
4. Launch: one start and speed, with gravity, that the most masks agree on. SAM 3 misses most of the blurred balls, so streaks along that first
   flight are then found from what moved between pictures (no model), and the flight is worked out again.

## Numbers (23 December 2026)
| | Yamal (chain's run) | Serie A (chain's run) | Pulisic (hand-checked cameras) |
|---|---|---|---|
| verdict | good | rough | good |
| views with the ball at contact | 4 of 5 | 2 of 4 | 3 of 4 |
| miss per view at contact, cm | 1.8, 3.0, 2.6, 3.8 | 0.7, 1.1 | 1.4, 1.6, 0.4 |
| ankle to ball centre | 32 cm | 10 cm | 18 cm |
| launch speed | 25.1 m/s (90 km/h) | 17.9 m/s (65 km/h) | 19.0 m/s (68 km/h) |
| most it moves, worked out another way | 0.9 m/s | 0.9 m/s | 0.8 m/s |
| pictures used in flight | 28 (19 streaks) | 37 (11 streaks) | 32 (0 streaks) |
| SAM 3 calls, seconds | 66, 5.3 s | 64, 6.5 s | 68, 10.2 and 12.1 s |

- **Pulisic against the colour track** (`experiments/ball/ball_track/ball.json`): 10 cm off at contact, 1 to 12 cm off afterwards, direction 0.7 degrees off, 19.0 against
  19.9 m/s. The chain never got two cameras on this clip. So the cameras come from `experiments/ball/ball_track/cameras.json` and the ankles from hand marks:
  this tests finding and placing the ball, not the chain.
- Yamal and Serie A have no true ball position or speed. Only agreement between views, and the pictures, speak for them.
- Yamal, shot 9 (wide): SAM 3 saw no ball at contact. The frames used are 0 or 1 before the hand-marked contact frames.

## When the speed is shown (`launch.use`)
`use` means "safe to show as a number": verdict `good` (every check passed), 3 views or more at contact, and every other way of working out the speed
within 15% of it. Otherwise `launch.why_not` says why, and the page draws the ball at contact only, with "Ball found, speed not reliable".
The page applies the `good` part to older stored runs too, whose `use` was looser.

`speed_use` applied to the seven stored events (24 December 2026):

| clip | verdict | views | speed, m/s (give) | use before | use now | why_not |
|---|---|---|---|---|---|---|
| Yamal | good | 4 | 24.9 (1.7) | yes | yes | |
| Pulisic | rough | 2 | 18.6 (1.5) | yes | no | only 2 views see the ball at contact |
| Ronaldo | rough | 4 | 20.3 (2.6) | yes | no | the views disagree on where the ball is at contact |
| Serie A | rough | 2 | 18.0 (1.0) | yes | no | only 2 views see the ball at contact |
| De Bruyne | rough | 2 | 33.6 (0.3) | yes | no | only 2 views see the ball at contact |
| Bellingham | refused | - | - | - | no | no launch |
| Vinícius | refused | - | - | - | no | no launch |

- Ronaldo misses by 8.9 and 8.8 cm in two views (limit 8). Its speed may well be right; other ways of working it out give 17.7 to 22.5 m/s.
- Serie A's speed is steady too (17.9 to 19.0), but two views and a ball 10 cm from the ankle are not enough to vouch for it.
- A small give alone proves little: De Bruyne's is 0.3 m/s on a speed that is not believable.

## Limits
- The rules (boot, streaks, sizes) were made while looking at the Yamal clip. The other two clips ran with them unchanged, but three clips are few.
- "How much it moves" leaves out what all views share: the replay speeds the sequence step worked out. If those are wrong, so is the speed.
- The speed is an average over 0.2 s without drag, so it is a little under the speed off the boot (Pulisic: 5% under).
- Serie A: the views are up to 15 ms apart at contact, and the ball moves 27 cm in that time. Two views show it still, two already moving, so only
  two agree. The verdict says rough.
- Without the 3D sequence there is no launch, only the contact position (Yamal: 3 views, 7 cm from the full answer).
- The launch direction is a straight line with gravity. Do not draw it on to the goal: Yamal's shot curls.

## To revisit
- Let each view's clock move by a fraction of a picture to fit the ball. It is the clearest clue there is: Yamal shots 1 and 4 are 12 to 14 cm off in flight.
- Work out contact from the flight and the ball before the kick, instead of from one instant.
- Toes instead of the ankle for the distance. Drag and curl. Ask SAM 3 for fewer pictures once streaks do the flight.
