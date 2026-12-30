# The halfway line and the centre circle in the camera check (2026-12-27)

**Adding them gives no new camera on any of the seven clips: 24 accepted before, 24 after (28 and 28 with `--other-frames`). They do pin down how far away a camera stands. But they also let wrong cameras past the first of the checks. The option stays off.**

Option: `run.py --cam-markings goal|midfield|all` (default `goal`, the old behaviour). Everything here: `pipeline/workflow/.venv/bin/python -B pipeline/live/cam_midfield_check.py cams changes refit refit_bodies shift passer bodies motion`; output in `out/cam-midfield-check/` (not in git). No outside calls were made.
Except for Pulisic there is no 3D truth: "agree" means the views agree with each other, not that they are right.

## What the check knew, and what it left out

| | markings |
|---|---|
| Looked for on real paint (`paint.NAMES`) | goal line, three sides of the six-yard box, three sides of the penalty box, both touchlines, penalty arc, two posts, crossbar, penalty spot |
| Left out | **halfway line, centre circle**, centre spot, corner arcs (named in the list but skipped everywhere), everything at the far goal |
| `midfield` adds | halfway line, centre circle |
| `all` adds as well | the two near corner arcs; far goal line, three sides of the far penalty box, front of the far six-yard box |
| Still left out | centre spot (the solver takes one spot only), far goal frame, far arc and spot, sides of the far six-yard box |

- **Only the last step was blind to them.** The networks, the naming of detected lines and the "share of the template on paint" already use the halfway line and the circle. The sub-pixel paint search and the count of confirmed markings did not.
- **Limits were fixed before any result was seen.** They are the old ones: same search widths, same paint test, 5 markings, 6 px left out, 75% on paint, 8% of the distance. The circle is searched in two halves but counts as one marking.
- **Off is identical.** All 53 shots and every single solve that could be compared give the same answer as before the change, digit for digit, serial and parallel, also with `--other-frames`. With `midfield` on, parallel and serial are the same too.

## 1. How many more cameras?

| Clip | shots | today | `midfield` | `all` | other frames | other frames + `midfield` or `all` |
|---|---|---|---|---|---|---|
| Yamal | 10 | 5 | 5 | 5 | 5 | 5 |
| Serie A | 13 | 6 | 6 | 6 | 6 | 6 |
| Bellingham | 9 | 2 | 2 | 2 | 4 | 4 |
| Vinícius | 5 | 1 | 1 | 1 | 1 | 1 |
| De Bruyne | 6 | 4 | 4 | 4 | 4 | 4 |
| Pulisic | 4 | 2 | 2 | 2 | 3 | 3 |
| Ronaldo | 6 | 4 | 4 | 4 | 5 | 5 |
| **All** | 53 | **24** | **24** | **24** | **28** | **28** |

- **"Rescue refused views only" is therefore the same as today**, on every clip. It was measured as a column; no separate switch was built, because it would do nothing here.
- **No wrong camera was accepted, but the margin got thinner.** On six refused shots a wrong or doubtful guess now finds more "confirmed" markings. For the camera each of these shots ended with:

| Refused shot | player, m from where the other views put him | what still refuses it |
|---|---|---|
| Yamal 5 | 4.1 | 52% on paint; distance unknown |
| Yamal 11 | 46 | 4 markings |
| De Bruyne 7 | 7.7 | 53% on paint; left-out marking 6.3 px (limit 6) |
| Ronaldo 9 | 30 | 54% on paint; left-out marking 7.0 px |
| Vinícius 5 | cannot be tested (one other view) | 60% on paint; left-out marking 190 px |
| Serie A 13 | 0.13: looks right | 71% on paint (limit 75%) |

  Before, all but Vinícius 5 were stopped with "0 markings confirmed". Serie A 13 was not let in by moving the limit: that would be tuning on the result.

**The six midfield views of `pipeline/passer/README.md` stay refused as well.** At the pass only 2 to 4 markings are in view and the rule asks for 5. In four of the six the learned solver finds no camera at all; for shots 2 and 8 it already found one, without the option, that puts the resting ball within 11 cm of its spot. With the option, shot 2 moves to a wrong camera (ball 13.5 m off; still refused). What worked there was not the added markings alone but one place and one lens fitted over the whole pan.

## 2. Accepted cameras, fitted again

10 of the 24 have the halfway line or the circle in view within 2.5 s of contact, 5 of them at contact itself. None on Vinícius, Pulisic or Ronaldo.

**In the chain itself** (`midfield` on), 3 cameras move and 21 stay the same: Yamal 6 by 9.2 m along the view and 0.7 across, focal length +6.0%; De Bruyne 4 by 2.1 and 0.3, +2.1%; De Bruyne 8 by 0.2 and 0.1, -0.7%. Yamal 9 and Serie A 9 stay because their camera comes from the detected lines, and those knew the halfway line and circle already.

**Fitted again on purpose, at contact.** "Goal only" is the control: the same refit without the new markings.

| Shot | with midfield: along / across, m | turn | focal | goal only: along / across | goal-only fit misses the circle / halfway by |
|---|---|---|---|---|---|
| Yamal 6 | -9.2 / 0.7 | 0.29° | +6.0% | -15.3 / 0.5 | 7.1 px / not in view |
| Yamal 9 | -0.5 / 0.1 | 0.17° | +1.1% | -0.3 / 0.1 | 4.4 / 2.1 |
| Serie A 9 | 2.4 / 0.2 | 0.21° | -2.6% | 5.0 / 1.0 | 3.7 / 12.3 |
| De Bruyne 4 | -2.4 / 0.3 | 0.12° | +2.4% | -5.0 / 0.9 | 7.7 / 7.5 |
| De Bruyne 8 | 0.0 / 0.1 | 0.39° | -0.6% | 0.4 / 0.3 | 0.7 / 1.3 |

Plus is towards the player. Distance and focal length trade against each other: a camera further away with a longer lens gives nearly the same picture. On Serie A 9 and De Bruyne 4 the new markings halve the drift of the control; on Yamal 6 they cut it by 40%.

**Held-out markings**: fit without one marking, then measure how far it is missed. One place and lens over the pan; every goal marking of every refitted shot counts once. (The left-out marking's pixels were found with it in, as in `judge.py`.)

| Clip | shots | goal markings left out, px, middle / worst: goal only | with midfield | circle or halfway missed by the goal-only fit, px |
|---|---|---|---|---|
| Yamal | 3 | 1.5 / 5.8 | 1.6 / 6.8 | 2.5 to 20.7 |
| Serie A | 4 | 1.5 / 8.9 | 1.6 / 7.1 | 4.0 to 20.2 |
| Bellingham | 1 | 1.4 / 3.2 | 1.3 / 2.6 | 0.8 |
| De Bruyne | 2 | 3.0 / 17.5 | 2.5 / 9.8 | 1.7 to 8.7 |

So the new markings clearly help at midfield, help near the goal on De Bruyne, and change nothing much near the goal elsewhere.

**Do the views agree better on the player at contact?** Each view against the body the *other* views give, cm, middle / worst; the misses of the final body, % of his height, middle / worst.

| Clip | cameras refitted | off the other views: stored | goal only | with midfield | body's miss: stored | goal only | with midfield |
|---|---|---|---|---|---|---|---|
| Yamal, contact | 6, 9 | 9.5 / 14.8 | 9.8 / 16.7 | 7.4 / 13.5 | 3.4 / 3.9 | 2.7 / 6.8 | 2.3 / 5.6 |
| Yamal, pan | 6, 8, 9 | | 7.4 / 15.7 | 8.5 / 13.9 | | 2.4 / 6.8 | 2.2 / 5.7 |
| Serie A, contact | 9 | 12.4 / 17.4 | 9.1 / 18.1 | 9.8 / 20.5 | 3.7 / 14.9 | 2.6 / 15.2 | 2.4 / 15.4 |
| Serie A, pan | 0, 2, 8, 9 | | 9.5 / 18.2 | 10.1 / 18.9 | | 2.8 / 15.1 | 2.8 / 15.2 |
| De Bruyne, contact | 4, 8 | 20.3 / 23.8 | 17.0 / 25.4 | 17.8 / 24.6 | 3.4 / 11.3 | 3.1 / 6.1 | 3.6 / 5.4 |
| De Bruyne, pan | 4, 8 | | 20.7 / 25.2 | 15.8 / 22.8 | | 2.7 / 13.5 | 2.2 / 13.1 |
| Bellingham, pan | 3 | only 2 views | | | 1.6 / 1.8 | 1.5 / 1.7 | 1.5 / 1.7 |
| Vinícius, Pulisic, Ronaldo | none | | | | | | |

The middle improves by 1 to 5 cm, the worst gets better as often as worse, and the control does about as well. No verdict changes. **Agreement does not show that the refits are better at contact.**

### Was the 0.5 to 3.1 m shift of `pipeline/passer/joint.py` real?

**Mostly it is the weak direction, not a wrong stored camera.** For the player at contact it hardly matters.

| Shot | seen from the shot on goal: along / across, m | focal | expected error of the stored place (1.5 px a marking), along / across | at the pass: along / across | moves the player by |
|---|---|---|---|---|---|
| 0 | -2.1 / 0.6 | +2.6% | 0.4 / 0.3 | -1.7 / 1.4 | 3.1 px |
| 2 | -1.0 / 0.1 | +1.4% | 0.7 / 0.1 | -0.9 / 0.5 | 1.0 |
| 3 | -0.5 / 0.3 | +0.7% | 0.7 / 0.2 | -0.5 / 0.2 | 1.7 |
| 6 | -0.5 / 0.3 | +0.9% | 0.6 / 0.2 | -0.6 / 0.2 | 1.6 |
| 8 | -1.3 / 0.1 | +1.7% | 0.7 / 0.1 | -1.1 / 0.6 | 1.4 |
| 9 | 3.1 / 0.5 | -2.2% | 3.3 / 1.4 | 3.1 / 0.2 | 2.3 |

- **The nearly even one is shot 0.** That camera stands beside the halfway line and turns far between the pass and the shot. Seen from the shot on goal, where its stored place was found, its move is 2.1 m along and 0.6 across. "Along" at the goal has become partly "across" at the pass.
- **Shot 0 is still not explained by noise**: 2.1 m is five times its expected error. Its refit also misses the far half of the circle by 2.1 px and the touchline by 1.5 px in nearly every picture, so something is systematic: the pitch's true size, the lens, or a camera that shifts as it turns. Which one is unknown.
- **At contact** the refitted cameras put each view 10.8 cm from the others (middle; stored 12.4) and 17.5 at worst (17.4). The body moves 8 cm. Doubtful joints go from 1 to 5. The goal markings are met worse in 5 of 6 views (0.6 to 0.8 px become 0.9 to 1.3), better in shot 9.
- **The resting ball at the pass**, every camera turned and zoomed onto the lines there: the six views put it at most 26 cm apart with the stored places, 17 cm with the refit. It moves 1 to 13 cm in a view. This is the only clip with such a ball.
- So: use the refit for play at midfield, as the passer does. Nothing shows that it is better, or worse, for the shot on goal.

## 3. All together: the end result

Steps 6 and 7 from the stored contact frames and boxes, ViTPose, no ball. "`midfield`" here means used on accepted cameras too; as a rescue only it equals the column to its left. Cameras were solved with `--cam-parallel`.

| Clip | cameras: today → other frames | body: today | other frames | other frames + `midfield` | motion: today | other frames | other frames + `midfield` |
|---|---|---|---|---|---|---|---|
| Yamal | 5 → 5 | rough, 5 views | same | rough, 5; doubtful joints 2 → 3 | rough, 46 instants | same | rough, 46; fastest foot 12.9 → 16.2 m/s |
| Serie A | 6 → 6 | rough, 6 | same | same | rough, 37 | same | rough, 37; 15.4 → 13.7 m/s |
| Bellingham | 2 → **4** | rough, 2; all 12 doubtful | **good, 4; none doubtful** | same | refused | **rough, 38** | same |
| Vinícius | 1 → 1 | refused | refused | refused | refused | refused | refused |
| De Bruyne | 4 → 4 | rough, 4 | same | rough, 4; left and right may be mirrored | rough, 18 | same | rough, 19; 11.4 → 9.6 m/s |
| Pulisic | 2 → **3** | rough, 2; 12 doubtful | rough, 3; 4 doubtful | same | rough, 44 | rough, 46 | same |
| Ronaldo | 4 → **5** | good, 4 | good, 5 | same | refused | rough, 6 instants | same |

- **`midfield` changes no verdict.** It moves the fastest foot by 2 to 3 m/s on three clips, and nobody can say which number is right. On Serie A no contact camera changed: only the line check inside the motion step did.
- **Pulisic against the hand-marked body, with other frames:** middle joint 8.6 → 6.8 cm, but the kicking ankle 14 → 35 cm, and the fastest foot 10.1 → 7.5 m/s where the hand-marked body has 10.2. `cameras.md` traces the ankle to the pose model in the added view, not to the camera.
- The new cameras of `--other-frames` put the player 5 to 11 cm from where the other views put him (Bellingham 7 and 10, Pulisic 9, Ronaldo 9).

## Recommendation for Wednesday

1. **`--cam-parallel`: on.** Same cameras, sooner. Could go wrong: it has never been in a full paid run from video to the end.
2. **`--other-frames`: on.** Four more cameras, and Bellingham becomes usable. Could go wrong: up to about 12 s more on a clip, and Pulisic's kicking foot gets worse.
3. **`--cam-markings`: leave at `goal`,** both as a rescue and on accepted cameras. No camera gained; it changes foot speeds without a sign that they get better, and wrong guesses come closer to being accepted.

## Unproven, and to revisit

- 3D accuracy on six of the seven clips. All checks here are lines, agreement between views, and one resting ball.
- The clips are the ones the chain was built on. A clip with the kick near midfield might gain from the option; none of the seven is one.
- The halfway line and the circle assume a pitch of 105 m. No clip's length has been measured. A pitch of another length would pull cameras wrong, and the goal markings do not have that weakness.
- What would help midfield views: one place and lens over the whole pan (`pipeline/passer/joint.py`), not a longer list of markings.
- `cam/parallel_run.py` counts jobs, not threads: a few pictures starting one after the other can use more threads than there are cores. Speed only; not changed.
- **Does the camera step wait for the contact frame?** Yes: `run.py`, `kick`, asks for contact first and gives that frame to `camera`. A camera could be solved earlier on another frame and followed there; `cam/elsewhere.py` already does this for refused shots. What would break: the frames looked at are chosen around contact; the following is lost in fast pans (in 12 of the 24 accepted shots it stops within 2.5 s of contact); a followed camera is not checked on the contact picture unless the pan was blurred; and shots that never get a contact frame would cost work for nothing.
