# A camera from the kicker's body: is it worth building?

27 of the 58 kick shots in the stored run have no camera, because too few pitch lines show. The idea:
take the 3D body made from the *other* views as the calibration object, solve the missing camera from
the 2D joints, then use it (a) as one more view in the triangulation and (b) to make or check pose
labels.

**Verdict.** (a) No: the extra view does not make the body measurably better. (b) Not as a source of
labels, and only as a small trial as a check on ViTPose's joints. What the method does give is the
*direction* the camera looks from, within about 5 degrees when it passes a strict rule. It does not
give the camera's place or zoom.

**The use left over** is as a starting guess for the pitch-line solver in shots that show a few lines
or a goal post. Lines are evidence the body did not supply, so they would break the circle. In 3 of
the 27 refused shots the guess already lands close to real pitch marks. This refinement has not been
built or tested; on held-out views only 4 of 21 guesses put the pitch within 50 pixels.

## What was tried before

`pipeline/live/cam_from_body/` solved the same problem on 24 December and dropped it: none of 26 held-out
cameras came within 8% of the true distance, and none of 21 refused shots was accepted. It did not
measure whether a wrong distance matters once the camera is used. That is measured here. This solver
is new: it fits a whole window of pictures, the replay speed and the left/right naming together.

## Method

`body_camera.py` holds a pinhole camera: centre in the middle of the picture, no lens bend, one zoom.
Each picture is carried into the contact picture by the background's motion, so one still camera must
explain the whole movement. All directions are searched without perspective, the best six are refined
with it, and large misses count less and less. Joints ViTPose is less than 30% sure of are left out.
Mirrored views (sides exchanged) are searched too. The camera always faces him, so he cannot be
behind it.

A view with a pitch-line camera is held out, the body is rebuilt without it, and its camera is solved
from that body. The pitch-line camera is called the true one, though it has errors of its own.
Percentages are of his height in the picture.

| clip | solved views | held out | with a body | usable truth | pairs with usable truth |
|---|---|---|---|---|---|
| yamal | 5 | 5 | 5 | 5 | 26 |
| pulisic | 3 | 3 | 2 | 2 | 0 |
| ronaldo | 5 | 4 | 3 | 3 | 8 |
| seriea | 4 | 4 | 4 | 4 | 11 |
| bellingham | 4 | 4 | 4 | 4 | 10 |
| debruyne | 4 | 4 | 4 | 3 | 3 |
| vinicius | 1 | 0 | 0 | 0 | 0 |

"Pairs": the body comes from only two other views. One view of debruyne is left out because the body
misses it by 33% even through its pitch-line camera.

## The solved camera against the true one

Middle value of each clip's views. The whole window is fitted, without the ball.

| clip | place, m | direction, degrees | within 5 degrees | distance, times the true | pitch points, % | his joints, % | joints, true camera |
|---|---|---|---|---|---|---|---|
| yamal | 70 | 2.7 | 5 of 5 | 0.5 to 3.2 | 73 | 2.7 | 4.4 |
| pulisic | 34 | 2.8 | 2 of 2 | 1.6 to 2.1 | 28 | 1.8 | 3.0 |
| ronaldo | 54 | 44.5 | 1 of 3 | 0.8 to 1.5 | 100 | 42.0 | 7.8 |
| seriea | 28 | 2.7 | 4 of 4 | 0.3 to 0.8 | 48 | 3.1 | 2.9 |
| bellingham | 23 | 4.0 | 2 of 4 | 0.7 to 1.9 | 50 | 4.0 | 3.0 |
| debruyne | 50 | 4.2 | 2 of 3 | 1.3 to 2.3 | 80 | 3.9 | 6.2 |
| **all** | 36 | 3.2 | 16 of 21 | 0.3 to 3.2 | 65 | 3.4 | 4.1 |
| **all, body from two views** | 52 | 3.7 | 37 of 58 | 0.2 to 3.9 | 84 | 3.8 | 4.8 |

The joints in that table were fitted, so they beat the true camera without being better. The test on
pictures *not* fitted, and what the ball adds (all other views, then two):

| fitted | direction, degrees | within 5 degrees | joints not fitted, % | joints, true camera | pitch points, % | ball, % |
|---|---|---|---|---|---|---|
| contact picture alone | 6.6 / 12.2 | 10 of 21 / 11 of 58 | 8.3 / 9.3 | 4.1 / 4.8 | 95 / 100 | 46 / 40 |
| all up to contact | 3.5 / 4.8 | 15 of 21 / 30 of 58 | 4.2 / 5.6 | 4.1 / 4.8 | 55 / 100 | 22 / 14 |
| window and ball | 2.7 / 3.9 | 15 of 21 / 36 of 58 | - | - | 58 / 91 | fitted |

So the camera draws *him* right and the *pitch* wrong. His body is under 2 m deep and tens of metres
away; standing twice as far with twice the zoom looks almost the same.

The rule: the middle miss is at most 3%, and any answer from another direction fits at least 1.5
times worse. It accepts 28 of the 79 fits; 27 are within 5 degrees and the worst is 7 off. Those 28
are only 10 different views, 14 of the fits are from yamal, and the rule was chosen on these same
fits. On the contact picture alone the same rule lets errors of up to 174 degrees through.

## Is it circular?

Yes. A camera fitted to a body can only agree with that body. Three tests:

**Put back into the triangulation.** How far the body's joints move, middle, in cm:

| clip | with the true camera | with the solved camera | between the two |
|---|---|---|---|
| yamal | 4.5 | 3.2 | 3.7 |
| pulisic | 1.9 | 1.3 | 2.0 |
| ronaldo | 4.4 | 0.0 | 3.2 |
| seriea | 4.7 | 4.8 | 3.9 |
| bellingham | 1.9 | 1.5 | 1.4 |
| debruyne | 9.1 | 4.3 | 6.9 |
| **all** | 3.2 | 3.2 | 3.2 |
| **all, body from two views** | 5.6 | 3.7 | 5.6 |

The solved view does move the body, but not towards where the true camera would take it.

**Judged by a view none of the bodies has seen.** Middle miss, %, and how many tests improve by more
than 0.1:

| clip | tests | without | true camera | solved camera | true: better / worse | solved: better / worse |
|---|---|---|---|---|---|---|
| yamal | 20 | 4.4 | 4.4 | 4.6 | 8 / 8 | 6 / 9 |
| ronaldo | 5 | 12.0 | 7.8 | 9.8 | 5 / 0 | 3 / 1 |
| seriea | 11 | 3.6 | 2.3 | 3.5 | 7 / 3 | 3 / 5 |
| bellingham | 9 | 3.4 | 3.2 | 3.2 | 8 / 0 | 5 / 2 |
| debruyne | 2 | 7.3 | 7.3 | 7.3 | 0 / 0 | 0 / 0 |
| **all** | 47 | 4.1 | 4.2 | 4.2 | 28 / 11 | 17 / 17 |

A true extra camera helps more often than it hurts. A solved one is a coin toss. (pulisic and
vinicius have too few views for this test.)

**A joint made wrong on purpose in the returned view.** Its error in the body, right wrist / left
knee / right ankle, in cm: 4.1 / 4.5 / 6.6 with the true camera, 5.8 / 6.3 / 5.3 with the solved one.
With a body from two views: 11.3 / 15.1 / 16.5 and 7.8 / 9.8 / 7.7. A solved camera does not bake a
wrong joint in more than a true one does.

## Labels

**The body as the label: no.** Drawn through the solved camera it is 3.4 to 4.2% from ViTPose's
joints. The fine-tuned model is already within about 1.4% of ViTPose, and about 2% of the ankles a
person marked. Such labels would be worse than what the model does now.

**ViTPose as the label, the body as the check.** Keep a joint where the two agree within 4%. Against
the same body drawn through the *true* camera:

| clip | joints | check, middle | rank correlation | kept at 2% | they are off | rejected are off | kept at 4% | they are off | rejected are off |
|---|---|---|---|---|---|---|---|---|---|
| yamal | 1492 | 3.3 | 0.72 | 31% | 3.1 | 6.5 | 57% | 3.6 | 9.0 |
| pulisic | 488 | 1.8 | 0.67 | 55% | 2.4 | 4.9 | 77% | 2.5 | 13.7 |
| ronaldo | 292 | 5.7 | 0.69 | 16% | 2.7 | 5.4 | 39% | 2.7 | 7.6 |
| seriea | 1163 | 3.1 | 0.81 | 34% | 1.4 | 4.7 | 59% | 1.9 | 7.9 |
| bellingham | 874 | 3.7 | 0.68 | 23% | 1.7 | 3.7 | 55% | 2.3 | 5.9 |
| debruyne | 434 | 3.8 | 0.42 | 22% | 4.4 | 5.7 | 53% | 4.2 | 8.7 |
| **all** | 4743 | 3.3 | 0.69 | 31% | 2.2 | 5.2 | 58% | 2.7 | 8.0 |

That looks good, but the check and the truth share one body and so its errors. With a truth from two
*other* views, possible only in yamal, the correlation falls to 0.24, and the check does worse than
ViTPose's own sureness when each keeps the same number of joints:

| truth from | kept | check: off | over 10% | sureness: off | over 10% |
|---|---|---|---|---|---|
| the same body | 2737 | 2.7 | 2% | 3.0 | 9% |
| other views (yamal only) | 2123 | 6.0 | 23% | 5.2 | 18% |

The camera fit absorbs little of a wrong joint. Of a joint moved by 10% of his height before the fit,
88% still shows with one picture fitted, 91% with a window in which it is wrong throughout, and all of
it with a window in which it is wrong once. The trouble is the reverse: 42% of all joints fail at 4%,
many of them good. Toes fail most (56%), then wrists and ankles (50%), knees (47%), and shoulders
least (24%); the side turned away 49%, the near side 39%. The check does catch exchanged legs: in the
one hand-marked picture where ViTPose swapped the ankles (68% off) the check said 68 and 69%. Only 6
hand-marked ankles could be checked, too few to say more.

## The 27 refused shots

| clip | refused | body and joints | 8 pictures or more | direction accepted | and a possible place and zoom |
|---|---|---|---|---|---|
| yamal | 4 | 4 | 4 | 3 | 0 |
| pulisic | 2 | 2 | 2 | 0 | 0 |
| ronaldo | 1 | 1 | 0 | 0 | 0 |
| seriea | 7 | 7 | 3 | 2 | 2 |
| bellingham | 5 | 5 | 3 | 1 | 1 |
| debruyne | 2 | 2 | 2 | 2 | 0 |
| vinicius | 6 | 0 | 0 | 0 | 0 |
| **all** | 27 | 21 | 14 | 8 | 3 |

- The 8: yamal 3, 10, 11; seriea 11, 13; bellingham 9; debruyne 3, 7. They miss him by 1.5 to 2.9%.
- Moving the contact frame by one or two pictures turns them by less than 0.6 degrees, because the
  shift is itself fitted.
- Looked at by eye, the body lies on him in 6 of the 8. In both of debruyne the legs and the ball are
  clearly beside him, though the fit passes the rule.
- In the 3 with a possible place, the pitch agrees too, and nothing in the fit had seen it. In
  bellingham 9 the goal post and the penalty spot, in seriea 11 the penalty spot and the ends of the
  lines, and in seriea 13 a corner of an area are drawn within about 10 to 30 pixels of the real ones
  (read off the picture, not measured). In debruyne 7 the post is some 350 pixels off. The other 4
  show nothing to compare.
- Added to the triangulation and judged by each solved view in turn: 16 tests better, 5 worse, 12 the
  same, and the middle change is 0.09% of his height. That is too small to matter.
- Seven shots have too few pictures. Six of them have one, mostly because the background is lost at
  contact.

## Limits

- Few kicks: 21 held-out views in 6 clips; the clip vinicius cannot be tried at all.
- The held-out views are not like the refused ones. He is 30 to 350 pixels tall in them, about 100 in
  the middle; in the refused shots mostly 400 to 1100. Joints are sharper there but limbs are cut off.
- The rule was not tested on clips it was not chosen on.
- The ball's 2D place is unreliable in two views each of bellingham and debruyne.
- For a few refused shots the stored joints are from an earlier contact frame than the stored run's.
- No fine-tune was run, so nothing here shows what checked labels would do for the model.

## Files

`stored.py` reads the stored data and rebuilds bodies. `body_camera.py` is the solver. `scoring.py`
compares cameras. `measure_held_out.py`, `measure_circularity.py`, `measure_labels.py` and
`measure_refused.py` write `out/*.json`; `tables.py` prints every table, with more ways of fitting
than are shown here. `out/` holds footage and is not in git.
