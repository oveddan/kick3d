# Foot out of the ball at contact (Pulisic, offset 0 only)
Run: `pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/toe_in_ball/fix.py`. Numbers: `fix_results.json`. Pictures: `before_after_3d.jpg`, `before_after_live.jpg`. The changed scene is the copy `scene_contact/`; `scene/` is untouched.
Ankle, toe and ball centre at offset 0 were solved together. No other position moves. All numbers are Pulisic. "Foot line" = ankle to toe.

| Pulisic, distance to ball centre | before | after |
|---|---|---|
| toe / ankle | 11.0 / 11.0 cm | 17.7 / 16.1 cm |
| foot line (ball radius 11 cm) | **5.1 cm** | **13.7 cm** |
| closest point, 0% ankle, 100% toe | 50% | 43% |
| foot length / shin length | 19.45 / 35.1 cm | 19.44 / 35.5 cm |

**Why at least 13.5 cm:** it is a drawing criterion: ball radius 11 + the drawn foot's 2.04 cm half-thickness + 0.46. It lies inside the 11 to 14 cm physical range. The pictures and priors alone, with no limit and no pull to contact, give 14.3 cm. 12 cm was the first choice, but there the drawn foot still cut 0.4 cm into the ball.
The drawn foot now clears the ball by 0.7 cm (at its smallest thickness; the page thickens lines when zoomed far out). Foot length is held by a tight penalty (sd 2 mm), not fixed.
**How far each moved (Pulisic).** Ball 8.5 cm, almost all (8.2 cm) away from the live camera, which cannot see depth. Ankle 2.5 cm, up (1.6) and toward the goal (1.4). Toe 0.4 cm.
The push direction, foot to ball, is within 9 degrees of the ball's change of velocity in the original flight fit. That makes the result plausible; it does not prove it.

**Miss against the pictures (Pulisic), before -> after.**

| item | picture | px | cm |
|---|---|---|---|
| ankle, hand mark | live / front | 2.1 -> 0.8 / 4.2 -> 1.3 | 2.6 -> 1.0 / 3.0 -> 0.9 |
| toe, hand mark | live (the only one) | 2.6 -> 2.3 | 3.3 -> 2.9 |
| ball, detection | side / front | 4.1 -> 1.9 / 15.1 -> 6.6 | 5.2 -> 2.4 / 10.7 -> 4.6 |
| ball, detection | low | 17.1 -> 19.1 | 5.2 -> 5.8 |

Live has no ball detection. Each picture is compared at its own time (side is 0.13 frame early); ignoring that, the ball before misses by 4.8 px (side) and 15.5 px (front). The low camera's frame 0 really shows offset +0.91, so its frame -1 (offset -0.09) is used.
AI by-eye marks (6): three get closer, live toe stays, front toe worsens 6.7 -> 7.1 px and front ankle 2.8 -> 5.1 px.
**Playback (Pulisic), offsets -1 to +1.** Smallest foot line distance: 5.1 cm before (under 11 cm from offset -0.17 to +0.26), 13.7 cm after, at offset 0. No sampled moment (4001) is under 11 cm.
**Step in the ball's path (Pulisic).** The ball at 0 is 8.5 cm off the flight fit. Drawn speed into contact drops from 11.5 to 7.5 m/s, and out of it from 20.0 to 15.2 m/s, for one frame each. The turn is 107 degrees instead of 133. This may show as a small hitch in slow motion.

| sensitivity (Pulisic), cm | foot line | ankle moved | toe moved | ball moved |
|---|---|---|---|---|
| **limit 13.5, ball sd 8** | 13.7 | 2.5 | 0.4 | 8.5 |
| limit 11 / 12 / 14 | 12.0 / 12.7 / 14.1 | 2.6 / 2.6 / 2.5 | 1.2 / 0.8 / 0.5 | 7.4 / 7.8 / 8.7 |
| ball sd 4 / 15 | 13.5 / 14.1 | 2.5 / 2.6 | 2.3 / 0.7 | 6.9 / 9.2 |
| without low / without front ball | 14.0 / 13.5 | 2.6 / 2.5 | 0.4 / 2.0 | 9.4 / 7.3 |
| stay-put sds divided by √3 | 13.5 | 2.2 | 1.1 | 7.6 |

**Sds used (per axis).** Hand marks: ankle 3 px (`handmarks/score/summary.md`), toe 7.5 px (2.5 times worse, `experiments/body/bodyfit/floor/summary.md`). AI marks: their own sigma times 2 (a choice). Ball detections: whole-clip rms, side 2.2, front 5.9, low 13.5 px (`experiments/ball/ball_track/fit_report_joint.json`). Stay-put: ankle 6.4, toe 7.6 cm (`kick.json`), ball 8 cm. Foot length 0.2 cm and pull to 13.5 cm 3 cm (choices).
**These weights are judgement calls, not calibrated uncertainties.** The stay-put priors come from fits that used some of the same pictures, so that evidence is partly counted twice.
**Solver.** SLSQP, converged. 12 starts shifted by about 3 cm per axis, and one with the ball on the other side of the foot, reach the same answer. Every sensitivity run converged. The script stops with an error if the solver fails or the limit is missed by over 1 mm, before writing and again on the stored numbers (13.74 cm).
## The copy (Pulisic)
`scene_contact/build.py` has three added lines, because the original takes the ball and strike from `experiments/ball/ball_track/ball.json`.
**Recomputed:** the strike position (same point as the ball at 0) and ankle and toe `motion` speed, with the original spline (`experiments/first_kick/sequence/fit.py`). At offsets -1 / 0 / +1: ankle 10.84 / 7.34 / 4.02 -> 11.26 / 7.34 / 3.71 m/s, toe 14.97 / 8.49 / 5.78 -> 15.10 / 8.49 / 5.79 m/s.
Check on 16 untouched speeds (offsets -5..-2, +2..+5): 11 match to two decimals, 5 are off by 0.01 m/s. Positions are stored to 0.1 mm, and the 5 are consistent with rounding.
**Stale:** foot speeds at -5..-2 and +2..+5, which the spline would change by at most 0.15 m/s; every `speed_sd` and the two joints' `sd` at 0 (random draws from the full fit); `preview.jpg`.
**Stale, ball speed:** it comes from the whole flight fit, and simple differences match only 3 of 8 stored values. From -1 to 0 the ball is drawn moving 12.5 cm (7.5 m/s) against a stored 11.4 m/s; from 0 to +1, 25.4 cm (15.2 m/s) against 19.9 m/s.
## What this is and is not
A physically constrained estimate at one frame, not a measurement of the true contact.
**Independent check:** none remains at the contact frame, because its hand marks are inputs. One would be new hand marks of the toe in a second view at contact, or predicting a held-out view with priors rebuilt without it.
**Deferred:** re-fitting the incoming and outgoing ball flights separately through the moved contact point (keeping the speed jump at impact), then regenerating ball speeds; the uncertainty of the result; contact time between frames; whether the camera clocks agree; playback clearance at every instant (it is sampled, not proven); the same limit for the automatic body in `v2/` and for Ronaldo; toe depth (no toe hand-marked in two views).

| Review finding | right? | action |
|---|---|---|
| script could write a failed solve; convergence flags dropped | right | stops with an error; flags recorded |
| closest-point function: ends clamped, coincident ends | clamp was fine; coincident ends divided by zero | guarded in `measure.py`; no number moved |
| cm misses used the depth at offset 0 | right | own time used; no number here moved |
| wording of foot length, push direction, rounding, 13.5 cm, weights; independent check and deferred work missing | right | reworded; added |
| radial vs per-axis sds | checked: the stored foot sds are 3D radii but are used per axis, so √3 looser | kept; row above shows the effect |
