# Ball track: Pulisic's bicycle kick, cross to net

`ball.json`: ball centre per frame, offsets -116..+95 from the strike (60 fps, live view's clock), with sd, speed and speed sd, and the events. Axes: origin mid goal line, x into the pitch, y along the line (+y = far post from Pulisic), z up, metres.

## What the ball does
- **Cross kicked** by the US crosser (dark shirt, yellow boots) near the +y byline at (1.44, 15.99): his boot meets the ball between frames -118 and -117 by eye in live, side and front (ball at rest at his foot through -118, blurred and moving at -117). The fitted flight, run backwards, reaches ball-on-grass height at -117.0. It leaves at 18.8 m/s, flies past Haiti #8's leg, and peaks at 4.4 m around -50. Event `cross`, offset -117, which is also the first tracked frame. The yellow blobs on the grass in live at -116..-111 are the crosser's boots, not the ball (an early look misread them as -114).
- **Cross** (-45..0): drops from 4.4 m at about 11 m/s, slight curl (Magnus term).
- **Strike** (0) at (7.54, -7.04, 1.83), about 7 cm from his kicking toe in `kick.json`. 11.4 m/s in, **20.0 m/s out (72 km/h)**. Leaving each view out in turn moves this between 19.8 and 20.1 (`leave_one_out.json`). Call it ±0.3 m/s; the fit's own ±0.1 is too small.
- **Bounce** at +16.4 on the grass at (4.65, -2.93), 14 m out from the post. Speed drops from 18.9 to 14.3 m/s, and the ball rises to 1.58 m.
- No touches by defenders between the bounce and the post: the kink scan is flat from +20 to +50. It passes just in front of the Haiti defender by the far post.
- **Far post**, inside: the centre is on the line at +56.2 at y = 3.55-3.58, z = 1.37 (bar 2.44). The ball is 0-2 cm inside the post's inner edge, so it goes in off the post. Speed drops from 11.4 to 8.9 m/s, nearly all of its +y motion is lost, and it carries on into the goal. The whole ball is over the line at +57.0. The in-goal view's "close to the left post" at its frames 3990-3996 is this moment: the in-goal view is slowed down (see Timing).
- **Net** about +71-73 at x ≈ -2.3, y ≈ 3.4, z ≈ 0.75. The track breaks at +73. In the front view, a patch of net above the far post starts moving at +70-71 (`checks.json`). After that, the ball sags in the net and drifts towards -y: smoothed two-view triangulation, not ballistic, sd 5 cm.

## The cross part (-116..-46, `cross_fit.py`)
Cameras and time maps now run back to -125 (`ball_cameras.py`, `time_maps.json`). Paint check: low -82 fails, and low -69..-19 has too few lines (registration only). There are no cuts in live, side or front back to -160. Low pans with the ball. The in-goal shot starts after a dissolve, and its repeated frames put its first picture at about -100 real, so it adds nothing to the cross. Detections come from `track.py --cross`, guided by the backward extrapolation, then by their own triangulation.

One flight from the cross to the strike (`track.py --cross`, report in `fit_report_joint.json`) fits the cross but pulls the established -45..0 part: the strike moves 6 cm up, and live and low errors there grow from 2.1 to 2.9 px and from 12.7 to 16.9 px. The ball slows from 19 to 11 m/s, through the range where a football's drag changes, so one drag and spin is too stiff. So the cross has its own gravity + drag + Magnus flight, joined to the -45..+95 track at -45. Its position and velocity there are held to the existing values (gap 0.9 cm, 0.27 m/s), and -45..+95 is unchanged.

Results:
- Reprojection error in px, median / 90th percentile: live 1.8 / 3.3, side 1.1 / 2.1, front 2.2 / 4.7, low 11 / 19. Two live points at -115 and -114 were dropped (on the boots).
- chi²/dof 0.38.
- Launch speed 18.8 m/s ± 0.1, statistical only.
- sd for the cross includes a systematic part: the spread of fits with live+side only, without front and without low (max 15 cm, median 2 cm along the direction live and side see worst), plus a 2 cm floor. Front's paint lines over -117..-55 have a median of 0.6 px, and low's 1.8 px.
- Front and low each repeat one frame before -48. Their view frame k there shows real time k+1, so when drawing, use `real_offset` in `cameras.json` (set for every view frame), not k. Drawn at k, the ball looks 20-40 px off in those views.
- Frame -113 has one usable view; its sd is doubled and `seen_views` says so. The flight is pinned on both sides there.

## Method (`track.py`, ~30 min; `--refit` reuses `detections.json`)
1. **Cameras** (`ball_cameras.py` → `cameras.json`). For live, side, front and low over -48..+100: the contact camera's position from `experiments/first_kick/results/bicycle/cameras_v3.json` is held, and rotation and zoom are found by SIFT background registration. Keyframes are 4 frames apart, and each one is also pulled onto the painted lines, which stops drift. The paint check uses the experiments/first_kick/sequence/cameras.py line rms. Median results: live 0.6 px, side 0.9, front 1.0, low 1.5. A frame fails above 3.5 px: front +44, low -10 and +16 are dropped. Low before -19 sees no lines and relies on registration only. The in-goal camera is locked off.
2. **Timing** (`time_maps.json`). The in-goal and low replays are slowed by repeating frames: in-goal repeats 1 frame in 3-6, and low repeats every other frame after +73. Real time is therefore counted in new pictures, not frames. The in-goal clock also gets a free scale: 1.00 after the strike, 0.94 before. Fitted sub-frame offsets against live: side -0.13, front -0.02, low +0.91, in-goal +0.93 frames.
3. **2D centre** (`detect.py`, `guided.py`). The score is yellow hue × brightness × saturation, with green excluded (grass, steward's vest). The centre is the weighted centroid of the blob, which for a blur streak is its mid-exposure point. A tracker runs in ray space (the cameras only turn), then detection is guided twice by a rough 3D path triangulated from views that agree within 10 px. Late in the in-goal view, the ball's size gives its depth. Checked by eye on crops. A second, static yellow ball behind the goal shows in side and low; it is not followed.
4. **Events from the data** (`kink_scan`). A gravity parabola is fitted on each side of every frame (±7) to the triangulated points. Peaks: 0 (strike) 98, +16 (bounce) 86, +56 (post) 34, +73 (net) 19. Nothing else is above 10.
5. **Fit** (`ballfit.py`, `flight.py`). Gravity, quadratic drag (k = 0.020 /m, prior 0.013 ± 0.006) and a Magnus vector per segment, with weak priors. Position is continuous at each event, and velocity is free there. The bounce centre is held at 0.11 m. Reprojection sigma per view is a base (live and side 1 px, front and low 1.5, in-goal 5) plus 12% of the ball's diameter in pixels. The in-goal view gets full weight only from +48 to +64, around the line. The fit uses soft-L1, drops points beyond 4σ (2 dropped), then refits. sd comes from the Jacobian covariance; chi²/dof is 0.68.

## Checks (`checks.py` → `checks.json`, `ball_on_frames.jpg`)
Reprojection error in px, median / 90th percentile. The ball is about 6-9 px across in live and side, 25-40 in front, 40-70 in low, and 10-300 in in-goal.

| view | -45..-1 | 0..20 | 21..50 | 51..62 |
|---|---|---|---|---|
| live | 2.1 / 5.0 | 2.2 / 3.2 | 1.9 / 3.2 | 1.4 / 2.9 |
| side | 1.7 / 3.1 | 1.9 / 3.7 | 1.6 / 2.2 | 1.9 / 3.0 |
| front | 4.7 / 8.1 | 5.1 / 9.2 | 3.3 / 12.1 | 5.3 / 10.3 |
| low | 12.7 / 18.0 | 12.6 / 25.7 | 7.8 / 12.4 | 8.5 / 13.5 |
| in-goal | 11.4 / 13.3 | 12.6 / 14.1 | 9.0 / 11.3 | 8.7 / 18.7 |

Lowest centre is 0.165 m (frame +16), so the ball never goes below the ground. It crosses the line between the posts (+y, far post) and under the bar.

## Weak stretches
- **Low view**: 8-13 px, about 3-4 cm at its zoom. This is the camera, as with the skeleton. Its early frames (before -19) are registration only.
- **In-goal view**: a steady ~11 px bias, from the camera. Up close (+57..+65) the ball is huge and blurred.
- **Around +10..+16**: the ball is among legs in front and low and is lost for a few frames.
- **In the net** (+73..+95): two views only (live and front), smoothed, sd about 5 cm.
- **Contact itself**: the strike is modelled as instantaneous at offset 0.
