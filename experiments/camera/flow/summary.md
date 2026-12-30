# Carrying a camera through frames with few lines, by optical flow (issue #13)

**Verdict.** It works for the high broadcast cameras. Tracking points picked on grass only, never on painted lines, a gap of
50 frames is crossed and agrees with the line-solved cameras to a median of 0.1-0.4 px near the player, and 80 frames to 0.1-1.4 px. It does **not** repair the Ronaldo
pitch-level shot: the frames it would start from are themselves wrong. The tight shot can probably be solved from its own
lines; flow cannot cross its whip pans.

## Method (`flow_camera.py`)
- Shi-Tomasi corners spread over the grass, pyramidal LK, forward-backward check (0.5 px), RANSAC at 1.5 px. Players, paint
  and boards are masked by colour when points are picked and where they land; no player outlines are used. The tracker's windows (31 px,
  wider at the coarse levels) and the coarse start in fast pans could still see nearby paint. The check without it is under Test 1.
- Points are undistorted, then 3 rotation numbers + log zoom are fitted (Huber). Position and lens stay the anchor's. "Same
  k1" means the same bend in the picture: k1 = kd * focal^2, as in the existing solves.
- Links of 25, 5 and 1 frames, longest first, so few errors add up. Forward and backward are blended by distance in frames.
- `reanchor()` adds visible lines, with the flow as the prior. `carry_lever()` is for a lens that sits ahead of the pan axis.

## Test 1: solved frames treated as if they had no lines
Distance in px from the line-solved camera, for points within 1 m of the player, 1 m up (0 m and 1.8 m differ by < 0.15 px at
the median). Median / 90th percentile / worst frame. 12 gap positions per row (10 and 5 for the 80-frame Ronaldo gaps), overlapping.

| shot | gap | one direction | blended | no flow, interpolated (median) |
|---|---|---|---|---|
| Pulisic live | 10 | 0.09 / 0.27 / 0.62 | 0.06 / 0.13 / 0.26 | 0.15 |
| | 25 | 0.15 / 0.40 / 0.81 | 0.08 / 0.22 / 0.73 | 0.56 |
| | 50 | 0.18 / 0.38 / 0.83 | 0.10 / 0.26 / 0.71 | 2.0 |
| | 100 | 0.29 / 0.54 / 0.88 | 0.12 / 0.35 / 0.76 | 8.1 |
| Ronaldo live | 10 | 0.26 / 0.65 / 1.26 | 0.20 / 0.61 / 1.12 | 3.0 |
| | 25 | 0.35 / 0.63 / 1.68 | 0.25 / 0.49 / 1.29 | 8.8 |
| | 50 | 0.39 / 0.83 / 2.26 | 0.31 / 0.60 / 1.50 | 21 |
| | 80 | 0.44 / 1.25 / 2.32 | 0.32 / 0.56 / 1.48 | 27 |
| Ronaldo high wide | 10 | 0.29 / 1.09 / 3.97 | 0.17 / 0.83 / 4.59 | 3.1 |
| | 25 | 0.30 / 1.39 / 5.19 | 0.24 / 1.38 / 4.27 | 11 |
| | 50 | 0.46 / 1.17 / 4.43 | 0.41 / 2.28 / 4.76 | 33 |
| | 80 | 0.77 / 3.43 / 4.53 | 1.43 / 3.02 / 5.03 | 34 |

- **No frames were lost** in any row, here or in Test 2.
- **Paint check** (`grass_blank`): with every non-grass pixel replaced by the local grass tone before tracking, the blended medians are
  0.05 / 0.08 / 0.11 / 0.14 px (Pulisic live, 10 / 25 / 50 / 100 frames), 0.21 / 0.23 / 0.29 / 0.28 (Ronaldo live, 10 / 25 / 50 / 80) and
  0.18 / 0.22 / 0.41 / 1.33 (high wide), at most 0.04 px from the table except 1.33 against 1.43. So the result does not come from paint.
- 100 frames was only possible on Pulisic live; the Ronaldo shots have 86-91 solved frames, so 80 is their longest gap.
- Blended, median angle and zoom differences: at most 0.008 deg pan, 0.006 deg tilt and 0.1 % focal, except high wide at 80
  frames (0.055 deg, 0.016 deg, 0.25 %).
- **Blending helps** in both live shots (median down 20-60 %). In high wide it helps up to 25 frames, hardly at 50, and at 80 it is
  worse than going forward, because the far anchor is off by about 4 px. Blending cannot remove an anchor's own error.
- **Longer links help more:** with 1-frame steps only, one direction over 80 frames is 0.6 / 1.7 / 1.6 px instead of 0.26 / 0.44 / 0.77.
- Weighting by accumulated covariance was no better, and much worse in high wide (90th percentile 8.6 px at 50 frames).
- Using the whole picture (stands, goal, paint) instead of grass points cuts link noise in Ronaldo live from 0.49 to 0.26 px.
- **Smoothness:** second difference of a fixed point, solved vs carried (median): 0.032 / 0.026 px Pulisic live, 0.197 / 0.186 Ronaldo
  live, 0.363 / 0.286 high wide. The solves are only slightly rougher, apart from single bad frames: in high wide,
  frame 1200 jumps 4.5 px against the flow and back, and 1175-1176 by 2 px. Those frames cause part of the "worst" column.
- One or two visible lines (`few_lines` in results.json) lowered the line error but not the distance to the solved camera, whose
  own line error is 1-2 px.

**What this does not show.** The reference is another solve, not the truth. Pulisic's was itself built from SIFT background
registration plus smoothed line corrections, so it shares information with the flow, and that shot hardly moves. Ronaldo live
is the fairest test. All three cameras are high and far away, with sharp grass.

## Test 2: Ronaldo pitch level (3132-3163, 26 weak / 6 fail; 3120-3129, 1 / 9)
Error on the stored line points, median px. Fitted / held-out features; good / weak / fail by the project's own rule.

| 3132-3163 | fitted | held out | verdicts |
|---|---|---|---|
| stored solve | 2.24 | 4.20 | 0 / 26 / 6 |
| carried forward | 2.97 | 4.59 | 0 / 16 / 16 |
| carried backward | 5.68 | 7.96 | 0 / 2 / 30 |
| blended | 3.88 | 6.09 | 0 / 7 / 25 |
| blended + visible lines | 2.50 | 4.44 | 0 / 29 / 3 |

The last row uses the covariance of the blended camera, (1-t)^2 forward + t^2 backward, as its prior.

3120-3129, carried back from 3130: fitted 2.49 -> 2.89, held out 5.41 -> 5.46. **No improvement.** Two causes were found:

1. **The "good" frames are not good.** An automatic check for grass on both sides of each stored point gives a median of 0 % for
   `halfway` (72 frames) and `touch_left` (75 frames), and 44 % for `arc`. In the frames looked at (3131, 3134, 3142, 3158, 3164,
   3180) the first two sit on advertising-board lettering or the board's edge, and `arc` partly on players' legs. In 3164 and
   3180, called good, the drawn box line misses the visible paint by several px. The same check passes nearly every line in live and
   high wide (weakest: live `touch_left`, 68 %).
2. **The camera's viewpoint moves.** Grass and stands do not move as one rotation: after fitting the stands, the grass is left
   16 px off between 3139 and 3164 (at most 1.4 px over 25 frames in the three other shots). A free position moves 7 cm for a
   5 deg pan, mostly along the change in viewing direction. That fits a lens about 0.7 m ahead of the pan axis (0.56-0.81 m per
   pair). It is an inference from flow, and it does not matter for cameras 50 m away.

With the lever, forward and backward agree to about 1.3 px instead of 5-11. That shows consistency, not correctness: both
anchors share the bad features. After dropping the off-grass points and solving again with the lever, the 19 box-front and arc
measurements in 3149-3163 fit as before (2.40 -> 2.37 px; they were in that fit), nearer lines improve (1.89 -> 1.56), but
carrying from those anchors still misses them by 5.2 px. If they are left out of the fit, they are missed by 6 px. **The two
solves (stored, and cleaned with the lever) differ by a median of 5 px at the player and up to 20 px.** That is a difference between two
solves, not a measured uncertainty: neither is checked against the truth, and I have no camera that I would replace the stored ones with.

## Test 3: tight shot (1514-1933)
Looked at every 12th frame, and more closely at 1578-1600, 1660-1704 and 1712-1756. No lines were marked.
- 1578-1588: crossbar, near-side view of one post, goal line, six-yard front line, some with the six-yard side line. Blurred until about 1582.
- **1668-1672:** goal line, six-yard side and front lines with their corner, penalty-area side line, penalty spot, box front in the corner.
- **1684-1688:** corner flag and arc, goal line, touchline, penalty-area side line, box front line with the start of the penalty arc.
- **1720:** six-yard corner, penalty spot, box front line and penalty arc. 1724-1732: spot, box front, arc, a piece of the six-yard line.

So anchoring looks feasible, and the README's "one or two nearly parallel lines" is too pessimistic. It would take hand-marking about 1584,
1670, 1688, 1720 and 1728, a joint solve for one position and lens, then rotation and zoom for the kick frames. Flow alone will not do:
pans reach about 290 px per frame with blur, and links fail (< 20 points) in several stretches, including 1703-1712, so nothing before
that reaches the kick. Within 1720-1756 flow holds, but grass and whole-picture tracks disagree by 3 px after 12 frames and 12 px
after 24. Flow also cannot cross the cuts at 1514 and 1934. The kick itself may be later than the README's 1732: he is
upside down around 1740-1744 and on the ground at 1748. Worth checking by eye.

## Limits
- **Anchors:** the carried camera is never better than its anchors.
- **Zoom:** separated from rotation only by points spread over the picture. A small patch of grass, or a long lens, leaves zoom weak.
- **Lens bend** is assumed known and constant; a wrong value looks like slow drift, worst in wide pictures.
- **Moving viewpoint:** a low camera near the pitch breaks the rotation-only model.
- **Motion blur** in fast pans removes grass texture. **Movers** were rejected here because grass filled most of the picture;
  a tight picture filled by players has too few points (many links after 1808 in the tight shot).
- Compression noise can move with the picture blocks; no separate test was made.

## Recommended use
1. Use it for gaps up to about 50 frames in high broadcast views: blend both ends, long links, whole picture where possible.
2. Use the one-step difference between flow and solve to flag bad solved frames (1200 in high wide).
3. Re-mark the pitch-level shot (box front line and arc on real paint; drop halfway and far touchline) and add the lever.
4. Mark and solve the tight shot from its own lines.

## Files
`flow_camera.py` (method), `test_*.py` (tests), `report.py` (figures), `results.json`, `drift.jpg`; local only: `overlay.jpg`, `sheets/`, `cache/`.
Run order: `test_gaps`, `test_pitch_level`, `test_translation`, `test_lever`, `test_clean`, `test_tight`, `report`, each with
`uv run -q --with matplotlib python experiments/camera/flow/<name>.py`.
