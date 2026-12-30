# Ronaldo cameras, second pass: pitch level re-marked, tight shot solved

All by-eye marks were placed by a model, then snapped to the paint by code. Errors are median / 90th percentile, px. "Left out" = that marking was removed from the solve and then predicted, one marking at a time; its pixels had been found with a camera fitted to all markings. "Clean" = the marking was removed before anything was fitted or searched, and only then looked for (`validate.py`); this is the number to trust.

## Result

- **Pitch level:** the stored cameras were 8-11 px off the box front, the arc and the penalty spot. The new ones predict a left-out marking to 2.03 / 5.18 px, clean 2.02 / 6.41 px.
- **Lens offset:** kept for pitch level (0.50 m). It helps the left-out paint (clean 2.80 / 8.37 -> 2.02 / 6.41), makes no difference to the body, and is a fitted number, not a measured lens position.
- **Tight shot: provisional.** Cameras exist for 90 frames, 43 of them in one run around the kick (1717-1759). Every one from 1717 on is rated weak. At contact a left-out marking is missed by 24 px (4.6 % of his height). It is not used in the adopted five-shot body. Contact is taken as frame 1736, +-1.
- **Body fit:** pitch level's left-out error falls from 5.2 to 2.7 % of his height; its free clock offset falls from +15.5 to +5.6 ms, not to zero.

## 1. Pitch level (3111-3211; body frames 3123-3195 below)

Marked: goal line, six-yard front and right side, box front, arc, penalty spot, right post, crossbar. The goal frame is given a fixed 1.1 degree backward lean, measured in the live and high wide shots, in the solver, in the paint search and in the drawings.

| cameras | error on paint used | left out | goal line left out | six-yard side left out | clean |
|---|---|---|---|---|---|
| stored, on the new paint | 2.15 / 9.83 (box front 8.1, arc 8.5, spot 10.6, post 4.7) | - | - | - | - |
| new, no lens offset | 1.19 / 1.94 | 2.63 / 8.14 | 6.35 | 6.73 | 2.80 / 8.37 |
| **new, lens offset 0.50 m (adopted)** | **0.99 / 1.50** | **2.03 / 5.18** | 1.87 | 2.53 | **2.02 / 6.41** |

- "Error on paint used" is agreement with the paint the cameras were fitted to, and that paint was searched for near the cameras' own prediction. It is not accuracy. The stored row was fitted to other marks, some of the same lines, and is judged on paint found with the new cameras, which favours the new ones.
- **Clean test, by marking** (adopted): goal line 2.1, six-yard front 1.6, six-yard side 3.5, box front 1.1, arc 1.7, post 2.2, crossbar 4.3, penalty spot 7.6. The removed marking was found again in 443 of 448 cases, searching 20 px either way (crossbar 8 of 13). The arc was searched only 6 px either way, because the brighter box front runs 11-13 px from it, so its error cannot come out above about 6.
- **Against the pixels read by eye** (15 marks in 6 frames, that marking left out): 1.5 / 4.4 px with the lens offset, 1.7 / 4.7 without. Too few to choose between the two; the penalty spot is worse with the offset (14.6 against 3.7 px in the one frame marked).

**Lens offset: keep it.** Over all 101 frames it lowers left-out error from 3.24 / 8.23 to 2.23 / 5.37 px, clean from 3.53 / 8.68 to 2.25 / 6.20. The offset itself is only known to 0.38-0.69 m (range when one marking is left out). Smoothness hardly changes (second difference of pan 0.0231 -> 0.0216 deg, tilt 0.0065 -> 0.0057 deg, focal 0.078 -> 0.076 %).

A model with uneven turf fitted the paint better (0.61 px) but failed on the post and crossbar when they were left out (9.5 and 4.9 px), so the pitch is kept flat.

Ratings: 76 good, 20 weak, 5 fail. Inside 3123-3195 only 3123-3128 and 3194 are not good.

## 2. Tight shot

Camera at (53.3, -63.9, 14.4) m, next to the live camera. A lens offset solves to 0 here, so none is used.

| frames | used, px | left out, px | left out, % of his height | clean, px |
|---|---|---|---|---|
| 1579-1588 | 1.6 / 2.6 | 6.8 / 12.5 | 1.4 / 2.8 | 6.9 / 15.7 |
| 1655-1691 | 1.5 / 3.0 | 4.9 / 11.2 | 1.0 / 2.5 | 5.9 / 12.5 |
| 1717-1733 | 2.9 / 5.2 | 10.2 / 28.4 | 2.6 / 7.2 | 10.1 / 30.7 |
| **1734-1739 (contact)** | 2.9 / 9.8 | 24.1 / 27.7 | **4.6 / 5.2** | 19.6 / 27.7 |
| 1740-1750 | 1.9 / 4.1 | 11.8 / 36.2 | 1.5 / 4.9 | 11.5 / 33.8 |
| 1751-1759 | 1.4 / 3.1 | 13.3 / 51.4 | 1.4 / 4.8 | 10.3 / 47.1 |

All frames together: 7.3 / 23.1 px left out, clean 8.3 / 24.7 (the marking was found again in 308 of 332 cases, searching 40 px). Ratings: 30 good, 60 weak, 0 fail. They use % of his height, not the pixel limits of the other shots, because he is much larger here: good = left out up to 2 % and at least three markings; fail = no paint, nothing to test with, or more than 6 % (what the body fit allows a weak picture, 1 sd). The worst frame has 4.9 %.

- **Flow** fails in the whip pan, 1692-1716: no cameras there. The weakest link used is 1733 -> 1734 (21 points).
- **At contact** the paint is thin: two parallel lines and the penalty spot, and the spot is still 5-11 px off in 1734-1738. From 1746 to 1755 only the six-yard front is seen; along that line the camera is held by the tracked background alone.
- **Contact: frame 1736, +-1.** The ball and most of the kicking leg are above the picture, so it cannot be seen directly. It comes from laying the body fitted to the other five shots over 22 joints marked by eye: mean error 4.5 % of height at 1736, 6.2 % at 1735, 9.8 % at 1737, 24.1 % at 1732 (the README's frame). The best fit at real-time speed is 1735.7; it stays within 1735.6-1735.8 when any one marked frame is left out or when large errors are not capped, and moves to 1735.2 if the playing speed is left free. The +-1 is a judgement that also allows for errors of the body and the cameras, not a standard deviation.

## 3. Effect on the 3D fit

`refit.py full` runs `pipeline/ronaldo/auto/tri_fit.py` twice, with `--cams stored` and `--cams v2`; output in `fit_stored/` and `fit/`. Per cent of his height, median (90th percentile); left and right fixed before the body is looked at.

| shot | left-out error before | after | joints rejected before | after |
|---|---|---|---|---|
| live | 4.0 (24.3) | 4.1 (24.1) | 66 of 400 | 65 of 400 |
| high_wide | 4.1 (28.4) | 3.4 (28.5) | 52 of 400 | 48 of 400 |
| behind | 4.4 (17.4) | 3.9 (19.5) | 41 of 384 | 40 of 384 |
| side_slow | 2.7 (11.4) | 2.3 (7.9) | 0 of 992 | 0 of 992 |
| **pitch_level** | **5.2 (10.2)** | **2.7 (7.5)** | 8 of 976 | 11 of 1168 |

- Pitch level now has 73 usable pictures instead of 61. On the same 61 the left-out error is still 5.2 -> 2.7, so the gain comes from the cameras.
- Its constant shift in the picture falls from (-2.0, -3.6) to (-0.5, 0.0) % of height.
- **Free clock:** +15.5 -> +5.6 ms. Most of the offset was camera error; about 5 ms remains unexplained.
- **The lens offset does not matter for the body.** Judged by a body that never saw this shot, the error is 2.72 % without it and 2.73 % with it. Fitting the whole body with each: joints differ by 0.16 cm (90th percentile 0.3, largest 1.4), and the peak ankle and toe speeds agree to 0.01 m/s. For scale, stored against new cameras moves the body by 2.0 cm (3.6, largest 12).
- **Not better:** ankle-toe line to ball centre at contact goes from 9 to 6 cm, where a touching boot would give about 11-18 cm. Error against the by-eye marks is unchanged (median 8.7 -> 8.8 %). The ball position still comes from the stored cameras.

## 4. The tight shot in the body fit

`pipeline/ronaldo/auto/tight.py` has since added outlines and body answers for frames 1724-1748, and `tri_fit.py --shots six` uses them; the adopted body keeps five shots.

## 5. Limits

- The lean, the spot detector and the choice of model were settled while looking at these same marks, so even the clean test is somewhat optimistic. The body check in section 3 is the more independent one for pitch level.
- Tight-shot cameras have no such check beyond the 22 by-eye joints, which also set the contact frame.
- Pitch sizes are nominal (penalty spot at 11 m, and so on).
- `cameras_v2.json` was rebuilt on 2026-12-21 after two faults in the paint search were fixed (posts searched without the lean; the goal line's two halves joined across the goal, which let 128 pixels in 3206-3211 come from between the posts). Seen from pitch level that moves him by 0.1 px (median, largest 2.7 px of 199), and the body by 0.02 cm (median, largest 0.6). `pipeline/ronaldo/auto/fit/`, `fit_six/` and everything copied from them were made with the file before that.

## 6. Run order (from the project root)

    U="uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python"

`extract.py`, `mark_pitch.py`, `final_pitch.py`, `table_pitch.py`, `start_tight.py`, `mark_tight.py`, `final_tight.py`, `lean.py`, `validate.py pitch`, `validate.py tight`, `build.py`, `refit.py full`, `refit.py compare`, `refit.py table` (prints section 3), `contact_tight.py`. The last one reads `pipeline/ronaldo/auto/fit/body.json`, so it needs a body fitted with the new pitch-level cameras; its result, frame 1736, is written into `build.py` by hand. `work/` and pictures are not in git; `work/frames` points to a temporary folder and must be refilled by `extract.py`. Everything after `start_tight.py` and `mark_pitch.py` was re-run on 2026-12-21; the chain was not re-run from an empty folder.
