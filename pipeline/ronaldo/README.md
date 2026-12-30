# Cameras for Ronaldo's overhead kick (Juventus v Real Madrid, Turin, April 2018)

Video `video/Nt8198a0acA/source.f616.mp4`: 1080p, 25 fps, 3699 frames. Output: `cameras.json` (same layout as
`experiments/ball/ball_track/cameras.json`: views -> offset from that shot's contact -> frame, camera {position, rotation, focal, k1}, verdict,
paint_rms_px, n_features, source), `pitch.json`, `traces.json` + `features_key.json` (named features), `marks.json`
(his joints by eye), `work/` (per-shot tracks, solves, player check). `check_picture.py` draws the check picture from the video (not included).

Axes as in the first clip: origin mid goal line of the goal he scores in, x into the pitch, y along the goal line
(+y = the side away from the main camera), z up, metres. Posts at y = +-3.66, bar 2.44.

## The footage
- Shots (cut finder `pipeline/workflow/cuts/cut_clip.py`, exact): live 0-505, high wide 947-1227, behind the goal (high) 1228-1513,
  tight follow 1514-1933, side slow motion 2571-2858, low far-end long lens 2859-3098, pitch level 3099-3353.
- **Not interlaced, no repeated frames.** No combing on the ball or boots at 1:1 to 4x crops (live 428-433, side 2700-2710).
  No two consecutive frames are equal in any of these shots (smallest mean difference 0.9-4 grey levels). The slow-motion
  replays (side, low) are high-frame-rate pictures, not repeated frames.
- Contact (ball on the boot, by eye in enlarged crops): live **431**, high wide **1176**, behind **1458**, side **2704**,
  low **2924** (+-1), pitch level **3160**. Tight: about **1732 +-2**, estimated: his kick happens above the top edge of the picture.

## Pitch
105 x 68 m (Wikipedia "Juventus Stadium" infobox, agreeing with other guides; no official club figure found).
Checked: with each camera fixed by the penalty area and goal (sizes fixed by the laws), the far touchline fits best at
68 m in live (0.9 px; 67 m 2.5 px, 69 m 3.5 px) and 67-68 m in high wide. So the **width is confirmed to about +-0.5 m**.
The **length is not verified**: only the pitch-level view sees the halfway line, nearly edge-on, and its fit does not
change between 100 and 110 m (`verify_pitch.py`). The main camera solving to x = 52.0 m (beside the halfway line) fits 105 m.

## What was done
1. **Features.** In one key frame per shot I traced the named markings and goal frame roughly by eye on gridded
   pictures (`traces.json`); `snap_traces.py` moves each onto the centre of the paint / post / bar (ridge centre at half
   maximum, `pitchcam.marks.snap` + `keep_smooth`), the penalty spot onto its blob centre. `segments.py` (automatic Hough
   segments) was tried as a proposal tool but cluttered on crowds and boards; naming by eye on the grid was faster.
2. **Carrying through the shot** (`track.py`): frame to frame, SIFT background matches (UEFA logo masked) give the turn and
   zoom; then every template feature in view is snapped automatically within 8 px, then 5 px, and the frame refitted.
   Lines seen within 1 degree of the horizon are not auto-snapped (pitch-level view: board edges).
3. **Solve** (`solver.py`, `solve_shots.py`): one position and one lens bend (kd) per shot, rotation and focal per frame,
   principal point at the centre, soft-L1, each feature counting once. About a fifth of the named features are **held
   out** in every frame (never fitted, only measured), including the crossbar or a post. Position free per frame was
   also tried; it is kept only if the held-out error drops by more than 10 % and 0.2 px. Only high wide passed
   (1.55 -> 1.34 px, the position moves by less than 0.2 m); everywhere else the fixed position was as good or better.
4. **Verdicts:** good = used paint <= 2 px over >= 3 features, held-out <= 3 px, spread >= 4 % of the picture; fail = used
   > 3.5 px or held-out > 5 px; weak = in between.
5. **Player check** (`playercheck.py`): his head, hip midpoint and both ankles marked by eye at contact in each solved
   shot, triangulated, projected back.

## Results (frames solved around the kick)

| shot | frames | camera | good / weak / fail | paint used, held-out (median px) | features (median) |
|---|---|---|---|---|---|
| live | 380-470 | (52.0, -65.8, 15.1), f 6300-8200 | 91 / 0 / 0 | 1.26, 1.28 | 9 |
| high wide | 1120-1205 | (15.4, -56.9, 9.6) | 84 / 2 / 0 | 1.73, 1.34 | 10 |
| behind goal | 1420-1485 | (-33.8, 0.5, 17.2) | 47 / 15 / 4 | 1.45, 2.60 | 7 |
| side slow | 2650-2760 | (53.4, 67.9, 16.9), f 11600-22000 | 77 / 11 / 23 | 0.82, 1.40 | 3 |
| low far end | 2895-2960 | (75.4, -37.8, 6.4)?, f 14000-21500 | dropped (paint 28/27/11) | 1.17, 4.55 | 4.5 |
| pitch level | 3120-3195 | (-4.2, -14.6, 1.15), f about 2200 | 31 / 30 / 15 | 2.00, 2.72 | 5 |
| tight | 1700-1760 | - | 61 unsolvable | - | 0-2 lines |

Side slow's 23 fails are all after he lands (2728-2760): one or two lines left in view.

**Player check at contact** (5 kept shots; median of 4 joints; "loo" = point triangulated from the other shots only):

| shot | his height | error, all | error, loo |
|---|---|---|---|
| live | 170 px | 11.5 px, 6.7 % | 16.4 px, 9.6 % |
| high wide | 177 px | 14.6 px, 8.2 % | 18.2 px, 10.3 % |
| behind | 141 px | 16.1 px, 11.4 % | 21.5 px, 15.2 % |
| side slow | 398 px | 14.9 px, 3.7 % | 44.3 px, 11.1 % |
| pitch level | 203 px | 13.8 px, 6.8 % | 18.3 px, 9.0 % |
| low far end | 397 px | - | 122-160 px, 31-40 % |

The hip alone does better (live 8.8 px 5.2 %, high wide 11.3 px 6.4 %, behind 13.6 px 9.6 %, side 1.8 px 0.5 %, pitch
level 6.0 px 3.0 %). Any two kept shots agree to 3-14 px. The ankles are the worst: the kicking foot moves about 0.5 m
per 25-fps frame, so a contact frame that is off by half a frame moves it 20+ px.

**Angles between lines of sight to him at contact:** live-high wide 28, live-behind 119, live-side 113, live-pitch level
84, high wide-behind 95, high wide-side 140, high wide-pitch level 56, behind-side 112, behind-pitch level 46,
side-pitch level 158 degrees (all pairs in `cameras.json`). Plenty of crossing views: unlike the first clip, depth is
well pinned at contact.

## Usable for 3D / dropped
- **Usable:** live, high wide, side slow (best: big, slow, fits), pitch level (weak in places), behind (weakest kept:
  held-out post 2.6 px, player check 11-15 %).
- **Dropped: low far end.** The paint fits (1.2 px), but with a 15-20 000 px lens, parallel lines and one post the
  camera's distance is not pinned: different start points give cameras 20 m to 500 m away with almost the same fit, and
  the goal line alone stays 9-13 px off whatever is tried (probably pitch camber or line width: a few cm at 80 m).
  His joints from the other five shots land 120-160 px (30-40 % of his height) from the marks.
- **Dropped: tight follow.** At most two nearly parallel lines in a fast whip pan, and he is out of the picture at contact.
- **No shot is shown to place him to within 4 % of his height.** The best (side slow 3.7 % with all views, hip in pitch
  level 3 %) pass only with their own marks pulling the point; leave-one-out gives 9-15 %. Part of this is the check
  itself: only the contact frame was marked, his body is half hidden by De Sciglio in live, high wide and low, the marks
  are on 140-200 px figures, and contact is known only to the nearest frame.

## What is weak
- Only contact frames were marked (24 marks), not the 8 per shot asked for; the replays are not time-mapped, so no other
  common instants were checked.
- Behind: the near post (held out) is 2.6-3 px off; the camera is high and close, the post thick.
- Pitch level: wide lens with k1 < 0, distant lines squeezed near the horizon; held-out crossbar and far touchline 2.7 px,
  15 fails mostly at the start (3120-3140).
- Length of the pitch not measured from the footage.
- Mirror check: the template is symmetric in y, so each shot's side was decided by which way the goal faces in the
  picture; all five kept shots put him at y = -2.0 to -2.3 m, x = 11.1-11.5 m (hip 1.43 m up), so they agree.

## Run
    uv run python pipeline/ronaldo/snap_traces.py
    uv run python pipeline/ronaldo/track.py live            # side_slow --key 2660, pitch_level --key 3130; others default to contact
    uv run python pipeline/ronaldo/solve_shots.py live
    uv run python pipeline/ronaldo/verify_pitch.py
    uv run python pipeline/ronaldo/playercheck.py live high_wide behind side_slow pitch_level
    uv run python pipeline/ronaldo/finalize.py && uv run python pipeline/ronaldo/check_picture.py
