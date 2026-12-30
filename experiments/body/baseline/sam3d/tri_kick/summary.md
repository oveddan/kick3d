# N-view triangulation of SAM 3D Body 2D joints with our cameras (out_kick)

Cells: median (p90) [n]. 'ours' = scene/kick.json reference body, which is NOT ground truth (its arms were seen to be worse than the model's in at least one frame). Triangulation: undistorted rays through our solved cameras, linear point, soft-L1 refinement (scale 2 px).

## 0. What was used

- raw answers present: 93 of 93 index entries (0 failed, 0 with no usable person).
- moments triangulated: 31 (views per moment: 3 views x 31); skipped moments: 0.
- views dropped for picking the wrong person (core 2D > 25% of height from ours): none among triangulated moments.
- skipped: none

Timing: each view uses its own replay frame for the moment (experiments/ball/ball_track/cameras.json views[view][offset]), the offset being the nominal time for all. Entries carry real_offset (sub-frame time of that frame) and repeat. I did NOT correct for it. Skew |real_offset - offset| in frames: live max 0.00 median 0.00 (n=31, repeat frames 0); side max 0.13 median 0.13 (n=31, repeat frames 0); front max 0.02 median 0.02 (n=31, repeat frames 0). 0.13 frame is 2 ms, so about 5 cm for a 25 m/s foot, and only matters near contact.

## 1. Reprojection residual of the triangulated point (px, per view-joint)

| group | live | side | front | all |
|---|---|---|---|---|
| head_neck | 2.3 (7.4) [62] | 1.7 (2.7) [62] | 0.6 (2.6) [62] | 1.7 (3.6) [186] |
| shoulders | 2.7 (6.3) [62] | 2.1 (4.1) [62] | 1.2 (3.5) [62] | 1.9 (4.9) [186] |
| elbows | 2.6 (12.4) [62] | 2.1 (4.1) [62] | 1.0 (3.5) [62] | 2.0 (5.7) [186] |
| wrists | 2.9 (13.9) [62] | 2.4 (4.1) [62] | 1.0 (3.1) [62] | 2.1 (7.0) [186] |
| hips | 2.6 (5.6) [62] | 1.8 (4.3) [62] | 0.8 (2.9) [62] | 1.7 (4.9) [186] |
| knees | 3.3 (11.2) [62] | 2.5 (4.8) [62] | 1.1 (3.9) [62] | 2.3 (5.6) [186] |
| ankles | 3.4 (17.3) [62] | 2.6 (7.7) [62] | 1.2 (5.6) [62] | 2.4 (10.4) [186] |
| toes | 3.5 (25.6) [62] | 2.9 (7.5) [62] | 1.3 (5.1) [62] | 2.7 (11.5) [186] |
| arms (sho+elb+wri) | 2.8 (11.9) [186] | 2.2 (4.1) [186] | 1.1 (3.5) [186] | 2.0 (5.4) [558] |
| legs/feet (knee+ank+toe) | 3.4 (17.3) [186] | 2.7 (7.0) [186] | 1.2 (4.4) [186] | 2.4 (8.5) [558] |

Two-view moments fit almost exactly (1 degree of freedom), so the residual is only informative where three views are present.

## 2. 3D distance to our reference body, cm

| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 3.0 (3.8) [16] | 4.1 (7.1) [36] | 7.0 (13.1) [10] | 4.0 (7.5) [62] |
| shoulders | 3.8 (6.9) [16] | 5.0 (7.9) [36] | 9.6 (13.4) [10] | 5.1 (8.9) [62] |
| elbows | 7.1 (15.9) [16] | 4.0 (10.3) [36] | 11.9 (57.1) [10] | 5.8 (17.6) [62] |
| wrists | 10.4 (22.5) [16] | 4.4 (15.1) [36] | 13.5 (43.3) [10] | 5.4 (22.9) [62] |
| hips | 4.3 (8.3) [16] | 5.0 (10.7) [36] | 5.4 (6.9) [10] | 5.0 (9.6) [62] |
| knees | 3.4 (4.0) [16] | 8.2 (15.4) [36] | 6.0 (10.0) [10] | 6.1 (12.7) [62] |
| ankles | 2.5 (3.0) [16] | 7.0 (21.8) [36] | 6.5 (9.9) [10] | 5.5 (19.5) [62] |
| toes | 7.2 (13.0) [16] | 10.9 (32.5) [36] | 7.6 (10.1) [10] | 8.8 (21.6) [62] |
| arms (sho+elb+wri) | 5.0 (19.2) [48] | 4.7 (10.3) [108] | 11.8 (42.4) [30] | 5.3 (17.7) [186] |
| legs/feet (knee+ank+toe) | 3.5 (9.0) [48] | 8.5 (21.7) [108] | 6.7 (9.9) [30] | 6.9 (17.3) [186] |

## 3. Left/right

Chain decisions: 62 (2 chains x 31 moments); ties (kept model labels): 0.

| chain | flipped relative to the model's labels, per view (flipped / moments where the view was used) | moments with any flip | named by ours (2-view orientation) | ours would prefer the opposite global naming (not applied) | min / median swap margin px |
|---|---|---|---|---|---|
| legs | live 1/31, side 2/31, front 1/31 | 4 | 0 | 0 | 0 / 0 |
| arms | live 1/31, side 0/31, front 1/31 | 2 | 0 | 1 | 0 / 0 |

Per-moment detail (moments with a flip or a tie): 
- +2: legs: flipped side (margin 271.0 px; named by model labels (majority))
- +4: legs: flipped side (margin 588.7 px; named by model labels (majority))
- +20: arms: flipped live (margin 29.0 px; named by model labels (majority))
- +28: legs: flipped front (margin 121.7 px; named by model labels (majority)) | arms: flipped front (margin 110.3 px; named by model labels (majority))
- +30: legs: flipped live (margin 10.9 px; named by model labels (majority))

## 4. Outlier views dropped (>= 3 views only)

Rule: held-out error of the joint's view against the point from the other two > 6% of his pixel height and > 5 expected sd (2D noise 3 px per joint propagated through the other two views' geometry, which is weak in depth). Sample: 31 three-view moments x 16 joints = 496 joint-moments; dropped 41.

- left_wrist: -18 (live, 31.5 px vs sd 4.0), +20 (live, 33.9 px vs sd 4.0), +24 (live, 25.8 px vs sd 4.0)
- right_ankle: -6 (side, 44.7 px vs sd 4.7), -4 (front, 74.3 px vs sd 14.1), +10 (front, 105.5 px vs sd 13.9), +14 (live, 36.9 px vs sd 4.0), +30 (live, 20.3 px vs sd 4.0)
- right_toe: -6 (side, 59.3 px vs sd 4.7), -4 (front, 94.0 px vs sd 14.1), +2 (live, 22.2 px vs sd 4.0), +10 (front, 126.0 px vs sd 13.9), +14 (live, 41.4 px vs sd 4.0), +30 (live, 26.0 px vs sd 4.0)
- left_knee: +2 (side, 28.1 px vs sd 4.8), +8 (live, 29.8 px vs sd 4.0), +10 (live, 26.5 px vs sd 4.0), +14 (live, 38.0 px vs sd 4.0), +20 (live, 34.0 px vs sd 4.0)
- left_ankle: +2 (side, 43.7 px vs sd 4.8), +4 (live, 21.9 px vs sd 4.0), +6 (live, 28.5 px vs sd 4.0), +14 (live, 41.8 px vs sd 4.0), +20 (live, 50.1 px vs sd 4.0)
- left_toe: +2 (side, 61.8 px vs sd 4.8), +4 (live, 35.0 px vs sd 4.0), +6 (live, 49.3 px vs sd 4.0), +14 (live, 57.8 px vs sd 4.0), +20 (live, 33.0 px vs sd 4.0)
- right_wrist: +14 (live, 24.3 px vs sd 4.0), +18 (live, 27.6 px vs sd 4.0), +20 (live, 47.8 px vs sd 4.0), +30 (front, 94.2 px vs sd 14.3)
- right_elbow: +18 (live, 28.8 px vs sd 4.0), +20 (live, 28.6 px vs sd 4.0)
- head: +20 (live, 33.6 px vs sd 4.0)
- right_shoulder: +20 (live, 33.2 px vs sd 4.0)
- left_elbow: +20 (live, 50.1 px vs sd 4.0), +30 (side, 24.6 px vs sd 4.8)
- left_hip: +20 (live, 42.4 px vs sd 4.0)
- right_hip: +20 (live, 31.9 px vs sd 4.0)

## 5. Leave-one-view-out (three-view moments only)

Sample: 31 moments, 1488 joint-view cases (496 per held-out view on average). Left/right labels come from the all-view consensus (so the held-out view has a say in the labelling, not in the positions). For each held-out view h: triangulate from the other two views, project into h, distance to the model's 2D in h ('tri from 2'). Same joints, same view: our reference body projected into h, distance to the model's 2D in h ('ours'). Caveats: the model's 2D is itself noisy, so both columns have a floor; 'tri from 2' also pays for the weak depth of two cameras (it extrapolates); ours was fitted from hand marks in these same replays (including front-view marks for the feet), so it is not independent of the pictures either. Camera angles at the hips are about 30 degrees (live-side), 53 (live-front) and 83 (side-front), so holding out front leaves the weakest pair and holding out live the best.

px, median (p90) [n]; and as % of his pixel height.

| group | held-out view | tri from 2 (px) | ours (px) | tri from 2 (% height) | ours (% height) | tri closer / ours closer |
|---|---|---|---|---|---|---|
| head_neck | live | 3.7 (9.1) [62] | 2.4 (9.8) [62] | 3.7 [62] | 2.4 [62] | 14 / 48 |
| head_neck | side | 4.1 (7.6) [62] | 3.4 (4.9) [62] | 4.1 [62] | 3.5 [62] | 21 / 41 |
| head_neck | front | 12.3 (22.6) [62] | 4.8 (7.7) [62] | 7.1 [62] | 2.7 [62] | 4 / 58 |
| head_neck | any | 5.0 (15.9) [186] | 3.4 (7.0) [186] | 4.5 [186] | 3.1 [186] | 39 / 147 |
| shoulders | live | 4.1 (8.0) [62] | 4.8 (10.6) [62] | 4.1 [62] | 4.8 [62] | 33 / 29 |
| shoulders | side | 4.5 (9.3) [62] | 2.7 (5.0) [62] | 4.6 [62] | 2.8 [62] | 11 / 51 |
| shoulders | front | 11.6 (25.4) [62] | 5.4 (11.0) [62] | 6.8 [62] | 3.0 [62] | 9 / 53 |
| shoulders | any | 6.2 (18.1) [186] | 3.9 (10.0) [186] | 5.3 [186] | 3.3 [186] | 53 / 133 |
| elbows | live | 4.2 (15.5) [62] | 4.9 (16.2) [62] | 4.2 [62] | 4.9 [62] | 39 / 23 |
| elbows | side | 4.8 (12.0) [62] | 2.4 (8.3) [62] | 4.9 [62] | 2.4 [62] | 13 / 49 |
| elbows | front | 13.3 (37.1) [62] | 5.2 (21.1) [62] | 7.7 [62] | 3.0 [62] | 10 / 52 |
| elbows | any | 6.6 (26.0) [186] | 4.2 (14.6) [186] | 5.2 [186] | 3.7 [186] | 62 / 124 |
| wrists | live | 4.7 (23.6) [62] | 5.8 (22.1) [62] | 4.6 [62] | 5.8 [62] | 37 / 25 |
| wrists | side | 5.1 (19.5) [62] | 3.2 (13.5) [62] | 5.2 [62] | 3.2 [62] | 19 / 43 |
| wrists | front | 14.5 (52.3) [62] | 5.2 (22.0) [62] | 8.2 [62] | 3.0 [62] | 15 / 47 |
| wrists | any | 7.5 (31.4) [186] | 4.9 (19.4) [186] | 6.1 [186] | 4.0 [186] | 71 / 115 |
| hips | live | 3.9 (9.0) [62] | 4.2 (9.3) [62] | 3.9 [62] | 4.2 [62] | 36 / 26 |
| hips | side | 4.2 (7.9) [62] | 2.5 (5.4) [62] | 4.3 [62] | 2.6 [62] | 14 / 48 |
| hips | front | 11.1 (21.0) [62] | 5.2 (13.8) [62] | 6.2 [62] | 2.9 [62] | 8 / 54 |
| hips | any | 5.5 (16.6) [186] | 4.0 (8.6) [186] | 4.6 [186] | 3.2 [186] | 58 / 128 |
| knees | live | 5.3 (12.6) [62] | 4.8 (11.6) [62] | 5.3 [62] | 4.8 [62] | 25 / 37 |
| knees | side | 5.4 (12.3) [62] | 3.3 (6.9) [62] | 5.4 [62] | 3.4 [62] | 17 / 45 |
| knees | front | 14.5 (36.8) [62] | 7.1 (20.2) [62] | 8.2 [62] | 3.9 [62] | 10 / 52 |
| knees | any | 7.1 (25.7) [186] | 4.5 (13.4) [186] | 6.1 [186] | 3.6 [186] | 52 / 134 |
| ankles | live | 5.7 (27.3) [62] | 4.3 (23.9) [62] | 5.6 [62] | 4.2 [62] | 22 / 40 |
| ankles | side | 6.3 (26.5) [62] | 3.6 (9.8) [62] | 6.4 [62] | 3.6 [62] | 12 / 50 |
| ankles | front | 15.9 (68.3) [62] | 5.7 (29.9) [62] | 9.2 [62] | 3.2 [62] | 7 / 55 |
| ankles | any | 9.8 (40.5) [186] | 4.3 (21.2) [186] | 7.4 [186] | 3.7 [186] | 41 / 145 |
| toes | live | 5.7 (33.0) [62] | 6.0 (31.4) [62] | 5.6 [62] | 6.0 [62] | 31 / 31 |
| toes | side | 6.5 (30.0) [62] | 5.4 (11.2) [62] | 6.6 [62] | 5.6 [62] | 22 / 40 |
| toes | front | 16.7 (87.1) [62] | 8.9 (34.4) [62] | 9.9 [62] | 5.1 [62] | 12 / 50 |
| toes | any | 9.9 (45.3) [186] | 6.5 (27.7) [186] | 7.8 [186] | 5.5 [186] | 65 / 121 |
| arms (sho+elb+wri) | live | 4.3 (15.0) [186] | 5.2 (15.6) [186] | 4.2 [186] | 5.2 [186] | 109 / 77 |
| arms (sho+elb+wri) | side | 4.8 (13.9) [186] | 2.6 (7.8) [186] | 4.9 [186] | 2.6 [186] | 43 / 143 |
| arms (sho+elb+wri) | front | 13.3 (42.5) [186] | 5.3 (18.0) [186] | 7.6 [186] | 3.0 [186] | 34 / 152 |
| arms (sho+elb+wri) | any | 6.6 (25.5) [558] | 4.3 (13.7) [558] | 5.6 [558] | 3.6 [558] | 186 / 372 |
| legs/feet (knee+ank+toe) | live | 5.4 (27.1) [186] | 5.0 (25.0) [186] | 5.4 [186] | 5.0 [186] | 78 / 108 |
| legs/feet (knee+ank+toe) | side | 6.1 (24.0) [186] | 3.7 (9.7) [186] | 6.1 [186] | 3.7 [186] | 51 / 135 |
| legs/feet (knee+ank+toe) | front | 15.7 (68.0) [186] | 7.1 (26.6) [186] | 8.8 [186] | 4.0 [186] | 29 / 157 |
| legs/feet (knee+ank+toe) | any | 8.4 (35.1) [558] | 5.2 (21.1) [558] | 7.0 [558] | 4.2 [558] | 158 / 400 |

### Ours projected into each view vs the model's 2D there (all moments with that view, no triangulation involved)

| group | live | side | front |
|---|---|---|---|
| head_neck | 2.4 (9.8) [62] px / 2.4 % | 3.4 (4.9) [62] px / 3.5 % | 4.8 (7.7) [62] px / 2.7 % |
| shoulders | 4.8 (10.6) [62] px / 4.8 % | 2.7 (5.0) [62] px / 2.8 % | 5.4 (11.0) [62] px / 3.0 % |
| elbows | 4.9 (16.2) [62] px / 4.9 % | 2.4 (8.3) [62] px / 2.4 % | 5.2 (21.1) [62] px / 3.0 % |
| wrists | 5.8 (22.1) [62] px / 5.8 % | 3.2 (13.5) [62] px / 3.2 % | 5.2 (22.0) [62] px / 3.0 % |
| hips | 4.2 (9.3) [62] px / 4.2 % | 2.5 (5.4) [62] px / 2.6 % | 5.2 (13.8) [62] px / 2.9 % |
| knees | 4.8 (11.6) [62] px / 4.8 % | 3.3 (6.9) [62] px / 3.4 % | 7.1 (20.2) [62] px / 3.9 % |
| ankles | 4.3 (23.9) [62] px / 4.2 % | 3.6 (9.8) [62] px / 3.6 % | 5.7 (29.9) [62] px / 3.2 % |
| toes | 6.0 (31.4) [62] px / 6.0 % | 5.4 (11.2) [62] px / 5.6 % | 8.9 (34.4) [62] px / 5.1 % |
| arms (sho+elb+wri) | 5.2 (15.6) [186] px / 5.2 % | 2.6 (7.8) [186] px / 2.6 % | 5.3 (18.0) [186] px / 3.0 % |
| legs/feet (knee+ank+toe) | 5.0 (25.0) [186] px / 5.0 % | 3.7 (9.7) [186] px / 3.7 % | 7.1 (26.6) [186] px / 4.0 % |

## 6. Hip: height and position on the pitch

| moment | phase | hip z ours m | hip z tri m | dz cm | xy offset cm |
|---|---|---|---|---|---|
| -30 | upright | 0.65 | 0.66 | +1 | 4 |
| -28 | upright | 0.65 | 0.66 | +1 | 4 |
| -26 | upright | 0.65 | 0.66 | +1 | 4 |
| -24 | upright | 0.65 | 0.65 | +0 | 5 |
| -22 | upright | 0.64 | 0.64 | -0 | 6 |
| -20 | upright | 0.65 | 0.64 | -1 | 6 |
| -18 | upright | 0.69 | 0.68 | -2 | 6 |
| -16 | upright | 0.75 | 0.73 | -2 | 5 |
| -14 | airborne_inverted | 0.82 | 0.79 | -3 | 5 |
| -12 | airborne_inverted | 0.89 | 0.87 | -2 | 3 |
| -10 | airborne_inverted | 0.95 | 0.92 | -2 | 3 |
| -8 | airborne_inverted | 0.99 | 0.95 | -4 | 4 |
| -6 | airborne_inverted | 1.02 | 0.98 | -4 | 5 |
| -4 | airborne_inverted | 1.02 | 1.01 | -1 | 4 |
| -2 | airborne_inverted | 1.03 | 0.98 | -5 | 4 |
| +0 | airborne_inverted | 1.05 | 1.02 | -3 | 2 |
| +2 | airborne_inverted | 1.05 | 1.01 | -4 | 2 |
| +4 | airborne_inverted | 1.03 | 0.96 | -7 | 5 |
| +6 | airborne_inverted | 0.98 | 0.89 | -9 | 4 |
| +8 | airborne_inverted | 0.91 | 0.83 | -7 | 5 |
| +10 | airborne_inverted | 0.84 | 0.76 | -8 | 4 |
| +12 | airborne_inverted | 0.77 | 0.78 | +1 | 2 |
| +14 | airborne_inverted | 0.69 | 0.69 | -1 | 1 |
| +16 | airborne_inverted | 0.61 | 0.62 | +2 | 2 |
| +18 | airborne_inverted | 0.52 | 0.52 | +0 | 3 |
| +20 | airborne_inverted | 0.42 | 0.41 | -1 | 1 |
| +22 | ground | 0.31 | 0.33 | +3 | 3 |
| +24 | ground | 0.19 | 0.23 | +4 | 4 |
| +26 | ground | 0.12 | 0.14 | +2 | 5 |
| +28 | ground | 0.09 | 0.12 | +2 | 4 |
| +30 | ground | 0.11 | 0.08 | -2 | 6 |

Over 31 moments: hip height |dz| median 2 cm (signed median -1); horizontal offset median 4 cm, p90 6 cm. Max hip height: ours 1.05 m, tri 1.02 m.

## 7. Kicking foot speed (right ankle / right toe), m/s

Speed from consecutive moments 2 frames apart (1/30 s), assigned to the midpoint. Position noise of 3-5 cm per moment gives roughly 1.5-2.5 m/s of noise per interval, so single-interval peaks are optimistic; look at the curves figure.

| joint | body | peak within +-6 frames of contact (m/s, at offset) | peak anywhere (m/s, at offset) | intervals |
|---|---|---|---|---|
| right_ankle | ours | 9.9 @ -1 | 9.9 @ -1 | 30 |
| right_ankle | tri | 22.3 @ -5 | 23.0 @ -7 | 30 |
| right_toe | ours | 14.0 @ -1 | 14.0 @ -1 | 30 |
| right_toe | tri | 31.9 @ -5 | 31.9 @ -5 | 30 |

## 8. Bone-length constancy over the moments

std across moments in cm (% of the mean); mean cm. Ours was fitted with shared bone lengths (experiments/first_kick/sequence/fit.py), so its constancy is partly by construction; the triangulated body has no bone prior at all.

| bone | ours std cm (rel %) | tri std cm (rel %) | ours mean cm | tri mean cm |
|---|---|---|---|---|
| upper_arm | 1.1 (4.2%) | 2.3 (8.4%) | 26.9 | 27.7 |
| forearm | 1.0 (4.0%) | 4.1 (15.9%) | 24.9 | 25.6 |
| thigh | 0.9 (2.3%) | 3.0 (7.4%) | 39.3 | 40.9 |
| shank | 1.4 (4.0%) | 4.5 (11.4%) | 35.2 | 39.5 |
| foot | 1.2 (5.8%) | 2.3 (11.8%) | 20.0 | 19.6 |
| shoulder_width | 5.5 (17.9%) | 2.9 (9.0%) | 30.9 | 32.9 |
| hip_width | 0.8 (5.4%) | 1.4 (9.3%) | 14.9 | 15.6 |
| head-neck | 0.5 (3.3%) | 1.1 (8.6%) | 14.3 | 13.4 |
| spine (neck-hip mid) | 0.4 (0.7%) | 3.2 (5.7%) | 60.1 | 55.5 |

## 9. Per-moment overview

| moment | phase | views | median joint 3D diff cm | median resid px | dropped | flips (legs/arms) |
|---|---|---|---|---|---|---|
| -30 | upright | live+side+front | 3.9 | 1.6 | - | -/- |
| -28 | upright | live+side+front | 3.9 | 1.5 | - | -/- |
| -26 | upright | live+side+front | 4.8 | 1.4 | - | -/- |
| -24 | upright | live+side+front | 5.0 | 1.3 | - | -/- |
| -22 | upright | live+side+front | 4.9 | 1.9 | - | -/- |
| -20 | upright | live+side+front | 3.8 | 1.7 | - | -/- |
| -18 | upright | live+side+front | 3.6 | 1.7 | 1 | -/- |
| -16 | upright | live+side+front | 3.0 | 1.7 | - | -/- |
| -14 | airborne_inverted | live+side+front | 3.3 | 1.7 | - | -/- |
| -12 | airborne_inverted | live+side+front | 4.2 | 1.9 | - | -/- |
| -10 | airborne_inverted | live+side+front | 4.8 | 1.9 | - | -/- |
| -8 | airborne_inverted | live+side+front | 4.9 | 1.5 | - | -/- |
| -6 | airborne_inverted | live+side+front | 5.9 | 1.7 | 2 | -/- |
| -4 | airborne_inverted | live+side+front | 7.5 | 1.8 | 2 | -/- |
| -2 | airborne_inverted | live+side+front | 6.6 | 1.9 | - | -/- |
| +0 | airborne_inverted | live+side+front | 5.3 | 2.3 | - | -/- |
| +2 | airborne_inverted | live+side+front | 7.7 | 2.3 | 4 | side/- |
| +4 | airborne_inverted | live+side+front | 6.4 | 1.5 | 2 | side/- |
| +6 | airborne_inverted | live+side+front | 7.0 | 3.0 | 2 | -/- |
| +8 | airborne_inverted | live+side+front | 7.5 | 2.4 | 1 | -/- |
| +10 | airborne_inverted | live+side+front | 7.7 | 3.5 | 3 | -/- |
| +12 | airborne_inverted | live+side+front | 5.3 | 2.3 | - | -/- |
| +14 | airborne_inverted | live+side+front | 3.7 | 2.4 | 6 | -/- |
| +16 | airborne_inverted | live+side+front | 5.7 | 1.8 | - | -/- |
| +18 | airborne_inverted | live+side+front | 5.9 | 3.4 | 2 | -/- |
| +20 | airborne_inverted | live+side+front | 7.7 | 3.3 | 11 | -/live |
| +22 | ground | live+side+front | 7.2 | 3.1 | - | -/- |
| +24 | ground | live+side+front | 6.6 | 2.7 | 1 | -/- |
| +26 | ground | live+side+front | 7.2 | 2.6 | - | -/- |
| +28 | ground | live+side+front | 8.9 | 2.8 | - | front/front |
| +30 | ground | live+side+front | 10.7 | 3.3 | 4 | live/- |

## 10. Can the kicking-foot speed be trusted?

A foot position is marked suspect if a view was dropped, or any view's 2D is further than 6% of his height from the triangulated point. Raw peaks in section 7 include suspect positions.

| joint | suspect offsets | peak over clean intervals tri / ours m/s | clean intervals | mean speed -10 to 0 (straight-line) tri / ours m/s |
|---|---|---|---|---|
| right_ankle | -6, -4, -2, +0, +2, +6, +8, +10, +14, +30 | 8.0 / 8.3 | 17 | 8.3 / 8.2 |
| right_toe | -6, -4, -2, +0, +2, +6, +8, +10, +14, +20, +30 | 9.4 / 9.9 | 15 | 10.1 / 10.5 |

Model 2D and our body against the by-eye kicking-foot marks (experiments/first_kick/marks/bicycle/foot_dense.json; ours was fitted to these, so its column is not independent), px:

| offsets | marks | model median / max | ours median / max |
|---|---|---|---|
| -6 to -2 | 18 | 30 / 67 | 4 / 10 |
| all other marked | 34 | 6 / 30 | 3 / 12 |
