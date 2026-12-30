# SAM 3D Body (one image) against our multi-camera body

40 images compared (0 skipped). Medians, with means in brackets, split by what he is doing. Assumptions used: units m, axis convention opencv+t (reprojection check scores: {'opencv+t': 0.0, 'flipyz+t': 609.6, 'opencv': 33711.9, 'flipyz': 50456.0}).

## 1. Where the joints land in the picture
- mean joint distance: all 3.85 px (mean 5.939, n=40); upright 3.935 px (mean 4.615, n=24); airborne inverted 4.49 px (mean 14.843, n=6); ground 3.095 px (mean 3.776, n=10)
- same, as a share of his height: all 3.89 % of his height (mean 5.926, n=40); upright 3.99 % of his height (mean 4.667, n=24); airborne inverted 4.48 % of his height (mean 14.692, n=6); ground 3.0 % of his height (mean 3.687, n=10)

## 2. The pose itself (turned into world axes with our camera, centred on the hips)
- mean joint error: all 12.07 cm (mean 15.836, n=40); upright 10.55 cm (mean 12.84, n=24); airborne inverted 24.19 cm (mean 32.405, n=6); ground 12.1 cm (mean 13.082, n=10)
- after the best single scale factor: all 12.025 cm (mean 15.314, n=40); upright 10.66 cm (mean 12.937, n=24); airborne inverted 23.635 cm (mean 28.703, n=6); ground 12.03 cm (mean 12.986, n=10)
- after full alignment (PA-MPJPE): all 10.405 cm (mean 12.041, n=40); upright 8.245 cm (mean 11.108, n=24); airborne inverted 15.185 cm (mean 17.612, n=6); ground 10.12 cm (mean 10.939, n=10)

## 3. Size
- Overall height, model / ours: median 0.97. Median bone ratios (model / ours): upper_arm 0.974, forearm 0.984, thigh 1.047, shank 1.071, foot 0.935, shoulder_width 1.081, hip_width 1.025

## 4. Placement (the model's own camera translation and focal, put through our camera)
- error along the line of sight (absolute): all 1.89 m (mean 2.37, n=40); upright 1.35 m (mean 1.897, n=24); airborne inverted 3.02 m (mean 3.145, n=6); ground 3.085 m (mean 3.043, n=10)
- error across it: all 0.03 m (mean 0.039, n=40); upright 0.03 m (mean 0.031, n=24); airborne inverted 0.05 m (mean 0.092, n=6); ground 0.02 m (mean 0.027, n=10)
- Hip height error: median 0.314 m.

## 5. Left and right
- Frames where the model's legs are swapped relative to ours: all 2/40, upright 0/24, airborne inverted 2/6, ground 0/10
- Arms: all 6/40, upright 6/24, airborne inverted 0/6, ground 0/10

## 6. Numbers a user would care about
- Kicking-foot speed near contact, live view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Kicking-foot speed near contact, side view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Hip height over time: see the per-frame table in summary.json (d_hip_height_model_m against d_hip_height_ours_m); median absolute error 0.314 m.

## Reading this
Our body is itself an estimate (sd values in scene/kick.json, a few cm to ~30 cm), so these are distances to a reference, not to the truth. Pose numbers use OUR camera rotation to orient the model's skeleton, after a small tilt that points the model's axis at the middle of the crop (no roll is assumed). Placement assumes pixel size matches, i.e. range = model range x our focal / model focal.
