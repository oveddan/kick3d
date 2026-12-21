# SAM 3D Body (one image) against our multi-camera body

40 images compared (0 skipped). Medians, with means in brackets, split by what he is doing. Assumptions used: units m, axis convention opencv+t (reprojection check scores: {'opencv+t': 0.0, 'flipyz+t': 151.9, 'opencv': 8602.3, 'flipyz': 13426.7}).

## 1. Where the joints land in the picture
- mean joint distance: all 3.84 px (mean 5.945, n=40); upright 3.84 px (mean 4.591, n=24); airborne inverted 5.305 px (mean 14.925, n=6); ground 2.96 px (mean 3.807, n=10)
- same, as a share of his height: all 4.04 % of his height (mean 5.931, n=40); upright 4.06 % of his height (mean 4.643, n=24); airborne inverted 5.28 % of his height (mean 14.772, n=6); ground 2.865 % of his height (mean 3.716, n=10)

## 2. The pose itself (turned into world axes with our camera, centred on the hips)
- mean joint error: all 12.21 cm (mean 15.806, n=40); upright 10.7 cm (mean 12.85, n=24); airborne inverted 22.9 cm (mean 32.025, n=6); ground 12.72 cm (mean 13.167, n=10)
- after the best single scale factor: all 12.13 cm (mean 15.327, n=40); upright 10.785 cm (mean 12.955, n=24); airborne inverted 22.565 cm (mean 28.585, n=6); ground 12.38 cm (mean 13.064, n=10)
- after full alignment (PA-MPJPE): all 10.04 cm (mean 11.897, n=40); upright 8.465 cm (mean 11.111, n=24); airborne inverted 12.625 cm (mean 16.342, n=6); ground 10.5 cm (mean 11.118, n=10)

## 3. Size
- Overall height, model / ours: median 0.966. Median bone ratios (model / ours): upper_arm 0.973, forearm 0.98, thigh 1.042, shank 1.069, foot 0.933, shoulder_width 1.073, hip_width 1.025

## 4. Placement (the model's own camera translation and focal, put through our camera)
- error along the line of sight (absolute): all 2.045 m (mean 2.527, n=40); upright 1.555 m (mean 2.012, n=24); airborne inverted 4.405 m (mean 3.548, n=6); ground 3.27 m (mean 3.149, n=10)
- error across it: all 0.03 m (mean 0.041, n=40); upright 0.03 m (mean 0.034, n=24); airborne inverted 0.06 m (mean 0.095, n=6); ground 0.015 m (mean 0.025, n=10)
- Hip height error: median 0.335 m.

## 5. Left and right
- Frames where the model's legs are swapped relative to ours: all 2/40, upright 0/24, airborne inverted 2/6, ground 0/10
- Arms: all 6/40, upright 6/24, airborne inverted 0/6, ground 0/10

## 6. Numbers a user would care about
- Kicking-foot speed near contact, live view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Kicking-foot speed near contact, side view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Hip height over time: see the per-frame table in summary.json (d_hip_height_model_m against d_hip_height_ours_m); median absolute error 0.335 m.

## Reading this
Our body is itself an estimate (sd values in scene/kick.json, a few cm to ~30 cm), so these are distances to a reference, not to the truth. Pose numbers use OUR camera rotation to orient the model's skeleton, after a small tilt that points the model's axis at the middle of the crop (no roll is assumed). Placement assumes pixel size matches, i.e. range = model range x our focal / model focal.
