# SAM 3D Body (one image) against our multi-camera body

40 images compared (0 skipped). Medians, with means in brackets, split by what he is doing. Assumptions used: units m, axis convention opencv+t (reprojection check scores: {'opencv+t': 0.0, 'flipyz+t': 155.3, 'opencv': 17290.5, 'flipyz': 25782.4}).

## 1. Where the joints land in the picture
- mean joint distance: all 3.84 px (mean 6.418, n=40); upright 3.84 px (mean 4.6, n=24); airborne inverted 5.575 px (mean 17.978, n=6); ground 3.025 px (mean 3.845, n=10)
- same, as a share of his height: all 4.03 % of his height (mean 6.402, n=40); upright 4.055 % of his height (mean 4.652, n=24); airborne inverted 5.55 % of his height (mean 17.813, n=6); ground 2.94 % of his height (mean 3.755, n=10)

## 2. The pose itself (turned into world axes with our camera, centred on the hips)
- mean joint error: all 13.105 cm (mean 16.083, n=40); upright 10.75 cm (mean 12.98, n=24); airborne inverted 24.945 cm (mean 32.57, n=6); ground 13.32 cm (mean 13.637, n=10)
- after the best single scale factor: all 12.495 cm (mean 15.779, n=40); upright 10.77 cm (mean 13.106, n=24); airborne inverted 24.625 cm (mean 30.252, n=6); ground 12.945 cm (mean 13.511, n=10)
- after full alignment (PA-MPJPE): all 10.18 cm (mean 11.9, n=40); upright 8.45 cm (mean 11.23, n=24); airborne inverted 14.185 cm (mean 15.907, n=6); ground 10.585 cm (mean 11.103, n=10)

## 3. Size
- Overall height, model / ours: median 0.956. Median bone ratios (model / ours): upper_arm 0.958, forearm 0.97, thigh 1.037, shank 1.056, foot 0.926, shoulder_width 1.068, hip_width 1.01

## 4. Placement (the model's own camera translation and focal, put through our camera)
- error along the line of sight (absolute): all 2.665 m (mean 2.897, n=40); upright 2.305 m (mean 2.236, n=24); airborne inverted 4.935 m (mean 4.178, n=6); ground 3.4 m (mean 3.716, n=10)
- error across it: all 0.03 m (mean 0.044, n=40); upright 0.03 m (mean 0.033, n=24); airborne inverted 0.06 m (mean 0.115, n=6); ground 0.02 m (mean 0.029, n=10)
- Hip height error: median 0.438 m.

## 5. Left and right
- Frames where the model's legs are swapped relative to ours: all 0/40, upright 0/24, airborne inverted 0/6, ground 0/10
- Arms: all 8/40, upright 6/24, airborne inverted 2/6, ground 0/10

## 6. Numbers a user would care about
- Kicking-foot speed near contact, live view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Kicking-foot speed near contact, side view: needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this
- Hip height over time: see the per-frame table in summary.json (d_hip_height_model_m against d_hip_height_ours_m); median absolute error 0.438 m.

## Reading this
Our body is itself an estimate (sd values in scene/kick.json, a few cm to ~30 cm), so these are distances to a reference, not to the truth. Pose numbers use OUR camera rotation to orient the model's skeleton, after a small tilt that points the model's axis at the middle of the crop (no roll is assumed). Placement assumes pixel size matches, i.e. range = model range x our focal / model focal.
