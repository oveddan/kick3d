# SAM 3D Body 2D joints + our cameras -> 3D (two views, live + side)

Cells show median (p90) [n] unless noted. n counts joint-moments (or residuals: two per joint-moment). 'ours' = scene/kick.json via common.load_reference, which is NOT ground truth, least of all for arms. The two cameras are only about 30 degrees apart at the hips (median over moments; range 29-31), so depth along their shared direction is weak.

## 0. Person picking and moments used

**native**: -110, -99, -89, -78, -68, -57, -47, -36, -26, -15, -5, +16, +27, +37, +48, +58, +69, +79, +90  (19 of 20 triangulated). Skipped: +6 (picked person is not him in live; core 2D distance to ours live 51.5% / side 5.3% of height; people in crop live 3 / side 4).
**zoom4**: -110, -99, -89, -78, -68, -57, -47, -36, -26, -15, -5, +16, +27, +37, +48, +58, +69, +79, +90  (19 of 20 triangulated). Skipped: +6 (picked person is not him in live; core 2D distance to ours live 54.3% / side 5.1% of height; people in crop live 3 / side 4).

Flag rule: mean distance of the picked person's 2D joints (head, neck, hips, knees, ankles, toes; arms excluded because ours is short there) to ours, above 25% of his projected height, in either view. Per-moment values are in the table in section 5.

## 1-2. Run: native

### (a) Reprojection residual of the triangulated point, px (both views pooled)
| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 0.2 (0.7) [48] | 0.4 (1.5) [8] | 0.3 (0.7) [20] | 0.3 (0.7) [76] |
| shoulders | 0.5 (1.0) [48] | 0.4 (0.9) [8] | 0.5 (1.3) [20] | 0.5 (1.2) [76] |
| elbows | 0.5 (1.3) [48] | 0.9 (3.7) [8] | 0.5 (1.2) [20] | 0.5 (1.5) [76] |
| wrists | 0.4 (3.5) [48] | 1.2 (4.0) [8] | 0.4 (0.7) [20] | 0.4 (3.0) [76] |
| hips | 0.2 (0.7) [48] | 1.8 (2.0) [8] | 0.2 (0.8) [20] | 0.2 (1.2) [76] |
| knees | 0.5 (0.9) [48] | 1.3 (8.7) [8] | 0.7 (1.4) [20] | 0.5 (1.7) [76] |
| ankles | 0.4 (1.5) [48] | 1.1 (5.2) [8] | 0.9 (2.0) [20] | 0.5 (1.8) [76] |
| toes | 0.2 (1.4) [48] | 2.3 (3.7) [8] | 0.9 (2.5) [20] | 0.4 (2.7) [76] |
| arms (sho+elb+wri) | 0.5 (1.5) [144] | 0.8 (3.7) [24] | 0.4 (1.2) [60] | 0.5 (1.6) [228] |
| legs/feet (knee+ank+toe) | 0.4 (1.1) [144] | 1.7 (5.2) [24] | 0.8 (2.0) [60] | 0.5 (2.1) [228] |

### (b) 3D distance to our reference body, cm
| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 5.7 (10.5) [24] | 12.5 (16.9) [4] | 13.0 (22.1) [10] | 7.0 (16.5) [38] |
| shoulders | 8.4 (16.0) [24] | 9.9 (12.1) [4] | 10.7 (21.9) [10] | 8.4 (19.2) [38] |
| elbows | 10.1 (20.4) [24] | 11.2 (20.1) [4] | 11.2 (34.4) [10] | 10.8 (23.5) [38] |
| wrists | 10.9 (25.1) [24] | 17.4 (23.7) [4] | 10.9 (30.2) [10] | 11.2 (26.3) [38] |
| hips | 6.3 (11.9) [24] | 7.0 (11.3) [4] | 3.1 (8.7) [10] | 6.0 (12.1) [38] |
| knees | 7.0 (10.3) [24] | 8.2 (20.7) [4] | 5.4 (10.8) [10] | 6.8 (10.6) [38] |
| ankles | 7.1 (9.8) [24] | 8.4 (66.0) [4] | 7.2 (13.1) [10] | 7.1 (11.4) [38] |
| toes | 6.8 (21.4) [24] | 10.4 (80.7) [4] | 6.5 (20.8) [10] | 7.8 (21.8) [38] |
| arms (sho+elb+wri) | 8.8 (22.8) [72] | 11.6 (23.6) [12] | 11.2 (27.2) [30] | 10.2 (23.9) [114] |
| legs/feet (knee+ank+toe) | 7.1 (10.5) [72] | 9.6 (83.5) [12] | 5.6 (14.2) [30] | 6.9 (15.0) [114] |

Split of that error (absolute value along the cameras' shared viewing direction / magnitude across it), median cm:

| group | along (all phases) | across (all phases) | along upright | along airborne | along ground |
|---|---|---|---|---|---|
| head_neck | 5.9 [38] | 2.6 [38] | 4.4 [24] | 12.3 [4] | 13.0 [10] |
| shoulders | 6.2 [38] | 3.9 [38] | 5.5 [24] | 8.9 [4] | 7.5 [10] |
| elbows | 8.0 [38] | 4.1 [38] | 4.8 [24] | 10.8 [4] | 11.1 [10] |
| wrists | 9.7 [38] | 4.1 [38] | 7.9 [24] | 10.7 [4] | 10.8 [10] |
| hips | 3.8 [38] | 3.9 [38] | 4.1 [24] | 5.8 [4] | 1.4 [10] |
| knees | 5.3 [38] | 3.9 [38] | 5.6 [24] | 4.9 [4] | 4.3 [10] |
| ankles | 6.0 [38] | 2.8 [38] | 6.2 [24] | 6.1 [4] | 5.6 [10] |
| toes | 5.8 [38] | 3.9 [38] | 6.4 [24] | 7.0 [4] | 5.3 [10] |
| arms (sho+elb+wri) | 7.8 [114] | 4.0 [114] | 5.8 [72] | 10.6 [12] | 10.1 [30] |
| legs/feet (knee+ank+toe) | 5.5 [114] | 3.5 [114] | 5.9 [72] | 5.3 [12] | 5.2 [30] |

Single-view agreement for reference: median pixel distance between the model's own 2D joints and ours' projection (the two views averaged):

| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 2.2 [24] | 3.2 [4] | 3.9 [10] | 2.6 [38] |
| shoulders | 3.9 [24] | 3.6 [4] | 3.8 [10] | 3.9 [38] |
| elbows | 4.9 [24] | 3.7 [4] | 3.0 [10] | 4.0 [38] |
| wrists | 3.8 [24] | 4.6 [4] | 2.7 [10] | 3.7 [38] |
| hips | 3.3 [24] | 3.7 [4] | 2.4 [10] | 3.1 [38] |
| knees | 3.0 [24] | 5.5 [4] | 3.0 [10] | 3.3 [38] |
| ankles | 2.5 [24] | 4.4 [4] | 2.3 [10] | 2.6 [38] |
| toes | 3.0 [24] | 7.4 [4] | 3.2 [10] | 3.2 [38] |
| arms (sho+elb+wri) | 4.0 [72] | 3.9 [12] | 2.9 [30] | 3.8 [114] |
| legs/feet (knee+ank+toe) | 2.9 [72] | 5.7 [12] | 2.7 [30] | 3.0 [114] |

### (c) Bone-length constancy over the 19 moments (native)
std across moments, cm (and as % of the mean length); mean length cm. Ours was fitted with SHARED bone lengths (left=right, soft prior sigma 3 cm, see experiments/first_kick/sequence/fit.py), so its constancy is partly by construction; the triangulated body has no bone prior at all.

| bone | ours std cm (rel %) | tri std cm (rel %) | ours mean cm | tri mean cm |
|---|---|---|---|---|
| upper_arm | 1.3 (4.9%) | 2.3 (8.5%) | 27.2 | 27.1 |
| forearm | 1.4 (5.9%) | 4.0 (15.8%) | 24.5 | 25.1 |
| thigh | 0.6 (1.4%) | 2.4 (5.9%) | 39.1 | 40.7 |
| shank | 3.4 (9.9%) | 4.5 (11.2%) | 34.4 | 39.8 |
| foot | 1.6 (8.1%) | 1.8 (10.2%) | 20.0 | 17.6 |
| shoulder_width | 5.9 (20.3%) | 4.1 (11.6%) | 29.3 | 35.1 |
| hip_width | 1.5 (9.8%) | 3.8 (22.9%) | 14.9 | 16.4 |
| spine (neck-hip mid) | 0.4 (0.7%) | 4.1 (7.4%) | 60.3 | 55.3 |
| head-neck | 0.7 (4.7%) | 0.8 (5.6%) | 14.8 | 14.3 |

### (d) Hip midpoint: height and position on the pitch (native)

| moment | phase | hip z ours m | hip z tri m | dz cm | horizontal xy offset cm | along cm | across cm |
|---|---|---|---|---|---|---|---|
| -110 | upright | 0.78 | 0.82 | +5 | 4 | -1 | 6 |
| -99 | upright | 0.78 | 0.83 | +5 | 3 | -2 | 5 |
| -89 | upright | 0.72 | 0.74 | +2 | 5 | -2 | 5 |
| -78 | upright | 0.74 | 0.76 | +2 | 3 | -2 | 2 |
| -68 | upright | 0.68 | 0.69 | +1 | 5 | -5 | 1 |
| -57 | upright | 0.65 | 0.69 | +4 | 8 | -8 | 2 |
| -47 | upright | 0.69 | 0.73 | +4 | 10 | -11 | 3 |
| -36 | upright | 0.68 | 0.69 | +1 | 2 | -2 | 0 |
| -26 | upright | 0.65 | 0.66 | +1 | 2 | -1 | 2 |
| -15 | upright | 0.79 | 0.78 | -0 | 5 | -4 | 2 |
| -5 | airborne_inverted | 1.02 | 0.99 | -3 | 8 | -7 | 5 |
| +16 | airborne_inverted | 0.61 | 0.65 | +4 | 6 | -6 | 4 |
| +27 | ground | 0.10 | 0.15 | +5 | 10 | -10 | 5 |
| +37 | ground | 0.15 | 0.14 | -1 | 1 | +1 | 1 |
| +48 | ground | 0.14 | 0.14 | -1 | 1 | +0 | 1 |
| +58 | ground | 0.17 | 0.18 | +1 | 4 | -1 | 4 |
| +69 | ground | 0.33 | 0.34 | +1 | 2 | -1 | 2 |
| +79 | upright | 0.44 | 0.49 | +4 | 4 | -4 | 4 |
| +90 | upright | 0.63 | 0.63 | -0 | 9 | +8 | 4 |

Hip height |dz| median 2 cm (signed median +1); horizontal offset median 4 cm; along 2 / across 3 cm (medians of absolute values).

## 1-2. Run: zoom4

### (a) Reprojection residual of the triangulated point, px (both views pooled)
| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 0.3 (0.7) [48] | 0.2 (1.4) [8] | 0.3 (0.6) [20] | 0.3 (0.7) [76] |
| shoulders | 0.5 (1.2) [48] | 0.2 (0.8) [8] | 0.5 (1.8) [20] | 0.4 (1.3) [76] |
| elbows | 0.6 (1.2) [48] | 0.7 (1.8) [8] | 0.5 (1.2) [20] | 0.6 (1.5) [76] |
| wrists | 0.5 (2.6) [48] | 1.1 (6.5) [8] | 0.2 (0.8) [20] | 0.4 (2.5) [76] |
| hips | 0.2 (0.6) [48] | 1.2 (1.8) [8] | 0.1 (0.7) [20] | 0.3 (0.8) [76] |
| knees | 0.5 (1.0) [48] | 0.8 (8.8) [8] | 0.6 (1.9) [20] | 0.5 (1.7) [76] |
| ankles | 0.5 (1.5) [48] | 1.0 (4.4) [8] | 1.0 (1.9) [20] | 0.6 (1.8) [76] |
| toes | 0.4 (1.4) [48] | 1.6 (3.5) [8] | 0.8 (2.1) [20] | 0.5 (2.4) [76] |
| arms (sho+elb+wri) | 0.5 (1.4) [144] | 0.7 (1.8) [24] | 0.4 (1.8) [60] | 0.5 (1.7) [228] |
| legs/feet (knee+ank+toe) | 0.4 (1.4) [144] | 1.2 (4.5) [24] | 0.8 (2.0) [60] | 0.5 (1.9) [228] |

### (b) 3D distance to our reference body, cm
| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 6.3 (11.0) [24] | 12.0 (15.8) [4] | 13.3 (22.6) [10] | 7.5 (15.9) [38] |
| shoulders | 8.0 (15.7) [24] | 8.7 (14.1) [4] | 10.4 (22.0) [10] | 8.0 (18.8) [38] |
| elbows | 10.6 (20.0) [24] | 14.4 (24.2) [4] | 10.4 (34.8) [10] | 10.6 (24.4) [38] |
| wrists | 9.5 (25.0) [24] | 8.7 (17.8) [4] | 12.1 (30.7) [10] | 10.0 (26.5) [38] |
| hips | 5.7 (12.4) [24] | 6.9 (10.9) [4] | 3.6 (8.9) [10] | 5.5 (12.5) [38] |
| knees | 7.3 (10.8) [24] | 8.1 (20.5) [4] | 5.5 (9.4) [10] | 6.7 (11.1) [38] |
| ankles | 7.2 (9.7) [24] | 10.8 (66.7) [4] | 7.5 (12.7) [10] | 7.4 (12.1) [38] |
| toes | 6.4 (21.4) [24] | 11.3 (82.2) [4] | 7.0 (19.6) [10] | 7.2 (23.6) [38] |
| arms (sho+elb+wri) | 8.5 (22.0) [72] | 9.1 (21.3) [12] | 12.1 (27.8) [30] | 8.9 (23.6) [114] |
| legs/feet (knee+ank+toe) | 7.2 (11.1) [72] | 9.1 (83.2) [12] | 6.4 (12.9) [30] | 7.2 (15.6) [114] |

Split of that error (absolute value along the cameras' shared viewing direction / magnitude across it), median cm:

| group | along (all phases) | across (all phases) | along upright | along airborne | along ground |
|---|---|---|---|---|---|
| head_neck | 6.2 [38] | 2.7 [38] | 4.3 [24] | 11.5 [4] | 13.2 [10] |
| shoulders | 5.9 [38] | 4.2 [38] | 5.6 [24] | 8.1 [4] | 7.3 [10] |
| elbows | 7.8 [38] | 4.4 [38] | 5.1 [24] | 14.3 [4] | 10.2 [10] |
| wrists | 8.2 [38] | 3.7 [38] | 7.5 [24] | 7.6 [4] | 11.9 [10] |
| hips | 3.8 [38] | 3.7 [38] | 3.9 [24] | 5.8 [4] | 1.7 [10] |
| knees | 5.1 [38] | 3.9 [38] | 5.9 [24] | 4.8 [4] | 4.8 [10] |
| ankles | 6.4 [38] | 3.0 [38] | 6.2 [24] | 10.0 [4] | 7.1 [10] |
| toes | 6.4 [38] | 3.5 [38] | 5.6 [24] | 7.8 [4] | 5.8 [10] |
| arms (sho+elb+wri) | 7.3 [114] | 4.2 [114] | 5.9 [72] | 8.6 [12] | 10.2 [30] |
| legs/feet (knee+ank+toe) | 6.1 [114] | 3.5 [114] | 6.1 [72] | 7.1 [12] | 5.5 [30] |

Single-view agreement for reference: median pixel distance between the model's own 2D joints and ours' projection (the two views averaged):

| group | upright | airborne inverted | ground | all |
|---|---|---|---|---|
| head_neck | 2.5 [24] | 3.3 [4] | 4.0 [10] | 2.9 [38] |
| shoulders | 4.0 [24] | 3.3 [4] | 3.7 [10] | 4.0 [38] |
| elbows | 4.8 [24] | 3.5 [4] | 3.0 [10] | 3.9 [38] |
| wrists | 3.8 [24] | 4.1 [4] | 3.3 [10] | 3.7 [38] |
| hips | 3.0 [24] | 3.2 [4] | 2.6 [10] | 2.8 [38] |
| knees | 3.0 [24] | 5.4 [4] | 2.8 [10] | 3.2 [38] |
| ankles | 2.8 [24] | 3.9 [4] | 2.3 [10] | 2.6 [38] |
| toes | 3.0 [24] | 6.6 [4] | 2.7 [10] | 3.0 [38] |
| arms (sho+elb+wri) | 4.1 [72] | 3.5 [12] | 3.0 [30] | 3.8 [114] |
| legs/feet (knee+ank+toe) | 2.9 [72] | 4.9 [12] | 2.5 [30] | 3.0 [114] |

### (c) Bone-length constancy over the 19 moments (zoom4)
std across moments, cm (and as % of the mean length); mean length cm. Ours was fitted with SHARED bone lengths (left=right, soft prior sigma 3 cm, see experiments/first_kick/sequence/fit.py), so its constancy is partly by construction; the triangulated body has no bone prior at all.

| bone | ours std cm (rel %) | tri std cm (rel %) | ours mean cm | tri mean cm |
|---|---|---|---|---|
| upper_arm | 1.3 (4.9%) | 2.4 (9.1%) | 27.2 | 27.0 |
| forearm | 1.4 (5.9%) | 5.8 (22.6%) | 24.5 | 25.5 |
| thigh | 0.6 (1.4%) | 2.3 (5.6%) | 39.1 | 40.7 |
| shank | 3.4 (9.9%) | 4.8 (12.0%) | 34.4 | 39.7 |
| foot | 1.6 (8.1%) | 1.7 (9.9%) | 20.0 | 17.5 |
| shoulder_width | 5.9 (20.3%) | 4.3 (12.2%) | 29.3 | 35.1 |
| hip_width | 1.5 (9.8%) | 3.7 (22.8%) | 14.9 | 16.4 |
| spine (neck-hip mid) | 0.4 (0.7%) | 4.2 (7.5%) | 60.3 | 55.3 |
| head-neck | 0.7 (4.7%) | 0.9 (6.2%) | 14.8 | 14.3 |

### (d) Hip midpoint: height and position on the pitch (zoom4)

| moment | phase | hip z ours m | hip z tri m | dz cm | horizontal xy offset cm | along cm | across cm |
|---|---|---|---|---|---|---|---|
| -110 | upright | 0.78 | 0.82 | +4 | 4 | -1 | 6 |
| -99 | upright | 0.78 | 0.83 | +5 | 2 | -2 | 5 |
| -89 | upright | 0.72 | 0.73 | +1 | 4 | -2 | 4 |
| -78 | upright | 0.74 | 0.75 | +1 | 3 | -1 | 3 |
| -68 | upright | 0.68 | 0.68 | +0 | 5 | -5 | 2 |
| -57 | upright | 0.65 | 0.69 | +3 | 8 | -8 | 2 |
| -47 | upright | 0.69 | 0.73 | +4 | 12 | -12 | 3 |
| -36 | upright | 0.68 | 0.68 | +0 | 2 | -2 | 0 |
| -26 | upright | 0.65 | 0.66 | +1 | 2 | -2 | 2 |
| -15 | upright | 0.79 | 0.78 | -1 | 5 | -5 | 2 |
| -5 | airborne_inverted | 1.02 | 0.99 | -3 | 8 | -7 | 6 |
| +16 | airborne_inverted | 0.61 | 0.64 | +3 | 6 | -6 | 2 |
| +27 | ground | 0.10 | 0.14 | +4 | 10 | -10 | 5 |
| +37 | ground | 0.15 | 0.13 | -2 | 2 | +2 | 2 |
| +48 | ground | 0.14 | 0.13 | -1 | 1 | +0 | 1 |
| +58 | ground | 0.17 | 0.18 | +1 | 5 | -1 | 4 |
| +69 | ground | 0.33 | 0.34 | +1 | 2 | -2 | 2 |
| +79 | upright | 0.44 | 0.48 | +4 | 4 | -4 | 4 |
| +90 | upright | 0.63 | 0.62 | -1 | 9 | +8 | 4 |

Hip height |dz| median 1 cm (signed median +1); horizontal offset median 4 cm; along 2 / across 3 cm (medians of absolute values).

## 3. Left/right

**native**:
- -110 (upright): legs: TIE between straight/swapped by reprojection (margin 0.7 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight)
- -99 (upright): legs: TIE between straight/swapped by reprojection (margin 0.2 px summed); kept the model's labels (the pure lowest-residual rule would have picked swapped)
- -89 (upright): legs: TIE between straight/swapped by reprojection (margin 0.8 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight)
- -36 (upright): legs: TIE between straight/swapped by reprojection (margin 1.2 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight) | arms: relabelled to match ours (3D mean 21.4 vs 32.2 cm)
- +79 (upright): arms: relabelled to match ours (3D mean 13.1 vs 41.1 cm)
- +90 (upright): arms: relabelled to match ours (3D mean 17.0 vs 47.3 cm)
- totals: 0 moments with a chain swapped between the views; 3 moments with a chain relabelled against ours.
- residual margin between the straight and swapped options (px, summed over the chain): median 42, min 0.

**zoom4**:
- -110 (upright): legs: TIE between straight/swapped by reprojection (margin 0.9 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight)
- -99 (upright): legs: TIE between straight/swapped by reprojection (margin 0.1 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight)
- -89 (upright): legs: TIE between straight/swapped by reprojection (margin 0.6 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight)
- -36 (upright): legs: TIE between straight/swapped by reprojection (margin 0.8 px summed); kept the model's labels (the pure lowest-residual rule would have picked straight) | arms: relabelled to match ours (3D mean 21.2 vs 32.1 cm)
- +79 (upright): arms: relabelled to match ours (3D mean 12.5 vs 42.6 cm)
- +90 (upright): arms: relabelled to match ours (3D mean 18.3 vs 46.6 cm)
- totals: 0 moments with a chain swapped between the views; 3 moments with a chain relabelled against ours.
- residual margin between the straight and swapped options (px, summed over the chain): median 43, min 0.

## 4. Independent check: by-eye marks (experiments/first_kick/marks/bicycle/*_dense.json)

Both bodies projected through that view's own solved camera at the moment's time; error = pixels to the mark (and % of his projected height). Marks are matched to a moment when the view's real_offset is within 0.6 frame of the moment. Several mark files holding the same (view, frame, joint) are averaged. 'tri closer' counts marks where the triangulated body is nearer the mark than ours. The 'in-view' rows use marks in the same two views the model saw (live, side) so are NOT independent of the model's picture, and ours was built from hand marks of this kind, so they are likely to favour ours; they are listed because they are the only place wrists/elbows are covered.

### other views (front, low, goal)

| group | n marks (views) | moments | ours px median [mean] | tri native px | tri zoom4 px | tri closer than ours (native / zoom4) | model's own 2D (native) px vs ours on same marks |
|---|---|---|---|---|---|---|---|
| head_neck | 1 (goal:1) | 1 | 3.8 [3.8] | 4.2 [4.2] (n=1, ours on those 3.8) | 3.8 [3.8] (n=1, ours on those 3.8) | 0/1 ; 1/1 | - |
| hips | 2 (goal:2) | 1 | 7.9 [7.9] | 11.5 [11.5] (n=2, ours on those 7.9) | 11.4 [11.4] (n=2, ours on those 7.9) | 0/2 ; 0/2 | - |
| knees | 6 (front:6) | 4 | 5.3 [5.9] | 14.2 [20.1] (n=5, ours on those 6.3) | 14.3 [19.4] (n=5, ours on those 6.3) | 0/5 ; 0/5 | - |
| ankles | 9 (front:6, goal:2, low:1) | 5 | 5.7 [5.8] | 19.9 [30.4] (n=7, ours on those 5.7) | 19.7 [29.8] (n=7, ours on those 5.7) | 1/7 ; 2/7 | - |
| toes | 7 (front:6, low:1) | 4 | 6.4 [6.1] | 15.3 [40.8] (n=5, ours on those 6.4) | 14.3 [40.7] (n=5, ours on those 6.4) | 1/5 ; 1/5 | - |
| legs/feet (knee+ank+toe) | 22 (front:18, goal:2, low:2) | 5 | 5.9 [5.9] | 15.3 [30.5] (n=17, ours on those 5.9) | 14.3 [29.9] (n=17, ours on those 5.9) | 2/17 ; 3/17 | - |

### in-view (live, side)

| group | n marks (views) | moments | ours px median [mean] | tri native px | tri zoom4 px | tri closer than ours (native / zoom4) | model's own 2D (native) px vs ours on same marks |
|---|---|---|---|---|---|---|---|
| head_neck | 4 (live:2, side:2) | 1 | 3.0 [2.9] | 2.1 [1.8] (n=4, ours on those 3.0) | 2.1 [2.0] (n=4, ours on those 3.0) | 4/4 ; 4/4 | 2.0 vs 3.0 (n=4) |
| shoulders | 4 (live:2, side:2) | 1 | 3.2 [3.2] | 3.6 [4.2] (n=4, ours on those 3.2) | 3.3 [4.1] (n=4, ours on those 3.2) | 2/4 ; 2/4 | 3.6 vs 3.2 (n=4) |
| elbows | 4 (live:2, side:2) | 1 | 1.8 [2.2] | 3.6 [3.5] (n=4, ours on those 1.8) | 3.6 [3.3] (n=4, ours on those 1.8) | 1/4 ; 1/4 | 3.7 vs 1.8 (n=4) |
| wrists | 4 (live:2, side:2) | 1 | 0.9 [1.1] | 2.1 [2.0] (n=4, ours on those 0.9) | 1.7 [1.7] (n=4, ours on those 0.9) | 1/4 ; 1/4 | 2.1 vs 0.9 (n=4) |
| hips | 4 (live:2, side:2) | 1 | 6.5 [5.8] | 9.1 [8.8] (n=4, ours on those 6.5) | 8.8 [8.5] (n=4, ours on those 6.5) | 0/4 ; 0/4 | 9.1 vs 6.5 (n=4) |
| knees | 30 (live:15, side:15) | 9 | 2.3 [2.6] | 4.5 [4.9] (n=28, ours on those 2.2) | 4.2 [5.0] (n=28, ours on those 2.2) | 6/28 ; 3/28 | 4.3 vs 2.2 (n=28) |
| ankles | 31 (live:16, side:15) | 9 | 1.6 [2.2] | 2.6 [4.6] (n=29, ours on those 1.5) | 2.8 [4.7] (n=29, ours on those 1.5) | 6/29 ; 4/29 | 2.5 vs 1.5 (n=29) |
| toes | 28 (live:15, side:13) | 9 | 1.4 [2.1] | 3.4 [6.2] (n=27, ours on those 1.4) | 2.9 [6.0] (n=27, ours on those 1.4) | 7/27 ; 8/27 | 2.8 vs 1.4 (n=27) |
| arms (sho+elb+wri) | 12 (live:6, side:6) | 1 | 1.9 [2.1] | 2.8 [3.3] (n=12, ours on those 1.9) | 2.6 [3.0] (n=12, ours on those 1.9) | 4/12 ; 4/12 | 3.0 vs 1.9 (n=12) |
| legs/feet (knee+ank+toe) | 89 (live:46, side:43) | 9 | 1.9 [2.3] | 2.9 [5.2] (n=84, ours on those 1.8) | 3.1 [5.2] (n=84, ours on those 1.8) | 19/84 ; 15/84 | 3.1 vs 1.8 (n=84) |

Arms: arm marks (elbow/wrist/shoulder) that fall on a moment: live -99 other_elb, live -99 other_sho, live -99 other_wri, live -99 reach_elb, live -99 reach_sho, live -99 reach_wri, side -99 other_elb, side -99 other_sho, side -99 other_wri, side -99 reach_elb, side -99 reach_sho, side -99 reach_wri. That is 12 marks, all in live/side (the model's own views) and none in front/low/goal; arms are NOT independently covered, and a handful of marks cannot settle which arm is better.

## 5. Per-moment overview (native run)

| moment | phase | core 2D dist to ours % height live / side | skip | median joint 3D err cm | median resid px | swaps between views | relabelled vs ours |
|---|---|---|---|---|---|---|---|
| -110 | upright | 3.6 / 3.3 | - | 6.5 | 0.3 | - | - |
| -99 | upright | 3.3 / 3.0 | - | 6.0 | 0.3 | - | - |
| -89 | upright | 3.2 / 2.8 | - | 4.9 | 0.6 | - | - |
| -78 | upright | 2.4 / 2.5 | - | 5.3 | 0.4 | - | - |
| -68 | upright | 3.4 / 2.4 | - | 6.6 | 0.5 | - | - |
| -57 | upright | 2.5 / 3.2 | - | 8.5 | 0.3 | - | - |
| -47 | upright | 2.2 / 3.0 | - | 10.7 | 0.2 | - | - |
| -36 | upright | 2.4 / 2.9 | - | 6.5 | 0.5 | - | arms |
| -26 | upright | 2.4 / 3.9 | - | 9.0 | 0.4 | - | - |
| -15 | upright | 2.4 / 3.8 | - | 8.4 | 0.4 | - | - |
| -5 | airborne_inverted | 16.1 / 5.9 | - | 10.1 | 0.5 | - | - |
| +6 | airborne_inverted | 51.5 / 5.3 | picked person is not him in live | - | - | - | - |
| +16 | airborne_inverted | 5.2 / 3.1 | - | 9.1 | 1.5 | - | - |
| +27 | ground | 4.8 / 5.0 | - | 13.4 | 0.9 | - | - |
| +37 | ground | 3.4 / 2.1 | - | 9.3 | 0.4 | - | - |
| +48 | ground | 2.9 / 2.3 | - | 9.3 | 0.4 | - | - |
| +58 | ground | 3.0 / 2.9 | - | 5.8 | 0.6 | - | - |
| +69 | ground | 3.3 / 2.5 | - | 6.3 | 0.3 | - | - |
| +79 | upright | 4.6 / 3.2 | - | 9.0 | 0.2 | - | arms |
| +90 | upright | 6.4 / 4.4 | - | 12.4 | 0.3 | - | arms |

## 6. Zoom effect (per-joint 3D error to ours, all joints, moments used in both runs)
| moment | median err native cm | median err zoom4 cm | median native-vs-zoom4 triangulated difference cm |
|---|---|---|---|
| -110 | 6.5 | 6.1 | 0.9 |
| -99 | 6.0 | 5.5 | 0.8 |
| -89 | 4.9 | 4.9 | 0.8 |
| -78 | 5.3 | 5.5 | 0.9 |
| -68 | 6.6 | 6.6 | 0.8 |
| -57 | 8.5 | 8.4 | 1.0 |
| -47 | 10.7 | 11.6 | 1.0 |
| -36 | 6.5 | 6.9 | 0.7 |
| -26 | 9.0 | 8.9 | 0.8 |
| -15 | 8.4 | 8.5 | 0.8 |
| -5 | 10.1 | 10.2 | 0.8 |
| +16 | 9.1 | 8.7 | 2.6 |
| +27 | 13.4 | 12.0 | 1.2 |
| +37 | 9.3 | 9.5 | 1.0 |
| +48 | 9.3 | 8.3 | 0.9 |
| +58 | 5.8 | 5.8 | 0.7 |
| +69 | 6.3 | 5.9 | 0.8 |
| +79 | 9.0 | 8.8 | 1.1 |
| +90 | 12.4 | 13.8 | 1.1 |

Over 19 moments: native median 8.5 cm, zoom4 median 8.4 cm.
