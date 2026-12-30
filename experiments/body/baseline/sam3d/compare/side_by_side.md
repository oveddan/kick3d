# SAM 3D Body: runs side by side

Each cell is the median over the images of that phase (counts for images and swaps). Same 40 frames, different way of sending them.

| run | folder | zoom | full frame | images answered | skipped | units | axis convention |
|---|---|---|---|---|---|---|---|
| native | experiments/body/baseline/sam3d/out | 1 | no | 40 | 0 | m | opencv+t |
| zoom4 | experiments/body/baseline/sam3d/out_zoom4 | 4 | no | 40 | 0 | m | opencv+t |
| full | experiments/body/baseline/sam3d/out_full | 1 | yes | 40 | 0 | m | opencv+t |

## all

| metric | native | zoom4 | full |
|---|---|---|---|
| images | 40 | 40 | 40 |
| 2D error, % of height (median) | 4.04 | 3.89 | 4.03 |
| 2D error, px (median) | 3.84 | 3.85 | 3.84 |
| 3D joint error, cm (median) | 12.21 | 12.07 | 13.105 |
| 3D joint error after full alignment, cm (median) | 10.04 | 10.405 | 10.18 |
| depth error |along|, m (median) | 2.045 | 1.89 | 2.665 |
| across-line error, m (median) | 0.03 | 0.03 | 0.03 |
| height ratio model/ours (median) | 0.966 | 0.97 | 0.956 |
| legs swapped | 2/40 | 2/40 | 0/40 |
| arms swapped | 6/40 | 6/40 | 8/40 |

## upright

| metric | native | zoom4 | full |
|---|---|---|---|
| images | 24 | 24 | 24 |
| 2D error, % of height (median) | 4.06 | 3.99 | 4.055 |
| 2D error, px (median) | 3.84 | 3.935 | 3.84 |
| 3D joint error, cm (median) | 10.7 | 10.55 | 10.75 |
| 3D joint error after full alignment, cm (median) | 8.465 | 8.245 | 8.45 |
| depth error |along|, m (median) | 1.555 | 1.35 | 2.305 |
| across-line error, m (median) | 0.03 | 0.03 | 0.03 |
| height ratio model/ours (median) | 0.986 | 0.992 | 0.972 |
| legs swapped | 0/24 | 0/24 | 0/24 |
| arms swapped | 6/24 | 6/24 | 6/24 |

## airborne inverted

| metric | native | zoom4 | full |
|---|---|---|---|
| images | 6 | 6 | 6 |
| 2D error, % of height (median) | 5.28 | 4.48 | 5.55 |
| 2D error, px (median) | 5.305 | 4.49 | 5.575 |
| 3D joint error, cm (median) | 22.9 | 24.19 | 24.945 |
| 3D joint error after full alignment, cm (median) | 12.625 | 15.185 | 14.185 |
| depth error |along|, m (median) | 4.405 | 3.02 | 4.935 |
| across-line error, m (median) | 0.06 | 0.05 | 0.06 |
| height ratio model/ours (median) | 0.871 | 0.883 | 0.889 |
| legs swapped | 2/6 | 2/6 | 0/6 |
| arms swapped | 0/6 | 0/6 | 2/6 |

## ground

| metric | native | zoom4 | full |
|---|---|---|---|
| images | 10 | 10 | 10 |
| 2D error, % of height (median) | 2.865 | 3 | 2.94 |
| 2D error, px (median) | 2.96 | 3.095 | 3.025 |
| 3D joint error, cm (median) | 12.72 | 12.1 | 13.32 |
| 3D joint error after full alignment, cm (median) | 10.5 | 10.12 | 10.585 |
| depth error |along|, m (median) | 3.27 | 3.085 | 3.4 |
| across-line error, m (median) | 0.015 | 0.02 | 0.02 |
| height ratio model/ours (median) | 0.931 | 0.931 | 0.923 |
| legs swapped | 0/10 | 0/10 | 0/10 |
| arms swapped | 0/10 | 0/10 | 0/10 |

Reference = our multi-camera body (itself an estimate). See each run's own summary.md for the full breakdown.
