# Outline check: bodies against the player's SAM 3 outline

93 pictures (31 moments x live, side, front). Regenerate: `uv run -q --with matplotlib --with scipy --with opencv-python-headless python experiments/checks/outline/outline_check.py`.

## Read this first

- **The outline is not independent of the automatic body.** All 93 SAM 3D Body calls were sent this outline as `mask_url`, so its mesh and 2D joints, and the triangulated and fitted bodies built from them, were told the shape they are scored against. This favours the automatic bodies. The outline is independent of the hand marks' joint positions, except that *which person* was picked used the hand body's projected hip (the shape did not).
- These are the same three cameras the automatic bodies were triangulated from, not held-out views.
- The check sees only the picture plane. Depth errors along the line of sight, left/right label swaps and twisted limbs that stay inside the shape are invisible.
- **Inside is not right.** A forearm in front of the trunk is inside wherever it is put (counts below).
- The outline itself is wrong in places (below).

## Mesh projection

93/93 meshes present. Turned 180 degrees about x and projected with `focal_length` about the crop centre, they land on the model's own 2D joints (median distance from a joint to the nearest mesh vertex: 0.25 px; the model's 3D joints reproject to its 2D joints within 0.022 px for the worst single joint of any picture). Mesh IoU with the outline: median 0.775.

## Overall (IoU and coverage: medians. inside: mean share of bone centre line inside the outline grown by 2 px)

Coverage is the share of the outline within 3 px of the body's drawn figure.

| body | IoU | coverage | upper arm | forearm | thigh | shank | foot | torso | head |
|---|---|---|---|---|---|---|---|---|---|
| SAM 3D Body 2D joints | 0.741 | 0.979 | 0.995 (0.1 cm) | 0.969 (0.2 cm) | 0.985 (0.3 cm) | 0.931 (1.0 cm) | 0.760 (3.3 cm) | 1.000 (0.0 cm) | 1.000 (0.0 cm) |
| hand-marked | 0.701 | 0.965 | 0.989 (0.1 cm) | 0.900 (0.7 cm) | 1.000 (0.0 cm) | 0.948 (1.0 cm) | 0.774 (4.0 cm) | 1.000 (0.0 cm) | 1.000 (0.0 cm) |
| triangulated | 0.691 | 0.966 | 0.997 (0.0 cm) | 0.963 (0.3 cm) | 0.997 (0.0 cm) | 0.916 (1.3 cm) | 0.722 (3.9 cm) | 1.000 (0.0 cm) | 1.000 (0.0 cm) |
| fitted | 0.699 | 0.973 | 0.997 (0.1 cm) | 0.962 (0.3 cm) | 0.998 (0.0 cm) | 0.924 (1.4 cm) | 0.715 (3.5 cm) | 1.000 (0.0 cm) | 1.000 (0.0 cm) |
| SAM 3D Body mesh | 0.775 | 0.986 | - | - | - | - | - | - | - |

In brackets: mean distance of the limb's far joint outside the outline grown by 2 px. 2 px is about 2.5 cm here (1.4 to 2.7 by picture), so every `cm outside` in this file starts that far out from the outline itself. Samples: 186 per limb group (torso, head: 93).
IoU depends on the chosen radii and the skeletons have no hair or clothing; compare bodies, not the absolute value.

## Paired, same picture: fitted automatic minus hand-marked

95% intervals: bootstrap over blocks of 5 consecutive moments (neighbouring frames are not independent; with only 7 blocks the intervals are rough; the outline favouring the automatic body is not in them). Fewer than 5 blocks: no interval (too few). Win counts need a difference above 0.02 (inside) or 0.5 cm. cm is distance outside the outline grown by 2 px.

### All 93 pictures

| limbs | n | hand inside | fit inside | difference [95%] | fit better / hand better / tie | end joint cm, fit minus hand [95%] |
|---|---|---|---|---|---|---|
| arms | 93 | 0.945 | 0.979 | +0.035 [+0.004, +0.069] | 33 / 7 / 53 | -0.3 [-0.5, -0.1] |
| upper arm | 93 | 0.989 | 0.997 | +0.007 [-0.001, +0.018] | 6 / 4 / 83 | -0.1 [-0.1, -0.0] |
| forearm | 93 | 0.900 | 0.962 | +0.062 [+0.006, +0.124] | 33 / 8 / 52 | -0.5 [-0.9, -0.2] |
| legs | 93 | 0.974 | 0.961 | -0.013 [-0.024, -0.004] | 10 / 16 / 67 | +0.2 [+0.1, +0.3] |
| thigh | 93 | 1.000 | 0.998 | -0.002 [-0.006, +0.000] | 0 / 2 / 91 | +0.0 [+0.0, +0.1] |
| shank | 93 | 0.948 | 0.924 | -0.025 [-0.046, -0.006] | 11 / 22 / 60 | +0.4 [+0.2, +0.7] |
| feet | 93 | 0.774 | 0.715 | -0.059 [-0.105, -0.024] | 22 / 41 / 30 | -0.5 [-1.4, +0.2] |
| torso | 93 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0 / 0 / 93 | +0.0 [+0.0, +0.0] |
| head | 93 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0 / 0 / 93 | +0.0 [+0.0, +0.0] |

### Without the 13 doubtful outlines

| limbs | n | hand inside | fit inside | difference [95%] | fit better / hand better / tie | end joint cm, fit minus hand [95%] |
|---|---|---|---|---|---|---|
| arms | 80 | 0.952 | 0.984 | +0.033 [-0.000, +0.069] | 27 / 5 / 48 | -0.3 [-0.5, -0.1] |
| upper arm | 80 | 0.990 | 0.998 | +0.008 [+0.000, +0.020] | 5 / 2 / 73 | -0.1 [-0.1, -0.0] |
| forearm | 80 | 0.914 | 0.971 | +0.057 [-0.002, +0.126] | 26 / 6 / 48 | -0.4 [-0.9, -0.1] |
| legs | 80 | 0.981 | 0.963 | -0.018 [-0.035, -0.005] | 6 / 15 / 59 | +0.3 [+0.1, +0.6] |
| thigh | 80 | 1.000 | 0.998 | -0.002 [-0.008, +0.000] | 0 / 2 / 78 | +0.0 [+0.0, +0.1] |
| shank | 80 | 0.962 | 0.929 | -0.033 [-0.064, -0.009] | 6 / 20 / 54 | +0.6 [+0.2, +1.1] |
| feet | 80 | 0.798 | 0.728 | -0.070 [-0.122, -0.027] | 16 / 39 / 25 | -0.1 [-1.3, +1.0] |
| torso | 80 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0 / 0 / 80 | +0.0 [+0.0, +0.0] |
| head | 80 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0 / 0 / 80 | +0.0 [+0.0, +0.0] |

## Paired, split by camera and phase (all pictures; inside, fit minus hand [95%])

Upright is only 8 consecutive moments, airborne inverted 18 and ground 5: under 5 blocks each, so no interval is given.

| subset | n | arms | forearm | legs | feet |
|---|---|---|---|---|---|
| live | 31 | +0.035 [+0.006, +0.071] | +0.057 [+0.007, +0.127] | -0.032 [-0.065, -0.006] | -0.076 [-0.147, -0.014] |
| side | 31 | +0.032 [+0.009, +0.057] | +0.064 [+0.016, +0.113] | -0.008 [-0.021, +0.000] | -0.041 [-0.101, +0.009] |
| front | 31 | +0.037 [-0.015, +0.086] | +0.066 [-0.032, +0.158] | -0.000 [-0.014, +0.018] | -0.059 [-0.153, +0.027] |
| upright | 24 | +0.075 [too few] | +0.144 [too few] | +0.000 [too few] | -0.029 [too few] |
| airborne inverted | 54 | +0.006 [too few] | +0.013 [too few] | -0.021 [too few] | -0.099 [too few] |
| ground | 15 | +0.071 [too few] | +0.107 [too few] | -0.007 [too few] | +0.041 [too few] |

## Arms by camera and phase (mean inside, hand / fit)

| camera / phase | n pictures | upper arm | forearm | wrist cm outside (grown outline) | foot |
|---|---|---|---|---|---|
| all/upright | 24 | 0.99 / 1.00 | 0.84 / 0.99 | 1.1 / 0.2 | 0.98 / 0.95 |
| all/airborne inverted | 54 | 0.99 / 0.99 | 0.94 / 0.95 | 0.7 / 0.4 | 0.72 / 0.62 |
| all/ground | 15 | 0.96 / 1.00 | 0.86 / 0.97 | 0.3 / 0.1 | 0.65 / 0.69 |
| live/all | 31 | 0.98 / 0.99 | 0.92 / 0.98 | 0.7 / 0.2 | 0.63 / 0.56 |
| live/upright | 8 | 1.00 / 1.00 | 0.84 / 0.98 | 1.0 / 0.5 | 0.98 / 0.90 |
| live/airborne inverted | 18 | 0.99 / 0.99 | 0.94 / 0.97 | 0.8 / 0.1 | 0.52 / 0.45 |
| live/ground | 5 | 0.91 / 1.00 | 0.97 / 0.98 | 0.0 / 0.1 | 0.46 / 0.38 |
| side/all | 31 | 1.00 / 1.00 | 0.94 / 1.00 | 0.4 / 0.0 | 0.89 / 0.85 |
| side/upright | 8 | 1.00 / 1.00 | 0.86 / 1.00 | 1.2 / 0.0 | 0.99 / 0.96 |
| side/airborne inverted | 18 | 1.00 / 1.00 | 1.00 / 1.00 | 0.1 / 0.0 | 0.83 / 0.76 |
| side/ground | 5 | 1.00 / 1.00 | 0.84 / 1.00 | 0.3 / 0.0 | 0.93 / 0.99 |
| front/all | 31 | 0.99 / 1.00 | 0.84 / 0.91 | 1.1 / 0.6 | 0.80 / 0.74 |
| front/upright | 8 | 0.98 / 1.00 | 0.82 / 0.98 | 1.0 / 0.1 | 0.98 / 1.00 |
| front/airborne inverted | 18 | 0.99 / 0.99 | 0.87 / 0.87 | 1.2 / 0.9 | 0.79 / 0.64 |
| front/ground | 5 | 0.98 / 0.99 | 0.77 / 0.93 | 0.7 / 0.1 | 0.55 / 0.70 |

## Sanity test: right foot at -6..-2 (inside share / toe cm outside the grown outline)

The triangulated boot is known to be badly off at -6 and -4 (84 and 101 cm from the hand body), and both automatic bodies at -4 and/or -2.

| picture | outline doubtful | toe cm from hand body: tri / fit | SAM 2D | hand | tri | fit |
|---|---|---|---|---|---|---|
| front_-006 | yes | 84 / 13 | 0.00 / 30 | 0.00 / 40 | 0.00 / 30 | 0.00 / 31 |
| live_-006 | yes | 84 / 13 | 1.00 / 0 | 0.05 / 15 | 1.00 / 0 | 0.15 / 12 |
| side_-006 |  | 84 / 13 | 0.90 / 1 | 1.00 / 0 | 0.44 / 13 | 0.83 / 3 |
| front_-004 | yes | 101 / 44 | 1.00 / 0 | 0.00 / 43 | 0.05 / 15 | 0.00 / 3 |
| live_-004 |  | 101 / 44 | 0.00 / 15 | 1.00 / 0 | 0.00 / 17 | 1.00 / 0 |
| side_-004 |  | 101 / 44 | 0.22 / 4 | 1.00 / 0 | 0.51 / 4 | 0.34 / 5 |
| front_-002 | yes | 37 / 38 | 0.07 / 0 | 0.00 / 34 | 0.15 / 0 | 0.29 / 0 |
| live_-002 |  | 37 / 38 | 0.00 / 33 | 0.39 / 0 | 0.00 / 30 | 0.00 / 31 |
| side_-002 |  | 37 / 38 | 0.56 / 8 | 1.00 / 0 | 0.00 / 11 | 0.00 / 10 |

Right foot less than half inside, out of 9 pictures: SAM 3D Body 2D joints 5, hand-marked 5, triangulated 7, fitted 7.

**Verdict: the check does not reliably catch this known error.** It flags the hand body about as often, because in the live and front views the outline often leaves out the blurred kicking leg, so the right position scores as outside. Worse, at live -6 the triangulated (and SAM 2D) right foot sits on the OTHER boot and scores 0.90-1.00 while the hand body, on the blurred leg, scores 0.05. Only the side view behaves: -6 flags triangulated (0.44, hand 1.00), -2 flags triangulated and fitted (0.00, hand 1.00), -4 flags fitted (0.34) and barely passes triangulated (0.51). (Which leg is which in these pictures was judged by eye.)

## Sensitivity: how big an error does it notice?

The hand body's far joint moved sideways in the picture by a known amount, 8 directions, both sides, all pictures. This is the easy case (no depth component).

| moved | tries | limb score drops by 0.25 or more | limb newly flagged (< 0.5 inside) |
|---|---|---|---|
| wrist 10cm | 1488 | 29% | 14% |
| wrist 20cm | 1488 | 52% | 36% |
| wrist 40cm | 1488 | 64% | 51% |
| ankle 10cm | 1488 | 20% | 5% |
| ankle 20cm | 1488 | 53% | 28% |
| ankle 40cm | 1488 | 75% | 55% |
| toe 10cm | 1488 | 26% | 8% |
| toe 20cm | 1488 | 55% | 31% |
| toe 40cm | 1488 | 67% | 60% |

## Forearms over the body in the picture

Forearms whose line lies more than half over the same body's trunk, head or thighs, where the check can say little: SAM 3D Body 2D joints 31/186, hand-marked 40/186, triangulated 34/186, fitted 34/186. This is overlap in the picture: which part is in front is not known, and overlap with the other arm or shanks is not counted.

## How good are the outlines?

By eye on all 93 (a judgement): 13 have a visible fault, live 3/31, side 1/31, front 9/31. Mostly motion-blurred boots and arms left out, worst in the front camera around the kick. No case of the defender being merged wholesale. The faults sit where the errors we care about are (blurred, fast limbs). Small edge errors were not counted.

- live_-010: one arm broken into fragments
- live_+018: includes a patch of the defender's shirt
- live_-006: blurred kicking boot and shin missing
- front_-008: part of an arm missing
- front_-006: blurred kicking boot and shin missing
- front_-004: blurred kicking boot and shin missing
- front_-002: blurred kicking boot and shin missing
- front_+020: an arm missing
- front_+022: an arm missing, boot in fragments
- front_+024: an arm missing, boot in fragments
- front_+026: blurred boot and arm missing
- front_+028: blurred boot missing
- side_+000: ball merged with the boot

## Flag list: limbs less than half inside

For looking at, not for automatic rejection (a flag can be the outline's fault; those are marked `*`).

| body | limbs flagged | pictures with a flag |
|---|---|---|
| SAM 3D Body 2D joints | 62 | 39 |
| hand-marked | 69 | 51 |
| triangulated | 65 | 43 |
| fitted | 69 | 46 |

**hand-marked**

- front_-030: right forearm 0.00
- front_-014: left forearm 0.10, left shank 0.41, left foot 0.00
- front_-008 *: right forearm 0.39
- front_-006 *: right shank 0.24, right foot 0.00
- front_-004 *: right shank 0.27, right foot 0.00
- front_-002 *: right shank 0.20, right foot 0.00
- front_+000: right foot 0.00
- front_+002: right foot 0.41
- front_+004: right foot 0.10
- front_+008: right foot 0.46
- front_+012: right forearm 0.12
- front_+020 *: right forearm 0.00
- front_+022 *: right foot 0.00
- front_+024 *: right foot 0.27
- front_+026 *: left forearm 0.22, right foot 0.00
- front_+028 *: left forearm 0.22, right foot 0.22
- front_+030: left shank 0.49, left foot 0.00
- live_-030: right forearm 0.46
- live_-028: right forearm 0.27
- live_-026: right forearm 0.41
- live_-014: left foot 0.00
- live_-012: left forearm 0.22, left foot 0.34
- live_-010 *: left foot 0.00, right forearm 0.49
- live_-006 *: right foot 0.05
- live_-002: right foot 0.39
- live_+000: left shank 0.27, left foot 0.00
- live_+002: left shank 0.20, left foot 0.00
- live_+004: left shank 0.39, left foot 0.00, right foot 0.12
- live_+006: left shank 0.20, left foot 0.00
- live_+008: left foot 0.24, right foot 0.15
- live_+010: right foot 0.32
- live_+012: right foot 0.27
- live_+014: right foot 0.15
- live_+016: left foot 0.41
- live_+018 *: left foot 0.00
- live_+020: left foot 0.32
- live_+022: left foot 0.05, right foot 0.24
- live_+024: left foot 0.12, right foot 0.00
- live_+026: right foot 0.02
- live_+028: right foot 0.27
- side_-022: right forearm 0.10
- side_-020: left forearm 0.00
- side_+002: right foot 0.49
- side_+004: right foot 0.07
- side_+006: right foot 0.27
- side_+008: right foot 0.00
- side_+010: right foot 0.34
- side_+012: right foot 0.24
- side_+014: right foot 0.24
- side_+026: right forearm 0.46
- side_+028: right forearm 0.10

**fitted**

- front_-014: left forearm 0.20, left shank 0.44, left foot 0.00
- front_-006 *: right shank 0.29, right foot 0.00
- front_-004 *: right shank 0.39, right foot 0.00
- front_-002 *: right foot 0.29
- front_+000: right foot 0.20
- front_+002: left shank 0.49, left foot 0.00
- front_+004: right forearm 0.24, right foot 0.41
- front_+006: right foot 0.17
- front_+008: left foot 0.00, right foot 0.00
- front_+012: right forearm 0.17
- front_+014: left foot 0.00
- front_+016: left foot 0.27
- front_+018: left foot 0.34
- front_+020 *: left foot 0.00, right forearm 0.00
- front_+024 *: right forearm 0.44
- front_+026 *: right foot 0.00
- front_+028 *: right foot 0.27
- front_+030: left foot 0.37
- live_-014: left foot 0.00
- live_-010 *: left foot 0.00
- live_-006 *: right foot 0.15
- live_-002: right shank 0.00, right foot 0.00
- live_+000: left shank 0.37, left foot 0.00
- live_+002: left foot 0.00
- live_+004: left shank 0.34, left foot 0.00, right foot 0.44
- live_+006: left shank 0.32, left foot 0.00
- live_+008: left foot 0.00
- live_+010: left foot 0.44
- live_+012: left foot 0.44, right foot 0.34
- live_+014: left shank 0.34, left foot 0.00, right foot 0.15
- live_+016: left foot 0.00, right foot 0.49
- live_+018 *: left foot 0.00
- live_+020: left shank 0.49, left foot 0.00, right shank 0.17, right foot 0.15
- live_+022: left foot 0.02, right foot 0.00
- live_+024: left foot 0.00, right foot 0.00
- live_+026: right foot 0.00
- live_+028: right foot 0.00
- side_-004: right foot 0.34
- side_-002: right shank 0.22, right foot 0.00
- side_+002: left foot 0.05
- side_+004: right foot 0.37
- side_+008: right foot 0.00
- side_+012: right foot 0.15
- side_+014: right foot 0.24
- side_+016: right foot 0.24
- side_+018: right foot 0.49
