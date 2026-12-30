# The ball's centre: middle of the mask, or a circle on its edge (2026-12-24)

**Not worth turning on. The circle changes no verdict on any of the seven clips. It works on made-up covers (half-hidden ball: 5 cm off becomes 1 cm), but in the real masks used at contact the ball is almost never half hidden: 1 of 21. The default stays `centroid`.**

`pipeline/live/run.py ... --ball-centre centroid|circle`. With `centroid` the answers are the same as before: identical on all seven clips with each of the three finders.

## Which checks fail today
| Clip | Verdict | Fails |
|---|---|---|
| Lamine Yamal | good | none |
| Serie A | rough | ankle to ball: 10 cm, should be 12 to 42 |
| Pulisic | rough | miss at contact (one view 11.3 cm, limit 8); speed not steady (3.2 of 18.6 m/s) |
| Ronaldo | rough | miss at contact (12.4 and 12.2 cm); ankle to ball 48 cm; no launch speed |
| Bellingham | good | none |
| Vinícius | refused | no 3D foot |
| De Bruyne | rough | ankle to ball: 56 cm |

So "ankle to ball" is the most common (3 of 4 rough clips), and "only 2 views" no longer fails on any. The views disagreeing does matter: on Pulisic and Ronaldo. In last night's older full runs (5 rough) it was ankle to ball 3, too few views 3, miss 2.

## How `circle` works
1. A first pass with the centroids places the ball. Its distance from each camera gives the radius it must have there.
2. A circle within 12% of that radius is laid on the outer edge of the mask. Edge that looks towards the foot does not count.
3. The centroid stays if the mask is longer than 1.25 balls (blur), under 35% of the circle is seen, the fit is loose, the mask spills over the circle, or the ball is under 8 px across. A box from our detector has no edge, so it always keeps its middle.

Each view in the event gets `centre`: what the ball at contact used, how many positions are circles, and why the others are not.

## Made-up covers
22 clean open balls from the real runs, 12 to 64 px across (median 14), part cut away. cm from the true centre: median (9 in 10 within). The limits were set here, then frozen before any real clip was scored, and not changed since.

| Covered | Straight cut: centroid | circle option | Boot shape: centroid | circle option | Mask leaks onto the boot: centroid | circle option |
|---|---|---|---|---|---|---|
| 0% | 0.0 | 0.4 (1.1) | 0.0 | 0.4 (1.0) | 2.0 (3.0) | 2.0 (3.0) |
| 10% | 1.0 (1.2) | 0.6 (1.1) | 1.0 (1.2) | 0.5 (1.2) | 0.9 (1.7) | 0.7 (1.3) |
| 20% | 2.0 (2.1) | 0.5 (1.4) | 2.0 (2.2) | 0.5 (2.0) | 1.1 (1.4) | 0.6 (1.4) |
| 30% | 3.0 (3.3) | 0.6 (1.3) | 3.0 (3.2) | 0.6 (1.6) | 1.9 (2.4) | 0.9 (1.6) |
| 40% | 3.9 (4.3) | 0.7 (2.6) | 4.0 (4.7) | 0.8 (1.6) | 2.7 (3.4) | 0.6 (1.7) |
| 50% | 5.0 (5.3) | 1.0 (2.9) | 5.0 (5.3) | 0.9 (3.4) | 3.7 (4.3) | 0.8 (1.6) |
| 60% | 6.0 (6.6) | 1.1 (2.1) | 6.1 (6.5) | 1.0 (5.8) | 4.7 (5.4) | 1.1 (4.9) |
| 70% | 7.1 (7.6) | 1.5 (7.4) | 7.1 (7.7) | 1.8 (7.3) | 5.5 (6.5) | 1.2 (6.0) |

- At the median ball, 1 cm is 0.7 px. `synthetic` prints the pixels.
- If the expected radius is 12% too small, a half-covered ball comes out 2.0 cm off instead of 0.9. A wrong size does bias the centre, but less than the cover does.
- Smeared balls: where the circle is used, it stays within 0.6 cm of the middle in 9 of 10.

## Control: open round balls in the real runs, circle against centroid
| Clip | Balls (circle used) | Median | Worst |
|---|---|---|---|
| Lamine Yamal | 3 (2) | 0.6 cm | 0.7 cm |
| Serie A | 9 (9) | 0.1 | 1.9 |
| Pulisic | 4 (3) | 0.0 | 0.2 |
| Ronaldo | 2 (2) | 0.0 | 0.0 |
| Bellingham | 3 (3) | 0.0 | 0.9 |
| Vinícius | none | | |
| De Bruyne | 1 (1) | 1.1 | 1.1 |

## The seven clips, same masks
SAM 3's stored answers replayed for both. Miss: each view, then the middle one, cm. Radius: fitted / expected, px, for the views at contact that got a circle. Path: how far the ball at contact and the separately placed flight points lie from the fitted flight, cm (root mean square).

| Clip | Centre | Verdict | Views | Miss | Ankle to ball | Radius | Speed, shown | Path | Fails |
|---|---|---|---|---|---|---|---|---|---|
| Lamine Yamal | centroid | good | 3 of 5 | 2.6, 5.0, 2.7: **2.7** | 33 cm | | 24.5, yes | 16.8 | none |
| | circle | good | 3 of 5 | 2.7, 4.9, 2.8: **2.8** | 34 | 6.6/6.9, 8.0/9.0, 7.9/8.2 | 24.4, yes | 16.8 | none |
| Serie A | centroid | rough | 3 of 4 | 0.3, 3.4, 1.7: **1.7** | 10 | | 17.9, no | 8.4 | ankle to ball |
| | circle | rough | 3 of 4 | 1.7, 1.3, 1.1: **1.3** | 11 | 6.2/6.0, 7.8/7.6 | 17.8, no | 8.2 | ankle to ball |
| Pulisic | centroid | rough | 3 of 3 | 1.4, 11.3, 3.0: **3.0** | 25 | | 18.6, no | 12.3 | miss, speed |
| | circle | rough | 3 of 3 | 3.5, 9.9, 5.2: **5.2** | 26 | 14.9/15.6, 9.0/8.5, 38.4/36.1 | 19.1, no | 8.4 | miss, speed |
| Ronaldo | centroid | rough | 5 of 5 | 4.9, 6.4, 2.0, 12.4, 12.2: **6.4** | 48 | | none | none | miss, ankle to ball |
| | circle | rough | 5 of 5 | 3.5, 8.5, 1.5, 14.8, 12.0: **8.5** | 47 | 10.0/9.0, 26.5/23.9, 23.0/22.8, 12.4/11.8 | none | none | miss, ankle to ball |
| Bellingham | centroid | good | 3 of 4 | 6.4, 5.0, 0.2: **5.0** | 33 | | 16.4, yes | 10.2 | none |
| | circle | good | 3 of 4 | 6.4, 5.0, 0.2: **5.0** | 33 | all three too long, none used | 16.3, yes | 10.1 | none |
| Vinícius | both | refused | - | - | - | - | - | - | no 3D foot |
| De Bruyne | centroid | rough | 4 of 4 | 1.6, 2.3, 3.9, 4.2: **3.1** | 56 | | 32.3, no | 24.9 | ankle to ball |
| | circle | rough | 4 of 4 | 2.2, 3.0, 3.7, 4.1: **3.3** | 56 | 7.9/8.1, 8.0/7.4 | 32.3, no | 24.8 | ankle to ball |

The ball at contact moves by 0 to 3 cm. The middle miss gets better on Serie A, clearly worse on Pulisic and Ronaldo, and hardly changes on the rest.

## Against something better than agreement
Pulisic with hand-checked cameras, against the ball's separate colour track, the only independent reference we have:

| | At contact | In flight, middle | In flight, worst |
|---|---|---|---|
| centroid | 10.3 cm | 4.2 cm | 11.6 cm |
| circle | 11.4 | 5.8 | 23.2 |

One clip, and the track is itself an estimate. It gives no sign that the circle is more accurate.

## Why it does not help
Seen by eye on the 21 masks used at contact (`pipeline/live/out/ball-centre/contact.jpg`):
- **One ball is clearly behind the boot: Ronaldo shot 8.** The circle looks right there and moves the centre 2.2 cm. That view's miss still goes from 12.4 to 14.8 cm. So its error is not the centre; the camera or the timing is more likely. Not checked.
- **The worse masks are not covered balls but wrong ones.** De Bruyne shot 9 and Ronaldo shot 0 are ball and boot in one mask (3.3 and 1.9 balls in area). De Bruyne shot 8 looks like a boot and Bellingham shot 7 like a smear against the crowd, yet both count as views that agree.
- **De Bruyne's contact frame looks early.** In shot 4 the kicking foot has not reached the ball. That would explain 56 cm from ankle to ball.
- The biggest moves (up to 4.5 cm) are in flight, behind other players, where one position hardly changes the speed.

## Two cautions
- **Timing.** At these speeds a clock error of 1.2 ms or less covers the whole change on Serie A, the one clip that improved. So the circle gets no credit for it. On Pulisic a time shift does not explain the bad view: 10.8 of its 11.3 cm remain.
- **Agreement is not accuracy.** All the misses above are only views agreeing. The colour track is the only outside check.

## Limits
- 22 balls in the made-up test, from the same clips. The limits saw those balls, not the clips' results.
- Balls are 10 to 20 px across in most views, so 1 cm is under a pixel.
- Reading the pictures was done by an AI, not by a person.
- `circle` adds 0.0 to 2.1 s to the ball step (Bellingham most).
- No live run was made: the table does not justify one. No Roboflow call was made for any of this.

## What would help more (not built)
1. Refuse a contact mask much bigger than a ball, or split ball from boot. At least 2 of the 21 are ball and boot together.
2. Check the contact frame against the ball: De Bruyne first.
3. Let each view's clock move a little to fit the ball (already in `ball.md`), and look at Ronaldo shots 8 and 9, 12 cm off with either centre.

Again: `pipeline/live/ball_centre_check.py` (`synthetic`, `blurred`, `control`, `clips`, `truth`, `sheet`).
