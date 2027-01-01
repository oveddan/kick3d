# ViTPose on the hand-marked kick pictures (2026-12-23)

**Verdict.** On this one kick, ViTPose+ huge is better than stock RF-DETR. Against SAM 3D Body we cannot tell.
This rests on 36 pictures of Pulisic (69 marked ankles, 15 of them within 6 frames of contact, from 8 pictures).

From the project folder: `pipeline/workflow/.venv/bin/python pipeline/vitpose/run.py`, then `pipeline/workflow/.venv/bin/python pipeline/vitpose/score.py`.

## Downloaded (anonymous, official `usyd-community` ports, into `hf_cache/`)
| model | revision | weights |
|---|---|---|
| `usyd-community/vitpose-plus-base` | `92be54d7a29e42fad47b6e2ca01dd9e685a61e0d` | 501,627,628 bytes |
| `usyd-community/vitpose-plus-huge` | `9f36d7aec1800d23e97f10c2e74393aee92aa53f` | 3,597,730,876 bytes |

## Results: clip Pulisic. Error is % of his height. Over 10% is a clear miss
| n = joints | RF-DETR upright | RF-DETR best of upright, turned 90 | SAM 3D Body | ViTPose+ base | ViTPose+ huge |
|---|---|---|---|---|---|
| ankles, all (69): median / 90th pct | 21.1 / 73.3 | 5.2 / 66.3 | 2.4 / 17.6 | 2.4 / 60.6 | 1.5 / 45.7 |
| ankles, all (69): misses | 39 | 30 | 14 | 23 | 12 |
| ankles, near contact (15): median / misses | 44.9 / 15 | 40.2 / 13 | 4.4 / 4 | 4.8 / 6 | 2.3 / 2 |
| ankles, the rest (54): median / misses | 5.4 / 24 | 2.2 / 17 | 2.1 / 10 | 1.9 / 17 | 1.5 / 10 |
| kicking ankle, all (35): median / misses | 29.2 / 20 | 5.2 / 15 | 2.1 / 7 | 2.0 / 13 | 1.7 / 6 |
| kicking ankle, near (7): median / misses | 88.4 / 7 | 88.4 / 7 | 4.0 / 2 | 17.4 / 4 | 3.1 / 1 |
| ankles on the wrong side (of 66) | 30 | 23 | 8 | 20 | 12 |
| ankle misses left with best left/right (69) | 24 | 19 | 8 | 11 | 0 |
| knees, all (16): median / misses | 17.0 / 9 | 16.8 / 9 | 1.9 / 0 | 3.8 / 1 | 3.6 / 0 |
| knees, near (6): median / misses | 22.2 / 4 | 22.0 / 4 | 2.9 / 0 | 6.4 / 1 | 4.1 / 0 |
| wrists, all (15): median / misses | 9.0 / 7 | 7.5 / 7 | 2.6 / 0 | 3.4 / 4 | 1.8 / 1 |
| wrists, near (6): median / misses | 19.2 / 3 | 21.8 / 4 | 2.3 / 0 | 1.4 / 1 | 1.5 / 0 |

- Every ViTPose+ huge ankle miss is a left/right swap. The points are on a foot, with the wrong name.
- Huge, front view: 0 misses of 24. Live: 4 of 22. Side: 8 of 23.
- Two pictures (`live_-012`, `side_-014`) look like a left/right slip in the hand marks. Without them (65 ankles) the misses are: RF-DETR upright 37, best 30, SAM 10, base 19, huge 8.
- Huge against SAM, same ankles: median difference -0.13 points, 90% range -0.86 to 0.22.

## Turning the picture 180 degrees first (Pulisic)

| misses / n | huge upright | huge turned | base upright | base turned |
|---|---|---|---|---|
| head below hips (4 pictures), 8 ankles | 2 | 0 | 6 | 2 |
| tipped 45 degrees or more (19 pictures), 35 ankles | 8 | 5 | 17 | 12 |
| same 19 pictures, kicking ankle (18) | 4 | 3 | 9 | 6 |
| kicking ankle near contact, all 7 pictures | 1 | 2 | 4 | 4 |

It helps after contact, when he is head down. It does **not** fix the kicking leg near contact. Keeping whichever answer ViTPose is more confident in (no marks used) gives huge 8 misses of 69 ankles, 1 of 7 kicking ankles near contact.

## Speed, confidence, toes
- Apple M5 Max, `mps`, after warm-up: base 0.017 s, huge 0.052 s per player crop. Finding the player is not included.
- Base confidence below 0.5: 9 of 17 ankles missed; above: 14 of 52. Rank correlation with error -0.50.
- Huge confidence below 0.5: 0 of 4 missed; above: 12 of 65. Rank correlation -0.27. It does not warn of its swaps.
- No toes: the COCO head has 17 joints and these ports have no foot points. Not scored.

## Limits
- One kick, one player, one person marking. Ronaldo has no human marks (only AI by-eye ones), so no numbers.
- The player box is the stored one in `handmarks/frames.json`, not from the marks. No detector was run.
- Knee and wrist marks exist in 8 pictures, mostly accepted guesses from a body fitted from SAM. They flatter SAM.
- SAM 3D Body means its stored 2D points, one picture at a time. RF-DETR is the stored local preview run.
- These are not the numbers of `training/pose_finetunes/v1` measure A, which used the hosted model on 12 front pictures only.
- The 45 degree rule for turning is our choice. The tilt comes from the fitted body, so a live pipeline would need its own.
- `compare.jpg`: the six hardest near-contact pictures. More detail in `results.json`.
