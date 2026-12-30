# Does a public ball detector work on replay footage?

No. Do not use it for the live demo, neither for the ball in flight nor at the kick.

Model: Roboflow `football-players-detection-3zvbc`, version 20 (the newest that answered). We also tried version 12.
"Right" means the model's most confident ball is within 30 px of the true position. 0.4 is the service's default
confidence cut-off and 0.1 is a low one.
## Test 1: Pulisic clip, yellow ball, true position known
| version 20 | frames | any ball found | right (0.4) | right (0.1) | ball size |
|---|---|---|---|---|---|
| all | 123 | 87 | 13 | 15 | |
| live view | 41 | 19 | 5 | 5 | 16 px |
| side view | 41 | 41 | 7 | 7 | 16 px |
| front view | 41 | 27 | 1 | 3 | 31 px |
| within 6 frames of the strike | 19 | 19 | 0 | 0 | |
| all other frames | 104 | 68 | 13 | 15 | |
| version 12, all | 123 | 10 | 6 | 12 | |

- "Within 15 px" gives the same counts as "right". When version 20 finds something, it is typically 300 px off.
- Version 20 at 0.4 made 116 wrong detections: 41 on a spare ball behind the goal, 40 on a still white object there,
  24 player-sized boxes, 11 on other things.
- Confidence does not separate right from wrong: median 0.61 right, 0.62 wrong (0.22 and 0.14 at 0.1).
- Version 12 is much quieter (7 wrong) but finds the ball in only 6 of 123 frames at 0.4.

## Test 2: 7fq5 clip (Yamal), white ball, checked by eye
| version 20, 10 kick shots | n |
|---|---|
| frames with a "ball" (0.4) | 170 of 206 |
| frames where it really is the match ball | 32 of 206 |
| shots with the real ball found at contact | 0 of 10 |
| jumps over 60 px between neighbouring samples (0.4) | 20 of 152 |

- The automatic check says the ball is "near a player" at contact in 5 shots. It is wrong: none is the ball.
- In close-ups version 20 labels whole players as "ball", with confidence over 0.9. It also picks litter and the
  penalty spot. A smooth path therefore proves nothing.
- Version 12 on 49 of these frames: the ball about 10 times, at contact in 1 of 10 shots. It misses large,
  clear balls in close-ups.
## Test 3: does a crop help? (640 px square, enlarged 2x)
| failed frames retried | recovered |
|---|---|
| Pulisic, version 20, at 0.4 (n=110) | 0 |
| Pulisic, version 20, at 0.1 (n=108) | 3 |
| Pulisic, version 12, at 0.4 (n=39, every third failure) | 0 |
| 7fq5, version 20, no ball at 0.4 (n=36) | 11 detections, none is the ball (by eye) |

So "find the player first, then look near him" is not worth building with this model. The Pulisic crops were centred
on the true ball, which is the kindest possible case.
**Speed:** 0.85 s per full picture (median, 3 calls at once; 9 in 10 under 2.3 s), 0.73 s per crop. The first call took 10 s.

## What this does not show
- Only two clips. Test 2 has no true positions; one person judged it once.
- No other detector, no fine-tuned model, no tracking over time, no crop without enlarging.
- Versions other than 20 and 12 were not compared.
- The pictures show version 20 only.

**Run again** from the project root: `KICK3D_KEYHELPER=<helper address> pipeline/workflow/.venv/bin/python -B experiments/ball/ball_model/run.py`.
Answers are cached in `work/`, so a rerun makes no calls. Numbers: `results.json`. Pictures:
`pulisic_ball.jpg` (pink: truth; boxes: detections) and `yamal_ball.jpg`.

## SAM 3 with a text prompt

Same frames, same true positions and same 30 px rule as above. Model: hosted SAM 3 (`sam3/concept_segment`), prompt
"soccer ball". The ball is the centre of the box around the best-scoring mask. 0.5 is SAM 3's own default score cut-off.
Script: `run_sam3.py`. Numbers: `results_sam3.json`. Picture: `sam3_ball.jpg`.

Truth check first: 6 Pulisic frames, two per view, cropped around the projected true position. The ball was at the
centre of all 6, so the test above stands.

Prompt trial, right out of 12 Pulisic frames (4 per view): "soccer ball" 6, "ball" 5, "sports ball" 5 (same at 0.5 and 0.1).

### Side by side
| clip and frames | n | detector v20 (0.4) | SAM 3 (0.5) | SAM 3, masks 6-60 px only (0.5) |
|---|---|---|---|---|
| Pulisic, all | 123 | 13 | 71 | 70 |
| Pulisic, live view | 41 | 5 | 14 | 14 |
| Pulisic, side view | 41 | 7 | 20 | 20 |
| Pulisic, front view | 41 | 1 | 37 | 36 |
| Pulisic, within 6 frames of the strike | 19 | 0 | 8 | 8 |
| Pulisic, all other frames | 104 | 13 | 63 | 62 |
| 7fq5 (Yamal), match ball found, by eye | 206 frames | 32 | 132 | 57 |
| 7fq5 (Yamal), match ball at contact, by eye | 10 kick shots | 0 | 6 | 2 |

- At the low cut-off (0.1): Pulisic 71 of 123 (detector 15). 7fq5 149 of 206, and at contact 7 of 10.
- The size limit hurts on 7fq5: in the close-up replays the ball is wider than 60 px. Do not use that limit there.
- Pulisic: 48 of the 49 wrong best picks at 0.5 (n=123 frames) are one still yellow ball by the advert boards, in the live
  and side views. It is a ball, but not the match ball. Some mask (not always the best) is within 30 px of the true
  position in 96 of 123 frames at 0.5, and 111 of 123 at 0.1. So choosing by movement over time might help. Not tested.
- 7fq5 by frame time at 0.5, match ball found: before contact 85 of 96 frames, at contact 6 of 10, after contact 41 of 100.
- Wrong picks are mostly advert graphics, white things in the goal
  net, boots and the penalty spot. Motion-blurred balls in close-ups are often found.
- 7fq5 contact misses at 0.5 on the full picture: shots 1, 3, 4 and 8, all wide views with small players.

### Does a crop help? (640 px square, enlarged 2x; only frames that failed on the full picture)
| clip and frames retried | recovered at 0.5 | total right afterwards |
|---|---|---|
| Pulisic, all (n=53, sizes 6-60 px) | 19 | 89 of 123 |
| Pulisic, within 6 of the strike (n=11) | 7 | 15 of 19 |
| Pulisic, live view (n=27) | 16 | 30 of 41 |
| Pulisic, side view (n=21) | 2 | 22 of 41 |
| 7fq5, all failed frames (n=74) | 11 | 143 of 206 |
| 7fq5, contact frames (n=4) | 1 (shot 4) | 7 of 10 shots |

The Pulisic crops are centred on the true ball, the kindest case. 7fq5 has no labelled kicker area, so the crops there
are centred on kicker positions marked by hand for this test (`work/sam3_kicker.json`). Unlike the detector, looking
near the player does rescue some frames.

### Speed
0.97 s per full picture (median, 3 calls at once; 9 in 10 under 1.44 s), 0.83 s per crop. 480 calls in all, none refused.
One picture per call: 0.2 s of 60 fps video (12 frames) costs about 12 calls.

### Verdict
- **(a) Ball in flight: not reliable enough on its own.** Far better than the detector, but Pulisic is right in only
  63 of 104 frames away from the strike and in 14 of 41 in the live view; 7fq5 after contact is 41 of 100. It needs a way to reject still balls and
  net or advert shapes, which was not built or tested.
- **(b) Ball at the kick: partly.** Good in close-up replays; 6 of 10 7fq5 kick shots from the full picture, 7 with a
  crop around the kicker. Pulisic within 6 frames of the strike: 8 of 19 full, 15 of 19 with the kindest crop.
  Usable as a suggestion that a person or a second check confirms, not as an automatic answer.

### What this does not show
- The same two clips. The 7fq5 judgements are one pass by eye by the person running the test (an AI agent), who could
  see which model made each pick; they are not ground truth. The detector's were a separate pass.
- No tracking over time, no fine-tuned model, no other SAM 3 score cut-off than 0.5 and 0.1.

**Run again** from the project root: `KICK3D_KEYHELPER=<helper address> pipeline/workflow/.venv/bin/python -B experiments/ball/ball_model/run_sam3.py`.
Cached answers are in `work/sam3_cache`, so a rerun makes no calls.
