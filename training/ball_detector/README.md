# A fast ball detector: can it replace SAM 3?

## 24 December, second try: boxes redrawn round the whole ball

**It did not help at contact.** Found at contact, all seven clips: 33 of 50 before, 33 of 50 after (SAM 3: 40). Bellingham gained one view, De Bruyne lost one. Keep last night's model.
The new f1 model looked better in open play, but **the same training run a second time lost that gain**, so it is chance, not the boxes.

Why so little: the idea was that training boxes near contact were cut in half by the foot. Mostly they were not. Of 107 labelled pictures within 4 frames of contact, 13 boxes moved by more than
10% of their size. Of all 608 labelled pictures with a known contact frame, 48 did.

### One row per clip, each scored by a model that never saw it
Found at contact; found overall; pictures with a false alarm. Same pictures, crop, references and cut-off (0.5) as last night. "Repeat" is the second f1 training, decided on before any score was seen.

| Clip | Last night's model | New model | Repeat of the new one | SAM 3 |
|---|---|---|---|---|
| Serie A | 13 of 13; 215 of 239; 1 | 13; 225; 0 | 13; 219; 0 | 13; 231; 4 |
| Bellingham | 6 of 11; 76 of 99; 1 | 7; 83; 1 | 4; 74; 3 | 9; 94; 9 |
| Pulisic | 0 of 3; 54 of 123; 31 | 0; 61; 28 | 0; 52; 32 | 1; 71; 86 |
| Vinícius | 3 of 6; 60 of 74; 4 | 3; 58; 3 | not run | 4; 70; 2 |
| De Bruyne | 6 of 6; 101 of 110; 1 | 5; 100; 2 | not run | 6; 110; 0 |
| Ronaldo | 1 of 1; 38 of 39; 2 | 1; 38; 0 | not run | 1; 39; 1 |
| Yamal | 4 of 10; 104 of 206; 7 | 4; 98; 8 | not run | 6; 132; 29 |

- Worse: De Bruyne at contact (one view), Yamal overall (6 pictures), Vinícius overall (2). Probably chance too: the two f1 runs differ by 3 views at contact and 9 pictures on Bellingham alone. f2 and the final model were not repeated, so that is a guess.
- Against the redrawn centres only De Bruyne changes: old 102 of 110 and 0 false alarms, new 101 and 1, SAM 3 111 of 111. (Serie A for SAM 3: 231 of 240.)
- Yamal: two of the new model's picks are where the true place was not known, and count as misses. By eye one is probably the ball, one is a shirt.

### The 3D step, views agreeing at contact (cut-off 0.3)
| Run | SAM 3 | Last night's | New | Repeat |
|---|---|---|---|---|
| Yamal, two runs | 4 of 5, 4 of 5 | 4 of 5, 4 of 5 | 4 of 5, 4 of 5 | not run |
| Ronaldo | 4 of 4 | 4 of 4 | 4 of 4 | not run |
| Serie A, `seriea_seq` | 2 of 4 | 2 of 4 | 2 of 4 | 2 of 4 |
| Serie A, `all-clips/seriea` | 3 of 3 | 0 of 3 | **2 of 3** | 0 of 3 |
| Bellingham, `bellingham-run1` | 3 of 3 | 0 of 3 | 0 of 3 | 0 of 3 |
| Pulisic, hand-checked cameras | 3 of 4 | 0 of 4 | 0 of 4 | 0 of 4 |
| De Bruyne, `debruyne-clean` | 2 of 4, doubtful | 0 of 4 | 0 of 4 | not run |
| Vinícius | not checked: the chain has no 3D foot | | | |

`pipeline/live/ball.py` changed this morning. Last night's answers put through it again gave the same views and distances, so the columns compare.

### What was done to the boxes
- A circle the size of the shot's own open balls is fitted to the outer edge of the mask. Measured that way, the ball is 0.8 to 1.7 times `label.py`'s size (0.22 m x pixels per metre) in 9 of 10 pictures, so that size could not be used as it is.
- Kept as they were: blurred balls (119; a circle would cut the blur), balls with only background where the "missing" part would be (37), Pulisic (51; his boxes already had the known ball's full size).
- Balls already whole moved little: middle move of a side 0.5 px (193, mask not kept) and 1.6 px (155, 5% of the box). Half-hidden ones (53): middle 4.6 px, 15%; most 43 px.
- **Brought back: 2** (Serie A 1, De Bruyne 1; none on the other clips). Few had been dropped for shape or size alone; the rest had no mask, a weak one, or one off the path.
  A third passed, but was thrown out by eye last night, so it stayed out.
- Eye check by an AI, no person: 57 of 60 near contact look right. Not right: `pfof_5_02598`, `seriea_5_02305` (too big), `seriea_11_04883` (too blurred to say). Further from contact: `pfof_0_00258`, `seriea_7_03083`,
  `pfof_4_02332`, `seriea_5_02205`, `pfof_4_02322`. Sheet to open: `training/ball_detector/work/redraw_check.jpg` (red old, green new).
- Same pictures, folds, recipe and settings as last night, plus the 2 pictures and their crops. JPEG quality differs slightly, because Roboflow gives no labels to bytes it already holds.

### The new final model
`POST https://serverless.roboflow.com/3d-sports/kick-pose-v10-ball-1-rfdetr-small-t1?confidence=30&overlap=50&api_key=...` (body and headers as below). It works, but there is no reason to switch to it.
Private projects: `kick-pose-v10-ball`, `-f1`, `-f2`. 4 trainings; 108 SAM 3 calls. Records: `run_v10.json`, `results_v10.json`, `manifest_v2.json`.
Order: `whole`, `remask`, `redraw`, `redraw_sheet`, `build_v2`, `BALL_SET=v10 rf.py`, `score` (`BALL_REF=v2` for the redrawn centres), `threed`, `results_v10`.

### What this points to
More contact pictures from more clips. Box shape is not what holds it back, and one training per setting is too few to see a small change.

---
**Below: last night's write-up, unchanged.**


**Partly. Not as a straight swap: it fails the pass mark.** On clips it never saw it finds the ball well in open play, but it loses it at the moment of contact on 4 of 7 clips.
It is good enough as a first try, with SAM 3 asked again where it fails. That mix has not been built or timed.

RF-DETR Small, fine-tuned on Roboflow (5 trainings, all used), 24 December 2026.

## One row per clip, each scored by a model that never saw that clip
Crop round the kicker, confidence 0.5. "Found" = the most confident ball is within 30 px of the reference (0.4 of a ball for big balls).

| Clip | Pictures | Found at contact (views) | Found overall | Pictures with a false alarm | How checked | Passes? | SAM 3, same pictures: contact, overall, false alarms |
|---|---|---|---|---|---|---|---|
| Serie A | 239 | 13 of 13 | 215 (90%) | 1 | SAM 3 agreement | yes | 13 of 13, 231, 4 |
| Bellingham | 99 | 6 of 11 | 76 (77%) | 1 | SAM 3 agreement | no, contact | 9 of 11, 94, 9 |
| Pulisic | 123 | 0 of 3 | 54 (44%) | 31 | colour truth | no | 1 of 3, 71, 86 |
| Vinícius | 74 | 3 of 6 | 60 (81%) | 4 | SAM 3 agreement | no, contact | 4 of 6, 70, 2 |
| De Bruyne | 110 | 6 of 6 | 101 (92%) | 1 | SAM 3 agreement | all but false alarms (1 against 0) | 6 of 6, 110, 0 |
| Ronaldo | 39 | 1 of 1 | 38 (97%) | 2 | SAM 3 agreement | all but false alarms (2 against 1); one contact view only | 1 of 1, 39, 1 |
| Yamal | 206 | 4 of 10 | 104 (50%) | 7 | by eye | no | 6 of 10, 132, 29 |

Pass mark, set before training: 5 of 7 clips. **Result: 1 by the letter, 3 if one extra false alarm is forgiven.**
False alarms count pictures with a ball and pictures without one (33 Serie A, 2 Bellingham, 12 Vinícius, 11 De Bruyne, 34 Ronaldo).
Models: f1 (never saw Serie A, Bellingham, Pulisic), f2 (never saw Vinícius, De Bruyne, Ronaldo), the final one for Yamal, who is in no training.

How to read it:
- **SAM 3 agreement is not truth.** SAM 3 gave the references there, so its own column is close to perfect by construction. Balls it missed are mostly not in the test.
- **Pulisic:** the 123 pictures with exact truth are his, not Yamal's as the brief said. The crop had the ball somewhere in its middle 60%, which is kinder than life. SAM 3's 71 is on whole
  pictures (89 with a second try on a crop centred on the ball). The public detector got 13. Most of his false alarms are a real, still, spare ball by the boards.
- **Yamal:** the crop is 640 px round hand-marked points and often leaves the ball outside, so 50% is partly the crop's fault. SAM 3's 132 is on whole pictures. The public detector got 32, and 0 of 10 at contact.
- A boot or a spare ball as first choice (whole pictures, run 1): 7 of 239 Serie A pictures were a spare ball. After run 3, none were. Boots were not counted one by one.

## The same 3D step as the chain (`pipeline/live/ball.py`, unchanged), with the detector in SAM 3's place
Views whose ball lands on one 3D point at contact, and how far off each is. Cut-off 0.3.

| Run | SAM 3 | Detector, clip never seen |
|---|---|---|
| Yamal (two runs) | 4 of 5, 4 of 5 (2 to 5 cm); 25.1 and 24.8 m/s | final model: 4 of 5, 4 of 5 (1 to 5 cm); 25.7 and 25.3 m/s |
| Ronaldo | 4 of 4 (2 to 9 cm) | 4 of 4 (2 to 12 cm) |
| Serie A, `seriea_seq` | 2 of 4 | 2 of 4 |
| Serie A, `all-clips/seriea` | 3 of 3 | **0 of 3** |
| Bellingham, `bellingham-run1` | 3 of 3 | **0 of 3** |
| Pulisic, hand-checked cameras | 3 of 4 | **0 of 4** |
| De Bruyne, `debruyne-clean` | 2 of 4, but 68 cm from the ankle, so doubtful | 0 of 4 |
| Vinícius | the chain has no 3D foot, not checked | not checked |

After training on them, the final model gets 4 of 4 on Pulisic and 2 of 3 on Bellingham and Serie A. That shows clip-by-clip training helps; it says nothing about new clips.

## Good at, bad at
- Good: a white ball in the open, near or far, blurred or not.
- Bad: **a ball partly behind the foot or leg**, the picture that matters most here; and **a ball colour it has not seen** (Pulisic's yellow: 24 of 123 before white balls were recoloured in training, 54 after).
- Limits of the data: six clips, and 743 labelled pictures with a ball, many of them neighbours in time.

## Labels
SAM 3 on crops, filtered by size, roundness and a smooth path; Pulisic by colour. All were looked at on sheets by an AI; **no person has checked them**.
In a check of 40: 39 clearly on a ball, 1 unclear (`yfb_4_01384`). Known gaps: spare balls far from the kicker may be unlabelled, and boxes are slightly loose.
835 whole pictures in the final set (743 with a ball, 92 without), plus crops made from them: 2,696 in training and validation. No Yamal picture, no Pulisic front view, no Ronaldo test picture.

## Speed
One picture, median round trip from this Mac: 0.24 to 0.35 s for a crop, against 0.83 s for SAM 3. The whole ball step on the same frames, one try each, detector against SAM 3:
2.3 against 6.1 s (66 pictures), 3.6 against 9.7 s (51), 1.5 against 4.3 s (51), 3.7 against 4.6 s (33), 2.2 against 2.9 s (28). **So 1 to 6 s saved**, less about 1 s (an estimate) for asking SAM 3 again at contact.

## The hosted call
`POST https://serverless.roboflow.com/3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1?confidence=30&overlap=50&api_key=...`
Body: the JPEG in base64, `Content-Type: application/x-www-form-urlencoded`. Picture: the crop `pipeline/live/ball.py` already makes round the foot, at its own size; Roboflow stretches it to 1024 x 1024.
Threshold 0.3 where the chain's size and 3D checks follow, 0.5 without them.

## To use it in the chain
1. Ask the detector for every crop SAM 3 gets today, all at once.
2. Run the 3D step. For each view with no ball at contact, or one that disagrees with the others, ask SAM 3 for that view's contact pictures.
3. If fewer than two views agree after that, ask SAM 3 for everything, as today.
`threed.py` shows the swap; it replaces `ball.find` only.

## Next
More clips, not more training on these: contact pictures with the ball half hidden, and other ball colours. Labels at contact checked by a person would help most.

## Also to know
- Three private Roboflow projects, not one, because a picture has one split per project: `kick-pose-v9-ball` (final), `kick-pose-v9-ball-f1`, `kick-pose-v9-ball-f2`.
- 1,067 SAM 3 calls of 3,000: 739 for labels, 328 for the 3D comparison.
- The key helper refused one call, a listing: `POST https://api.roboflow.com/3d-sports/kick-pose-v9-ball/search`. Not gone round.
- The crop and the recipe of runs 3 to 5 were chosen after seeing held-out scores, so those are a little kind.
- Files: `plan.md`, `run.json` (requests, answers), `epochs_*.json`, `results.json` (every model and cut-off), `eye.json`. Order: `pick`, `ask`, `label`, `pulisic`, `play`, `build`, `crops`, `resave`, `rf`, `score`, `threed`, `results`.
