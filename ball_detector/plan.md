# Plan: a fast ball detector (written before any labelling, 23 December 2026)

**Question:** can a fine-tuned RF-DETR replace most SAM 3 calls for finding the ball round a kick?

## Pass mark
- At least 90 of the 123 test pictures: the most confident ball within 30 px of the true place (`ball_model`'s rule, at 0.5; 0.1 is reported too).
- At least 8 of the 10 Yamal contact frames.
- False alarms no worse than SAM 3's on the same pictures, at the same cut-off.

## Two changes to the brief
1. **The 123 pictures are Pulisic, not Yamal** (`ball_model/README.md`: 41 live, 41 side, 41 front). The Yamal test is another set: 206 pictures, 10 of
   them contact frames, judged by eye. The brief also asked to train on Pulisic's live and side views. That would train on test pictures. So
   **no Pulisic picture is in the first training**. A second run may add his low, in-goal and close-up views, never live, side or front.
2. **The key helper had 901 Roboflow calls left of 3,000**, shared with the live chain. Budget here: about 250 SAM 3 calls, 330 for the test,
   40 for the rest. To save calls, four crops go to SAM 3 in one picture. The limit is not raised.

## Pictures
- Clips: Serie A, Bellingham, De Bruyne, Ronaldo to train; Vinícius to validate (whole clip). Yamal and Pulisic: test only.
- About 20 pictures per kick shot, 0.3 s before to 0.4 s after contact in real time (replays are slowed), and some earlier ones where the ball is small and sharp.
- Not used: any picture within 2 frames of a held-out Ronaldo one, and Ronaldo's slow side view.
- About 150 pictures without a ball, from other parts of the training clips.
- Full frames, as the detector will be given.

## Labels
SAM 3 ("soccer ball") on a crop round the kicker. Kept if: the size of a ball there, round (or a streak after contact), not on an ankle, on a smooth path
with its neighbours. Otherwise the picture is left out. A resting spare ball is labelled and marked. Then a look at every label on sheets.

## Training
RF-DETR Small from COCO, no augmentation. At most two trainings.

## Changed on the owner's word, before any training
- Scoring on Yamal alone is too narrow. **Two fold models**: f1 leaves out Serie A, Bellingham and Pulisic; f2 leaves out Vinícius, De Bruyne and
  Ronaldo. Each is scored on the clips it never saw, plus Yamal. A final model has all six. Yamal is in none. So Pulisic can be trained on in f2 and
  the final one (never his front view), and his 123 test pictures are scored with f1 only.
- **Pass mark now: it holds on at least 5 of the 7 clips when they are left out.** "Holds": found in at least 73% of the pictures with a known ball (90 of
  123), found at contact in at least 80% of the views, false alarms no worse than SAM 3's.
- Up to 5 trainings and 3,000 SAM 3 calls were allowed. The helper's own limit still comes first.
- Checks: hand judgement (Yamal), colour (Pulisic), agreement with SAM 3's filtered masks (the other five: agreement, not truth), and one 3D point
  from several views where the chain has cameras.
- One Roboflow project per fold, because a picture has one split per project. Validation is one whole shot of each training clip.

## What was done after that (24 December 2026)
- Runs 1 and 2: folds f1 and f2, whole pictures, flips only. Main failures over all clips: yellow ball, ball partly behind a foot, small balls.
- Before run 3: the same models asked on a crop round the kicker, as the chain does. Better on most clips and about twice as fast. So **the scores below use the crop**. That
  setting, and the recipe of runs 3 and 4, were chosen after seeing held-out scores, so those scores are a little kind.
- Runs 3 and 4: the same folds plus crops, recoloured balls, crops without a ball, and mild changes of light, colour and motion blur.
- Run 5: all six clips, same recipe. Its first upload was refused labels (same bytes as the fold pictures), was caught by `rf.py verify`, and sent again. No run was wasted.
