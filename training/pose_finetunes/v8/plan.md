# kick-pose-v8 (run F): plan, 2026-12-24, on disk before the upload and the training

**Question:** with the face points and the neck gone, and the toes started from the ankles, are the toes better, and are the left and right swaps gone?

An earlier version of run F (run A with toes started from ankles) was replaced by this one before anything was started.

## What is different from run B

- **15 joints:** nose, shoulders, elbows, wrists, hips, knees, ankles, left toe, right toe. No eyes, no ears, no neck. The nose is ViTPose's, as in v5.
- **Starting weights:** the stock pose weights, taken joint by joint by name. Each toe starts as a copy of its ankle. In every 20-joint run the neck and toes started as copies of the nose and eyes.

Both change at once, so a difference cannot be pinned on one of them.

## What stays

The same 321 pictures as v5 and the same split by clip, at another JPEG quality. The labels are run B's, cut to 15 joints, so the 6 side fixes are in. `rfdetr-keypoint-preview`, 50 epochs, early stopping off, no augmentation, v5's recipe.

## Checked before training

- The uploaded start answers hosted.
- On 5 training pictures, hosted against the same file on the laptop: median joint difference at most 2% of his height.
- On the same 5, our 13 COCO joints against the unchanged stock model on the laptop: median at most 2%. They cannot be identical, because the joints look at each other inside the model and some of them are gone or new.
- Each toe within 2% of its own ankle, median.

If one of these fails, nothing is trained.

## Pass mark

As v5, plus the last two. All must hold.

| | Pass |
|---|---|
| Pulisic front, ankles, a person's marks, n=24, median % of his height | at most 4.5 |
| Pulisic front, shoulders to ankles, our labels, n=324 | at most 6.6 |
| Pulisic front, reach, n=76 | 0.90 to 1.10 |
| Pulisic front, toes, a person's marks, n=21 | under 27.6 |
| Lamine Yamal, pictures with left and right exchanged | at most 2 of 44 |
| Lamine Yamal, shoulders to ankles, agreement with ViTPose | at most 2.6 |

Yamal is the unseen kick; those two are agreement with ViTPose, not truth. The Pulisic front angle is an unseen angle of a kick that is in training. Scoring rules are v5's, unchanged. Also reported: the kicker found on 30 Yamal pictures at 0.5 and at 0.05.

One training. A bad result is reported, not repeated.
