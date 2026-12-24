# Training d: plan, 2026-12-24 (on disk before the upload)

**Question:** do extra training pictures, with left and right taken from the chain's multi-view 3D, make run C's recipe better? And do more leaning pictures help leaning poses?

- Base: exactly c's 253 training and 40 validation pictures and labels, and the same recipe.
- Added to training: the pictures of `labels/multiview_labels/` except Serie A instants 25 to 36, where one left/right question is open. 129 pictures. None go in validation.
- Their eyes and ears stay unlabelled. That is the simpler choice: filling them by run C's rule needs the stock model on every picture. So d learns eyes and ears only from c's pictures. The head is scored for that reason.
- Version 3 of `kick-pose-v10`: the new pictures get the tag `kick-pose-v10d`, and the version leaves out a and b's tag. It must hold 382, 40 and 2 pictures.

**How d is read.** As for c: "inside the spread" of run C, a, b and c if it lies between their lowest and highest, or outside by no more than the distance between them. New: that distance counts as at least 1 for counts and 0.1 for medians, because equal values made any difference "outside" for c.

**Second training** (d again, identical) only if d is clearly better or clearly worse. Five measures decide:
1. Pulisic front ankles, by hand, median
2. All 36 hand-marked pictures, ankles over 10%
3. Pulisic front, shoulders to ankles, over 10%
4. 25 Yamal, his labels, shoulders to ankles, over 10%
5. 44 Yamal, pictures with left and right exchanged

Clearly better: outside on the good side in at least two, and outside on the bad side in none. Clearly worse: the reverse. Anything else is not repeated.

**Table by pose:** the hand-marked Pulisic ankles, split at 40 degrees of lean (hips to head against straight up, from the fitted 3D body, `vitpose/run.py`), either direction.
