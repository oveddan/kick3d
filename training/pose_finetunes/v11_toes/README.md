# Pose round 11: toes in a 17-joint skeleton

A hosted `rfdetr-keypoint-two-stage` training fails at export with our 20-joint skeleton and finishes with COCO's 17 names. So the toes are put into two of COCO's slots, in two ways (`slots.py`):

- **A**: toes where COCO has the ankles. No ankles, so it cannot feed the 3D chain.
- **B**: ankles kept, toes where COCO has the ears.

**The toe is the tip of the boot**, in the labels, in the marks and in every score.

## Scoring, fixed before the first training

`held_out.json` lists the pictures and `score.py` measures. Both were committed before a training was started. Pass line: toes on Pulisic's front view under v9's 10.3% of his height; for B also ankles and swaps within version c's range.
