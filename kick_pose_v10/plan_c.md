# Training c: plan, 2026-12-24 (on disk before the upload)

One more run of the same recipe, on his final labels. The third and last allowed training.

- Labels: `labels/corrections/` as it stood at 20:34 UTC, copied first. The rules are those of a and b.
- Left out: "cannot tell", dropped, and the four pictures still open with "a joint is in the wrong place". A model has since fixed joints in those four, but he has not accepted them.
- `pfof_5_02600` comes back in. It is a validation picture, its sides are checked, and its wrist was fixed by the model.
- Version 2 of `kick-pose-v10`. A version holds every picture of its project, so c's pictures get their own tag and the version is limited to that tag. It must come out as 253, 40 and 2 pictures or nothing is trained. (First choice was a new project. Roboflow refused it: the plan allows 20 projects and there are 20.)

**How c is read.** Run C, a and b give a lowest and a highest value for each measure. c is "inside the spread" if it lies between them, or outside by no more than the distance between them. Anything else is "outside", and only called real if the paired interval against each of the three also leaves out zero.
