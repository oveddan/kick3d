# Where to put effort next on finding a soccer ball around a kick

You are asked for an independent opinion on priorities. Be concrete and critical. At most 450 words.

## What exists (true today)
A pipeline takes a broadcast clip of one kick, shown from several replay camera angles. It solves each camera from the pitch lines, finds the kicker's joints in each view and triangulates them to 3D in metres. For the ball:

- In each view, crops round the kicking foot from 4 frames before contact to 12 after are sent to a hosted promptable segmentation model (text prompt "soccer ball"), about 0.8 s a crop, about 65 crops a clip, run in parallel. The ball step takes 2 to 14 s a clip.
- The ball's 2D position is the centroid of the returned mask outline. Positions are triangulated across views and a launch is fitted with gravity. A speed is shown only if at least 3 views agree at contact within 8 cm and the fit is consistent.
- On seven clips: the ball's 3D position at contact passes all checks on 2 clips, is "rough" on 4, and is refused on 1 (no 3D foot). Typical disagreement between views at contact is 2 to 6 cm.
- At contact the boot often covers part of the ball. The mask is of the visible part only, so its centroid is off the true centre (about 5 cm for a half-covered 22 cm ball). This has not been measured on our data.

A small detector (RF-DETR Small) was fine-tuned on about 835 automatically labelled pictures from six of the clips, to replace the segmentation model:

- About 0.3 s a crop. Scored with each clip held out, it finds the ball at contact in 33 of 50 views; the segmentation model finds it in 40 of 50.
- It fails on balls half hidden by a boot and on a ball colour it has not seen. Only 56 of 608 labelled pictures are within 2 frames of contact.
- Redrawing every training box round the whole ball (circle of known size fitted to the visible edge) and retraining changed nothing: 33 of 50 again. Repeating one identical training moved the score as much as the redraw did.
- "Detector first, segmentation model only where the detector fails" gives the same result as the segmentation model on 6 of 7 clips and saves 2.5 to 3.6 s on two clips, about 1 s on two, none on one; one clip gets worse.

## Constraints
- Two working days remain before a 4-minute internal demo. The demo is: drop in a fresh clip, process it live, show the 3D kick. Body pose and cameras also still have open problems.
- Hosted training and inference are free and can run overnight. No heavy jobs on the laptop. New clips must be supplied by one person, who has limited time; he can also label by hand.
- The goal for the ball is its 3D path through contact and the launch speed, not boxes for their own sake.

## Options on the table
A. Fit a circle of the ball's known size (camera is known) to the outer edge of the mask and use its centre instead of the mask centroid. No training.
B. More clips, then auto-label and retrain the detector, with contact pictures checked by a person.
C. Copy-paste augmentation: paste balls of varied designs half behind boots to make contact training pictures.
D. A multi-frame heatmap tracker (TrackNet-style) instead of a per-picture detector.
E. Fill in hidden frames from the fitted flight path, and use the views that found the ball to tell the other views where to look.
F. Add public ball datasets (mostly wide shots with small balls) to training.
G. Leave the ball as it is and spend the two days elsewhere.

## Questions
1. Rank the options for the two days, and say which you would not do at all before the demo. Give the reason for each in one line.
2. For A: is a fixed-size circle fit to the visible edge sound? What goes wrong (motion blur streaks, mask leaking onto the boot, wrong scale), and how would you check it cheaply without ground truth?
3. After the demo, what is the most likely route to a detector that matches the segmentation model at contact, and roughly how much data would you expect it to need?
4. Anything important missing from the list?
