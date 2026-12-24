# How to get the most out of a fine-tuned RF-DETR Pose model in five days

You are reviewing a plan. Answer in at most 500 words. Rank the options below by expected gain per day of work, say which you would drop, name anything important that is missing, and say what result would convince you the model is good enough to replace the current default. Do not restate the brief.

## Setting (facts)
- Task: 2D joints of one football player during a kick, from broadcast replay angles (wide, close, low, behind the goal), many of them motion-blurred, some bodies sideways or upside down (overhead kicks). The 2D joints from several calibrated views are triangulated to a 3D body and a 3D motion of about 0.7 s.
- Model: RF-DETR Pose, two-stage (person detector "small", pose head "medium"), 17 COCO joints, fine-tuned on a hosted training service with its default recipe and augmentations (we have not checked what the defaults are; we do not know whether horizontal flip exchanges left and right joint names). Runs take about 20 minutes; the service stops the joint stage after 18 to 22 epochs. Hosted training is free for us and can run overnight; no training on a laptop. Hosted inference returns x, y, confidence only; the open-source package also returns a 2x2 covariance per joint.
- Training data: about 255 pictures (crops around the kicker) from five kicks (five broadcast clips), labels proposed by a large ViTPose model and partly corrected by a person. A sixth clip is validation. A seventh clip is never trained on and is the only fair test.
- Current default in the pipeline: ViTPose+ huge, run locally (also gives toes; RF-DETR has none: a 20-joint fine-tune failed at the service's export, and a custom skeleton does not start from pretrained pose weights there).

## Measured so far
- Ankles on 36 pictures marked by a person from nothing (one kick, 69 ankles), median miss in % of body height / joints over 10%: ViTPose 1.5 / 8; stock RF-DETR 22.4 / 39; our fine-tune 2.3 / 16; three retrains on person-checked labels 2.3 / 14, 1.9 / 11, 1.8 / 8.
- Unseen clip, 25 person-checked pictures: fine-tune swaps left and right legs on 2 pictures; the retrain on the final checked labels (four more leg-swap fixes on one overhead-kick clip) swaps on 0. One training each, so the spread between identical trainings is not known beyond three runs.
- Where the person found wrong left/right in the proposed labels: 6 of 29 on the overhead-kick clip, 2 of 7 on another overhead kick, about 0 on ordinary kicks.
- In the pipeline at the contact frame (five views, unseen clip, box jittered 10 times): 3D body "good" 10 of 10 with the fine-tune, 2 of 10 with ViTPose. On two other clips ViTPose is better (10 v 7, 5 v 1).
- In the 3D motion (joints for every frame of 0.7 s in every view): with the fine-tune the 3D legs exchange for part of the kick on the unseen clip in 3 of 3 runs; with ViTPose in 0 of 2. Our sequence logic only catches a left/right jump between frames and then names left once for the whole window, so legs that cross smoothly get through.
- Hosted inference is not exactly repeatable: 7 of 24 crops asked twice came back 1 to 4 px different.
- Labels made automatically from the multi-view 3D (names from 3D, positions from ViTPose): 159 extra pictures from three of the same kicks, 43 of them bodies leaning over 40 degrees; a training with them is running.
- Per-joint covariance, tried once with the stock model as triangulation weights: no clear gain; a gain appeared only once left/right was right first.

## Options on the table
A. More training kicks: auto-label new clips with ViTPose (teacher), person checks left/right only (about 9 s a picture). We have no more clips in hand; the person would have to supply them.
B. More pictures from the clips we have: every frame of every kick shot, and the other players in those frames, teacher-labelled.
C. Augmentation: strong rotation (to cover sideways and upside-down bodies), motion blur, scale; make sure flips exchange left/right names.
D. Bigger detector or pose head, higher resolution, longer training, starting from a checkpoint of our best run.
E. Fix left/right in the remaining unchecked overhead-kick training pictures (47 pictures, 5 minutes of a person's time).
F. Pipeline side: make the sequence logic follow legs through a crossing using the 3D from all views instead of 2D jumps; use covariance as weights; ask the model on the crop and its mirror image and keep the consistent answer.
G. A fair test: the person marks legs from nothing on the 25 unseen pictures; a second unseen clip; three identical trainings to learn the spread.
H. Toes for RF-DETR: wait for the service to support pretrained weights with a custom skeleton, or keep taking toes from ViTPose.
