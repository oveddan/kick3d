# kick-pose-v10: plan, 2026-12-24 (on disk before the upload and before any score)

Two questions. **A:** how good are ViTPose+ huge, stock RF-DETR and run C on the pictures a person has now checked? **B:** does run C get better when its training labels are the checked ones?

## A. Scoring on the checked pictures
- Truth: the joints in `labels/corrections/` with status `done`. 25 Lamine Yamal pictures (never trained on), and 16 training pictures, one row per clip.
- Miss: distance as % of his height, median. Whole-picture swap: the names exchanged fit at least 30% better (`kick_pose_v5/sides.py`, unchanged).
- `unsure` and `absent` are not scored. `hidden` is reported apart from `seen`.
- He corrected ViTPose's own proposals. So every number is given twice: all joints, and only the joints he moved. All joints favours ViTPose by construction.
- ViTPose is asked again through the local service, with his box. RF-DETR gets the same crop and finds him itself. Stored answers are used where the same crop was asked before.

## B. Run C again on checked labels
- Same request as run C: `rfdetr-keypoint-two-stage`, detector `rfdetr-small`, head `rfpose-medium`, Roboflow's default recipe, no checkpoint. Same 17 joints, same split by clip.
- Start from run C's labels. Then:
  1. The sides check replaces run C's six 3D side fixes. "Cannot tell" pictures are left out.
  2. In the fully corrected pictures his joints are used. `unsure` is not labelled, `hidden` is flag 1.
  3. Five pictures with a known misplaced joint, and the one he dropped, are left out.
- Eyes and ears keep run C's rule, except where he changed that very joint.
- Boxes stay run C's, made larger only where a joint he moved falls outside. The export's own box is drawn round the labelled joints, so it changes when joints are "hard to tell".
- New private project `kick-pose-v10`. The pictures are a subset of the 321 uploaded before, saved at another JPEG quality.
- **Two identical trainings**, to see how much one training differs from the next. At most 3 in all.

Scored as run C was, same code and rules: Pulisic's front angle (12 hand-marked pictures of the 36, 31 with our labels), the 44 Yamal pictures against ViTPose, and also the 25 Yamal pictures of A.
Extra, for run C and the new ones alike: all 36 hand-marked pictures. The 24 that are not front angle come from views that are in training, at other frames, so they are easier.

**Called better only if** both trainings beat run C on that measure, by more than they differ from each other. Otherwise: cannot be told from chance.
