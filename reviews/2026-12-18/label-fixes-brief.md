# Review request: fixes to a pose-label pipeline after an error was found

## The big plan
- Goal: a fine-tuned 2D pose model (16 joints: head, neck, left/right shoulder, elbow, wrist, hip, knee, ankle, toe) for soccer players in broadcast footage, good on blurred, upside-down and partly hidden players. The pipeline should be reusable for other clips and sports and use the Roboflow platform (Workflows, Annotate, Train) where it fits.
- Method: several broadcast replay angles of one goal. Cameras solved per frame from pitch lines. 2D joints marked by large vision-language models, hard frames re-marked by eye by an AI agent. One fit over the whole movement (constant bone lengths, smoothing, limb identity tracked through time) gives 3D joints with a per-joint uncertainty per frame. Projecting the 3D joints into each angle gives 2D training labels.
- Order agreed earlier: train a first model on these labels (one player, one clip), hand-label a test set on a second clip (another player and stadium, 7 angles), compare with an off-the-shelf model, then run the loop on the second clip with the fit across time kept outside the per-frame Workflow.
- State: clip 1 reconstructed over 211 frames at 60 fps (3.5 s). 223 thinned crops (185 train, 38 validation as two contiguous time blocks) were uploaded to a private Roboflow keypoint project. No model trained yet.

## The error
- The project owner, looking at one uploaded picture, said the "right foot" label looked wrong, and told us the player scores with his right foot.
- Check: in the 3D data the leg tracked as "kicking" is on the player's anatomical LEFT from the start until about 1.0 s before contact, and on his RIGHT from then on (anatomical side from up x forward, forward taken from the feet). The two ankles come within 20 cm at the changeover and the tracks exchange. Arms show the same pattern, changing over about 0.25 s later.
- The left/right names for the dataset were then derived from the early (wrong) part, so most uploaded pictures, including the jump, kick and fall, have left and right exchanged.
- Why it was missed: an earlier check compared hips with shoulders; both were exchanged together, so they agreed. The fit's own uncertainty on that foot doubled (7 cm to 15 cm typical, 26 cm worst) in exactly that stretch; nobody looked at it. An earlier AI agent had "fixed" limb swaps in that stretch and resolved them the wrong way round. Drawn skeletons look right when names are exchanged, so picture checks passed.
- Other observations on the same picture: the crop is 162 px across (player about 130 px tall), label points sit about 3 px off a visible boot, and the kicking foot is a 30 px motion smear. Fit uncertainty there: 8 cm for the kicking ankle and toe (about 6 px), 4 to 5 cm elsewhere. Late in the clip (sitting up, two similar angles only) uncertainty reaches 25 to 36 cm.

## Fixes planned
1. Rename the affected marks at the source, refit the whole movement, and require an anatomical-side test (kicking leg on the right in every frame with feet near the ground) plus a look at every frame with left and right in fixed colours.
2. Rebuild the dataset with the corrected names and re-upload, overwriting labels.
3. Carry the per-joint uncertainty into the dataset; drop or flag joints above a cutoff (15 cm proposed) so the worst labels do not train the model.
4. Drop crops where the player is very small.
5. Use jumps in fit uncertainty as an alarm that sends a stretch to review by eye.
6. Then continue the plan: train, hand-label the second-clip test set, compare.

## What we want judged
1. Are these the right fixes, in the right order, given the big plan? What is missing or unnecessary?
2. What does this error say about how far the projected labels can be trusted, and what checks would have caught it and its relatives (mirror-image errors, identity swaps, errors shared by all views)? Name checks that are cheap and automatic.
3. Uncertainty: is a centimetre cutoff the right rule? Should uncertain joints be dropped, marked occluded, down-weighted, or should whole pictures go? How should the cutoff relate to player size in pixels? What minimum player size is sensible when the trainer resizes to 576 x 576?
4. Should training wait for a hand-checked sample of clip 1, and how large?
5. Is anything here a sign that the overall approach should change (for example: fewer joints, no toes, no left/right distinction at first, hand-labelling more and reconstructing less)?

Do not assume Roboflow features beyond those stated. Answer in at most 400 words, numbered to match. Be blunt.
