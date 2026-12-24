# Review wanted: which joints to train, when the only extra joints we want are toes

## Setting
We fine-tune the RF-DETR keypoint model (one-stage, pretrained on COCO's 17 person keypoints) on soccer kick pictures. The goal is a model that is at least as good as the stock model on the body and ALSO gives the two toes, for a 3D reconstruction of a kick from several broadcast replay angles. Hosted training, 25 minutes a run, free. Two working days remain.

Facts established:
- We can build our own starting checkpoint: for any skeleton we choose, each joint's per-joint rows in the keypoint head can be copied from any stock joint's rows, and the platform trains from it. With a 20-joint skeleton (COCO's 17 in order, plus neck and two toes, the extra three started as copies of nose and eyes) a run from such a checkpoint starts with pose knowledge (keypoint mAP50 70 by epoch 5).
- Results with that 20-joint skeleton, median error as % of body height. Two kicks of training data (203 pictures): hand-marked ankles 4.5 (stock 4.0), toes 27.6. Seven clips (281 pictures, labels are ViTPose proposals nobody checked): ankles 8.5, toes 16.8; and on a kick it never saw it names left and right the wrong way round in 22 of 44 pictures, 20 of them views from behind, while placing the points well (error 1.4 once the names are forgiven; the stock model swaps 0 of 44).
- In the seven-clip labels eyes and ears are marked visible in every picture, even when the face is hidden (in the two-kick labels they were mostly blank then; that model swapped 1 of 44). Where a solved 3D body could settle the true side, 6 of 35 labels were swapped.
- In short local fits, toes started as copies of the eyes never moved off the eyes.
- A whole-body ViTPose gives toes at 2.4 to 3.9% on our hand-marked pictures and is the source of the toe labels.
- The open-source training loss does not ignore unlabelled joints, as far as we can tell.

## The decision under review
The owner's view: the face points and the neck are not wanted, they make training harder, and only the toes matter as extra joints. The plan now set up for tonight:
- Skeleton of 15 joints: nose, the 12 body joints (shoulders, elbows, wrists, hips, knees, ankles), left toe, right toe. No eyes, no ears, no neck.
- Starting checkpoint: each of the 13 COCO joints starts from the stock model's rows for that same joint; each toe starts as a copy of its ankle.
- Same seven-clip data, 6 known side fixes applied, same settings (50 epochs, no augmentation).
The claimed reasoning: fewer joints is an easier problem; the wrongly-visible eye and ear labels are the likely cause of the left/right swaps, so removing those joints removes the cause; toes start nearer to where they should end.

## Questions
1. Is dropping eyes and ears a good idea, or do the face points help the model decide which way the player faces and so which side is left? Would removing them make left/right naming on back views better, worse, or no different? If they should stay, how should they be labelled when the face is hidden?
2. Keep the nose or not? Keep or drop the neck?
3. Is "copy each toe's rows from its ankle" a sound start? Anything better that is cheap (for example adding a fixed offset, or starting from the mean of ankle and knee direction)?
4. In a DETR-style keypoint head where all joints of a person are predicted from one query, does removing 5 of 20 joints really make learning the rest easier, or is that mostly a myth here? What actually limits toe accuracy with about 300 pictures and pseudo-labels?
5. If you had three free 25-minute runs tonight to settle skeleton choice for body + toes, which three?
6. Is there a better way to get "RF-DETR with toes" in two days than any of this (for example keep the stock 17-joint model frozen and train only two toe outputs, or distil from the whole-body model on thousands of unlabelled frames)?

Be blunt. Say where the plan's reasoning is wrong. Under 400 words.
