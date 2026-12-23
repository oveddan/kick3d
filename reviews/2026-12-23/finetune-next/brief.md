# Second opinion wanted: a keypoint fine-tune that came out worse than the stock model, and what to do next

## Goal
Reconstruct a soccer kick in 3D from several broadcast replay angles: 2D joints of the kicker in each angle, cameras solved from pitch lines, triangulation. The hard pictures are kicks: fast, blurred feet, sometimes the player is upside down (overhead kick). A wanted outcome is a fine-tuned RF-DETR keypoint model (the `rfdetr-keypoint-preview` architecture) that places ankles and toes better than the stock COCO-17 model on such pictures. There is a short internal demo in a few days.

## What is true
- Stock RF-DETR keypoint model on 36 hand-marked pictures of one overhead kick: ankle error median 21% of the player's height upright (5% taking the better of upright and rotated input); 15 of 15 ankles within 6 frames of ball contact are clear misses (over 10% of height).
- Same pictures: ViTPose+ huge median 1.5%, 12 clear misses of 69 ankles, all of them left/right swaps (zero misses after the best left/right naming). SAM 3D Body: median 2.4%, 14 misses (8 after best naming); it also gives toes and heels, but no confidence.
- Fine-tune run 1 (hosted training platform, 50 epochs, early stopping off, no augmentation, about 20 minutes): 203 training pictures of two kicks by two players (many are neighbouring frames), 16 joints in our own order, labels made automatically (a body fitted across the replay angles, projected into each picture). Tested on an angle of one kick held out of training: ankles 24.5% against stock 4.0% (24 hand-marked ankles); arms 13.1% against 5.0%. Limbs are drawn toward the middle of the body: wrists and ankles sit at 0.69 of their true distance from the hips (stock: 0.97). Person boxes are fine (box mAP50 95.8).
- Run 2: identical, except joints 0-16 put in COCO-17 order with three extra joints after (20 joints). Result: no better (ankles 29.6%, arms 17.4%, the same 0.69 bunching; box mAP50 89.6).
- In the open-source rf-detr code, pretrained per-joint embeddings are tiled or cut by index when the skeleton changes. Its loss does not ignore joints that are unlabelled in every picture (we filled such joints with the stock model's confident points in run 2).
- The platform's training call accepts an optional `checkpoint` (a public or workspace model id). Neither run sent one. The docs say leaving it out starts from the default public checkpoint, but the API reports both trained models as `fromScratch: true`.
- Other hosted fine-tunes by the same person on this platform (object detection, thousands of image tiles) took 100 to 160 minutes and stopped early at 20 to 29 of 50 epochs.

## In progress or planned
- Run 3: same data as run 2, naming the stock pose model as the starting checkpoint.
- A larger label set: about 350 to 450 pictures from seven clips (one clip held out for testing), joints proposed by ViTPose+ huge (body) and SAM 3D Body (toes, heels), joints flagged where the two disagree, a person correcting flagged pictures by hand for a few hours.
- The live pipeline currently uses the stock RF-DETR model for joints.

## Questions
1. What are the most likely causes of the constant 0.69 bunching in both runs, ranked, and what is the cheapest check for each? Consider: starting weights, too few steps, label format or normalisation (for example keypoints relative to the box, or image resizing), loss weights for keypoints against boxes, visibility flags, our labels themselves, evaluation mistakes.
2. Is run 3 the right next experiment? What single extra diagnostic would you run alongside it (for example: fine-tune on plain COCO-style labels produced by the stock model itself and see whether the model still gets worse; or overfit 20 pictures)?
3. Is the hosted platform the right place to debug this, or should we fine-tune the open-source `rfdetr` package locally where we control checkpoints, learning rate, epochs and can watch keypoint metrics? What settings would you start from for a few hundred pictures?
4. How many pictures, of what variety, would you expect to need before a fine-tune beats the stock model on kick pictures? Is 400 hand-corrected pictures from seven clips a sensible next step, or is the person's time better spent elsewhere?
5. Given the ViTPose+ result, is fine-tuning RF-DETR still the right goal for the demo, or should it be framed differently (for example distilling ViTPose+ and SAM 3D Body into RF-DETR for speed, licensing and deployment)? What would you do in the few days available, in order?

Be concrete and critical. Say where you are unsure. Under 650 words.
