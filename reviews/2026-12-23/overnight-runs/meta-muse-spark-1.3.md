1. No. Eyes/ears as *the* cause is implausible.

It removes a head-orientation cue, but it doesn't actively teach swapped bodies. What teaches swaps is swapped bodies in train. You already have that: 6/35 checkable labels swapped ~17%, 71-102 back-views in 321, two-kick model with clean-ish labels swaps 1/44, seven-clip swaps 22/44 with 20/22 from behind. That's teacher noise from ViTPose, not eye flags.

Rank above eyes/ears:
a) ViTPose L/R swaps on back views propagated as truth. Cheapest test: run stock RF-DETR vs your 321 labels, count whole-body side disagreement already 13/318 - hand-check just those 13 + 30 random behind-views. 1 hour.
b) Custom 20-joint head loses pretraining. Your own finding: mAP50 epoch1 19.6 vs 10.3 even with manual weights. Worse init + 281 noisy images = memorize noise, lose COCO prior for symmetry. Cheapest test: missing but critical - one-stage COCO-17 on seven clips. If swaps disappear, it's the 3 extra joints/init, not eyes.
c) No augmentation + clip-wise val. With no flips, back-views have no mirror pair to learn symmetry. And val=one whole clip means checkpoint picked for that clip, not for Clip Y. Cheapest test: flip each Clip Y image, predict, unflip; if L/R flips with image, model is consistent but wrongly supervised; if not, flip handling/augmentation is broken.

2. A/B/C are wrong set. B is pointless: 6 fixes on ~15-20 expected swaps won't move 22/44. A and C confound 3 things at once.

Keep A, drop B, keep C - C is your only good result: two-stage COCO-17 two-kicks is best ankle model 2.8 vs stock 4.0, 10.3 vs 25.5 near contact.
Add for same night, all free:
D: one-stage COCO-17 seven-clips + eye fix + standard flip/scale aug. This isolates skeleton.
E: D + backbone LR x0.1 + early-stop on Clip A front ankles, not platform val. 50 epochs no aug on 281 images is guaranteed overfit. Your 8.5 ankle error on seven-clip vs 4.5 on two-kick proves it.

Don't mix stock predictions as labels, don't add hard negatives tonight. Fix supervision first.

3. Read it as: you overfit to 2 kits/backgrounds. Beating stock on unseen *angle* of seen kick is memorized identity. Sitting further from ViTPose on unseen kick than stock 2.6-3.0 vs 1.2 means you left the COCO prior and learned kick noise. Agreement != accuracy.

Minimum honest "beats stock on kicks": hand truth on truly unseen kicks, stratified: behind/side/front, contact +-3 frames where errors explode 10-27%, occluded ankles. Report median + p90 + swap rate, blind annotator, pre-register n. 40 pics, 24 from one Clip Y, is enough for a pilot claim on ankles only if effect is large - e.g. 4.0 to 2.8 with n=24 paired - but useless for toes where you have 27.6/16.8 error. Pick: 24 Clip Y + 16 second unseen kicker, all with ankle contact-phase oversampled, plus inter-annotator on 10.

4. Show: 80s live chain that works. 30s side-by-side stock vs two-stage COCO-17 two-kick specialist on Clip A front, ankles near contact. State: specialist beats stock RF-DETR, ViTPose+ huge still wins 1.5 vs 2.8.

Stop: 20-joint + toes - 17-28% height error is unusable for 3D. Stop seven-clip until D proves swaps gone. Stop fighting two-stage custom export 0/3 - platform bug, use COCO-17 only for demo.


cost: $0.0116
tokens: 1572 in, 2268 out