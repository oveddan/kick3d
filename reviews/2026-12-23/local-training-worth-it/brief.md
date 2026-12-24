# Is this worth doing? A yes/no judgement wanted

## Situation
One engineer, new at a computer-vision company, has a 4-minute internal demo in a few days, among many short demos. The project: drop a soccer highlight video in, and get the kicker's 3D pose through the kick from the broadcast replay angles, live, in about one to two minutes. That works today end to end on two clips: shots cut, kick shots picked, contact frame found, cameras solved from pitch lines, 2D joints, a triangulated 3D body, and a short moving 3D sequence.

The 2D joints come from ViTPose+ huge running on the engineer's laptop, because it measured much better than the company's own stock keypoint model (RF-DETR keypoint, COCO-17) on hand-marked kick pictures: ankles a median 1.5% of body height off against 21%, and in 3D the kicking ankle 2 cm off against 80 cm.

The engineer also wants to show a fine-tuned version of the company's keypoint model, trained on kick pictures on the company's hosted training platform ("training the model and getting that right is huge"). Two hosted fine-tunes so far (203 pictures of two kicks, 50 epochs, 20 minutes each) are worse than the stock model on a held-out camera angle. Diagnostics so far: the labels are fine; no coordinate bug; the models fit their own training pictures but collapse on the unseen angle (the player is drawn narrow). Unknown: whether the hosted runs started from pretrained pose weights (the API reports "fromScratch: true"; the API refused the stock pose model as a starting checkpoint; it can only be chosen in the platform's web app).

## The thing in question
An assistant started, on its own judgement, a set of small diagnostic trainings on the engineer's laptop (an Apple laptop, no dedicated GPU) with the open-source version of the model: (a) load the pretrained keypoint weights into the 20-joint model and test before any training, (b) overfit 20 pictures, (c) run the 203-picture recipe locally while logging held-out joint error every epoch, (d) maybe one variant (lower backbone learning rate, or augmentation). Each run under about 40 minutes; about 2 minutes per epoch on this laptop. No cloud cost. It makes the laptop slow and hot, drains the battery, and slowed a rehearsal of the live demo from about 1 minute to 2. The engineer is about to work from a coffee shop on battery and asks why training is happening on the laptop at all.

Other things competing for the same days: making the live demo fast and reliable on a quiet machine and rehearsing it; a 40-picture hand-checked test set (13 minutes of the engineer's time); the 4-minute story; a larger label set (412 pictures with model-proposed joints already exist from seven clips).

## Questions
1. Is the local diagnostic training worth doing at all before the demo? Answer yes, no, or "only part of it", and say which part.
2. If yes: on the laptop now, on the laptop overnight while plugged in, or somewhere else (a cloud GPU, the platform's web app with the stock checkpoint chosen by hand)? What is the cheapest experiment that would actually settle "did the hosted runs start from pretrained pose weights"?
3. What is the realistic chance that a fine-tuned model beating the stock one on kick pictures exists in time for the demo, given ViTPose+ labels on about 400 pictures from seven clips are available? Is it worth pursuing for the demo, or better presented as "what we found and what the platform needs"?
4. What would you tell the engineer to do in the next 24 hours, in order?

Be blunt and concrete. Under 350 words.
