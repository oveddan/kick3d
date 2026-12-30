# Which model draws the joints: ViTPose, stock RF-DETR, or our fine-tune (2026-12-23)

**Verdict: show our fine-tune as a switch; keep ViTPose as the demo default.** Ours is clearly better than stock RF-DETR and steadier than ViTPose on Lamine Yamal, the only clip it never saw. But ViTPose is better or equal on Ronaldo, Serie A and Bellingham, takes about half the time or less, and gives a cleaner kicking foot around contact on Pulisic.

- `--pose ours`: RF-DETR Pose, COCO's 17 joints, hosted at Roboflow (`training/pose_finetunes/v7`, run C).
- **What it does not do:** toes always come from the local ViTPose service, and so do all joints of the motion (step 7) unless `--motion-pose ours` is given. That was measured on 2026-12-24 and is not the default: on Lamine Yamal the legs cross (`motion_pose.md`). `--pose` changes the joints and the 3D body at contact, and the body the motion starts from. The demo needs the ViTPose service either way.

**Unfair in our favour:** run C trained on pictures from Pulisic, Ronaldo, Serie A, Bellingham and De Bruyne, with Vinícius as validation. **Only Lamine Yamal is unseen.** ViTPose was trained on none of them. Our labels came largely from ViTPose, so agreeing with it proves little.

## One replay per stored run

`--from-run ... --sequence --no-ball`. No outside model was asked again. Each cell: **ViTPose / ours / stock**. "Miss" is the middle over the views of each view's middle miss, % of his height. "Renamed" is the number of views whose left and right the 3D step had to change. "Drift" is the mean change in limb length during the motion. "Joints" is the seconds for the whole step, toes included.

| Clip | cameras | views used | body at contact | miss, % | renamed | motion: verdict, instants | drift, cm | kicking foot | joints, s |
|---|---|---|---|---|---|---|---|---|---|
| Lamine Yamal (unseen) | 5 | 5 / 5 / 5 | rough / **good** / good | 2.7 / 2.7 / 3.0 | 1 / 0 / 2 | rough 46 / rough 46 / rough 46 | 3.1 / 3.5 / 3.6 | left, all | 0.8 / 1.6 / 1.5 |
| Pulisic | 2 | 2 / 2 / 2 | rough / rough / rough | 1.6 / 1.8 / 2.5 | 0 / 0 / 1 | rough 44 / rough 44 / rough 44 | 3.4 / 3.4 / 3.2 | right, all (correct) | 0.4 / 1.0 / 1.3 |
| Ronaldo | 4 | 4 / 4 / 4 | good / good / rough | 2.9 / 2.6 / 3.0 | 0 / 0 / 2 | refused, all | not usable | left, all (wrong: it is right) | 0.6 / 1.6 / 1.7 |
| Serie A | 4 | 4 / 4 / 4 | **good** / rough / rough | 2.6 / 3.2 / 2.6 | 0 / 0 / 1 | rough 38 / rough 38 / rough 38 | 4.0 / 4.1 / 3.7 | left, all (no truth) | 0.7 / 2.1 / 1.5 |
| Bellingham, run 1 | 3 | 3 / **2** / 3 | rough / rough / rough | 1.6 / 1.3 / 1.8 | 1 / 0 / 1 | rough 42 / rough 41 / rough 42 | 5.1 / 6.0 / 5.1 | right, all (no truth) | 0.5 / 1.4 / 1.5 |
| De Bruyne, run 1 | 1 | none | refused, all | | | refused, all | | none | 0.2 / 1.1 / 1.0 |
| Vinícius, run 1 | 0 | none | refused, all | | | refused, all | | none | not run |

- De Bruyne and Vinícius say nothing about the models: 3D needs two cameras. The Vinícius retry has one camera; each model found him there. Serie A, Bellingham, De Bruyne and Vinícius lost shots to the credit problem (`all_clips.md`).
- A low miss does not prove a right body: with two views almost anything fits.
- **Ronaldo's motion is fragile whichever model is used.** Last night's live run gave 9 rough instants and the right foot. Replayed from its saved JPEG pictures, with the same ViTPose, it is refused and names the left foot.

## The same with the box moved a little

One replay is luck: a small change of the kicker's box can flip the verdict. So the contact body was solved 10 times per clip, once with the stored box and 9 times with its edges moved at random by up to 5%, the same moves for each model. ViTPose / ours / stock:

| Clip | "good" out of 10 | wobble of a joint, cm | what stands out |
|---|---|---|---|
| Lamine Yamal (unseen) | 2 / **10** / 1 | 0.8 / 0.6 / 2.4 | ours never needed a left or right change; ViTPose did every time |
| Ronaldo | **10** / 7 / 0 | 0.8 / 1.5 / 4.0 | |
| Serie A | **5** / 1 / 0 | 1.0 / 0.6 / 3.7 | ours: forearms of unlike length in the stored replay |
| Bellingham | 0 / 0 / 0 | 2.8 / 5.2 / 10.7 | ours loses a view in 4 of 10 |
| Pulisic, 2 cameras | 0 / 0 / 0 | 1.8 / 2.3 / 5.4 | never "good" with fewer than 3 views |
| Pulisic, 5 hand-solved cameras | 1 / **6** / 0 | 1.2 / 2.1 / 8.3 | ViTPose marks the right wrist or another joint doubtful; stock was refused once |

## Against the hand-marked Pulisic body

Pulisic's kick is in our training pictures. The hand-marked body is itself an estimate.

| 12 joints, cm | ViTPose | ours | stock |
|---|---|---|---|
| hand-solved cameras, 5 views, 10 boxes: middle joint, range over boxes | 3.9 to 5.2 | 3.1 to 7.0 | 6 to 31, one refused |
| worst joint, range over boxes | 11 to 30 | 13 to 42 | 79 to 103 |
| kicking (right) ankle, range over boxes | **2 to 4** | 3 to 8 | 75 to 103 |
| motion from that body: middle joint | 4.4 | 4.4 | 4.5 |
| motion: kicking ankle, middle / worst | 2.4 / **5** | 1.9 / 28 | 2.1 / 6 |
| motion: instants without the kicking ankle | **0** | 2 | 4 |
| motion: fastest kicking ankle, m/s (truth 10.2) | **10.7** | 11.8 | 8.5 |
| stored run, 2 views: middle joint | 8.6 | 8.1 | 12.6 |
| stored run: fastest kicking ankle, m/s | **10.1** | 6.8 | 10.0 |

With our model the stored run's contact body has no kicking ankle in the replay (the two views disagree on it), and the foot speed comes out a third too low.

## Speed

Ours takes 1.0 to 2.1 s for a clip's joints, ViTPose 0.4 to 0.8 s, both with toes and all views at once. Ours asks the hosted model four times a view (upright and three quarter turns) over the network. Times are one run each on a shared machine.

## Limits

- One unseen clip. "Steadier on an unseen clip" rests on Lamine Yamal alone, where there is no 3D truth: "good" is the chain's own check.
- Ours gives nearly every body joint a confidence of 1.00, hidden ones too, so the 3D step cannot weigh doubtful joints down. ViTPose's vary.
- The person threshold is 0.05 (stock 0.10). The right man scored 0.54 to 0.90 in these runs, so the low threshold was not needed here.
- If the hosted model does not answer, stock RF-DETR is used and the `joints` event says so.
- The page and the model choice were tested with stored events. No full paid run was made with `--pose ours`.
- To revisit: score it on a second unseen clip. Ours inside the motion has been tried since: `motion_pose.md`.
