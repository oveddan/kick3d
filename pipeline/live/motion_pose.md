# The motion (step 7) on our own model instead of ViTPose (2026-12-24)

*Everything here is with left and right settled view by view. What `--sides window` changes: `motion_sides.md`.*

**Verdict: it works, but keep ViTPose for the motion, also with `--pose ours`.** The sequence handling does not reliably absorb our model's leg swaps. On Lamine Yamal, the only clip it never saw, the legs were exchanged for part of the kick in all three runs, and one run named the wrong kicking foot. ViTPose did neither in its two runs. On Pulisic, which it trained on, ours is as good as ViTPose. It is also slower on nearly every clip.

- Switch: `--motion-pose vitpose|ours`, default `vitpose`, independent of `--pose`. "Ours" is run C (`training/pose_finetunes/v7`), hosted at Roboflow.
- **Toes still come from the ViTPose whole-body service**; run C has none. So the ViTPose service must run either way. The event says so in `motion_pose`.
- **The default is unchanged:** on 8 stored runs every event is the same before and after this change, times aside.

**Unfair in our favour:** run C trained on other frames of Pulisic, Ronaldo, Serie A, Bellingham and De Bruyne; Vinícius was its validation clip. **Only Lamine Yamal is unseen.**

## One row per clip

Each cell: **ViTPose / ours**, from the same stored run. The motion also depends on the contact body it starts from, so each clip has two rows: started from ViTPose's contact body, and from ours. "Ankles apart" is between the two models' 3D ankles: middle / 9 in 10, cm.

| Clip | contact body | verdict, instants | kicking foot | fastest ankle, m/s | limb drift, cm | ankles apart | knees apart | seconds | calls |
|---|---|---|---|---|---|---|---|---|---|
| **Lamine Yamal (unseen)**, left | ViTPose | rough 46 / rough 46 | left / left | 14.4 / 15.0 | 3.4 / 3.6 | 8 / **84** | 6 / 40 | 15 / 24 | 480 |
| | ours | rough 46 / rough 46 | left / **right, wrong** | 13.9 / 16.2 | 3.3 / 4.3 | **43 / 110** | 32 / 61 | 18 / 24 | 480 |
| Pulisic, right | ViTPose | rough 44 / rough 44 | right / right | 10.1 / 10.3 | 3.4 / 3.7 | 1 / 4 | 2 / 5 | 6 / 16 | 192 |
| | ours | rough 44 / rough 44 | right / right | 6.8 / 10.5 | 3.4 / 3.9 | 1 / 3 | 2 / 5 | 6 / 16 | 192 |
| Ronaldo, right | ViTPose | refused / rough 8 | **left, wrong** / right | 3.6 / 8.3 | 6.2 / 5.7 | no shared instants | | 12 / 12 | 252 |
| | ours | rough 12 / refused | right / **left, wrong** | 8.3 / 0.0 | 6.7 / 2.6 | no shared instants | | 12 / 19 | 304 |
| Serie A, no truth | ViTPose | rough 37 / rough 37 | left / left | 15.4 / 14.8 | 3.5 / 3.9 | 2 / 6 | 2 / 6 | 11 / 19 | 352 |
| | ours | rough 37 / rough 37 | left / left | 13.7 / 15.7 | 4.1 / 4.6 | 4 / 8 | 4 / 10 | 10 / 19 | 352 |
| Bellingham, no truth | ViTPose | rough 42 / rough 38 | right / right | 11.7 / 14.6 | 5.1 / 5.8 | 5 / 43 | 9 / 27 | 9 / 21 | 288 |
| | ours | rough 41 / **refused** | right / left | 9.8 / 32.4 | 6.0 / 2.5 | no shared instants | | 13 / **45** | 364 |
| De Bruyne, no truth | ViTPose | rough 18 / rough 16 | right / left | 11.4 / 6.0 | 3.4 / 4.8 | 7 / 86 | 5 / 44 | 11 / 15 | 240 |
| | ours | rough 19 / rough 18 | left / right | 9.1 / 7.7 | 3.9 / 4.0 | 9 / 24 | 4 / 35 | 21 / 16 | 240 |
| Vinícius | both | refused / refused | none | | | | | | 0 |

- **Nothing is "good" with either model.** Rough is mostly limbs that change length, plus shaking (Ronaldo, De Bruyne) and too few views (Bellingham, Ronaldo).
- **Refused:** Vinícius has one camera, so no 3D. Ronaldo came out too short. Bellingham from our body lost a view that did not fit, then the 20 s ran out: 153 of its 244 pictures went to ViTPose.
- **Ronaldo and De Bruyne decide nothing.** ViTPose alone also changes its foot there when the contact body changes.

## Left and right

**Against a person.** In some pictures a person has settled which leg is which (`training/labels/track_check`). The finished 3D legs are drawn into those pictures: does the left leg lie on his left?

| Clip | ViTPose, both starts | ours, both starts |
|---|---|---|
| **Lamine Yamal** | **18 of 18** | **10 of 18**; 8 of 9 in a third run |
| Serie A | 8 of 9 | 8 of 9 |
| Bellingham | 11 of 12 | 4 of 5 (one run refused) |
| De Bruyne | 3 of 4 | 3 of 4 |
| Ronaldo | 1 of 1 | 1 of 1 |
| Pulisic | no such pictures in these views | |

The person started from ViTPose's own marks and changed no leg on Yamal. That favours ViTPose. Few pictures, and pictures of one run are not independent.

**What the handling did.** `steady` = pictures whose legs it exchanged, per view; `name` = views whose legs ended up renamed.

| Clip (start: ViTPose body; ours) | steady, ViTPose | steady, ours | renamed, ViTPose | renamed, ours |
|---|---|---|---|---|
| **Lamine Yamal**, shots 1, 4, 6, 8 | 0,0,4,0; 0,0,5,0 | 0,0,3,2; 0,0,2,2 | 0; 0 | 0; **2** |
| Pulisic, shots 7, 8 | 0,2; 0,3 | 0,1; 0,3 | 0; 0 | 0; 0 |
| Ronaldo, shots 0, 4, 8 | 6,2,0; 3,1,0 | 2,2,1; 2,2,1 | 0; 0 | 0; 1 |
| Serie A, shots 0, 2, 3 or 6, 9 | 1,0,2,5; 1,0,0,5 | 0,2,1,5; 0,2,1,6 | 0; 0 | 0; 0 |
| Bellingham, shots 1, 2, 3 | 4,2,0; 4,7,- | 4,0,-; -,0,0 | 1; 0 | 0; 1 |
| De Bruyne, shots 0, 4, 9 | 1,3,1; 6,4,1 | 1,3,1; 1,3,2 | 0; 0 | 0; 0 |

Arms: Ronaldo's shot 0 or 4 was renamed in every run but not on any other clip.

**What went wrong on Lamine Yamal**, measured by comparing the 3D legs with ViTPose's at each instant:
- Run 1 (ViTPose's body): legs right up to contact, exchanged from about 0.03 s after it. Foot named left.
- Run 2 (our body): exchanged from the start until contact, right afterwards. Foot named right, which is wrong.
- Run 3 (our body again, asked afresh): exchanged for the first 11 of 46 instants. Foot named left.
- The person's pictures confirm the exchange in runs 1 and 2. In run 3 none falls in those first 11 instants, so there it rests on ViTPose alone; its one miss there is a tie (22 px either way).
- Same settings in runs 2 and 3, opposite feet. The hosted answers are not repeatable: 7 of 24 crops asked twice came back 1 to 4 px different. The code itself repeats exactly on stored answers.
- Inferred then; a replay found more, see the last section: `steady` only sees a jump. When the legs pass each other the wrong path is as smooth as the right one, so the cross goes through. `name` then says left once for the whole window, which cannot mend legs that cross in the middle.

## Pulisic against the hand-marked 3D body

12 joints, cm. Run C trained on this kick, and the hand-marked body is itself an estimate. **ViTPose / ours.** Fastest ankle in truth: 10.2 m/s.

| Cameras | contact body | middle joint | 9 in 10 | kicking ankle, middle | kicking ankle, worst | instants without it | fastest, m/s |
|---|---|---|---|---|---|---|---|
| stored run, 2 views | ViTPose | 5.4 / 4.8 | 12 / 12 | 3.5 / 3.7 | 36 / **7** | 4 / **0** | 10.0 / 10.3 |
| | ours | 5.5 / 4.7 | 13 / 12 | 3.3 / 3.7 | 36 / **8** | 5 / **0** | **6.8** / 10.5 |
| hand-solved, 5 views (part ViTPose, see below) | ViTPose | 4.4 / 4.4 | 10 / 12 | 2.4 / 2.1 | **5** / 43 | 0 / 3 | 10.7 / 11.7 |
| | ours | 4.4 / 4.5 | 10 / 12 | 1.9 / 2.1 | 28 / 15 | 2 / 1 | 11.8 / 10.4 |
| hand-solved, true times | ViTPose | 4.5 / 4.1 | 10 / 12 | 2.4 / 2.0 | 13 / 9 | 0 / 0 | 10.6 / 10.8 |
| | ours | 4.4 / 4.0 | 10 / 11 | 2.1 / 1.9 | 21 / 8 | 4 / 5 | 9.1 / 11.3 |

With two views ours keeps the kicking ankle better. With five they are level. In the "hand-solved, 5 views" rows 38 of 116 and 47 of 119 pictures came from ViTPose, because the 20 s ran out.

## Calls, time and who is picked

- Four calls a picture (upright and three quarter turns), up to 32 at once, both directions from contact side by side. Each direction must still go picture by picture, because the box comes from the picture before. That is why it is slow.
- **After 20 s from the start of the step, or if a call fails twice, or nobody is found, that picture goes to ViTPose.** The event counts calls, failures and such pictures, with the reason. Checked: with no time, and with no helper answering, all 48 Pulisic pictures went to ViTPose and the joints equal the default's.
- In the first runs 60 of 5,349 answers asked for failed, all on Pulisic with 5 views. Ronaldo had 4 and 9 pictures with nobody found.
- The person rule is the one the motion already had: whoever carries on best from the picture before. Another than the model's best-ranked answer was taken in 10 to 11 of 120 pictures on Yamal and 14 to 15 of 48 on Pulisic. That can be another turn of the same man, not another man. If none fits the picture is rejected (0 on Yamal and Pulisic, up to 16 on Ronaldo), and the view stops after several in a row.
- The full command on stored runs: Pulisic 16.8 s, 192 calls; Yamal with `--pose ours` too, 24.9 s, 480 calls.

## Limits

- One unseen clip, three runs of ours on it. No run is a sure thing, since the hosted answers move a little.
- ViTPose misses fewer legs here partly because the person's marks began as ViTPose's.
- Seconds are one run each on a shared machine, with another job using Roboflow.
- Only stored runs were used, no full paid run.
- No setting was changed after seeing scores. The person threshold (0.05), the 20 s and the 32 calls were chosen before. The two starting bodies, the third Yamal run and the check against the person's pictures were added after the first results.
- One fix was made during the measuring: a flag that could not be written into the event stopped the run on Ronaldo. It changed no joint.
- To revisit: a later training (`training/pose_finetunes/v10`, c) had no leg swaps on the Yamal pictures, against run C's 2 of 25, but it is one training. Tried since: last section.

Repeat: `pipeline/live/motion_pose_check.py` (all clips), then `pipeline/live/motion_pose_check.py --person`.

# The same with training c (added later on 2026-12-24)

**Verdict: c does not cure it. On Lamine Yamal its 3D legs are exchanged mid-kick in three runs of three, like run C's.** Three runs each cannot show that c is better or worse than run C. ViTPose stays.

Switch: `--motion-pose ours-c` (`training/pose_finetunes/v10`, training c). `vitpose` stays the default and `ours` is still run C. After the change, 8 stored runs give the same default events as before, times aside.

## Lamine Yamal, unseen by both, truth: left foot

All from ViTPose's contact body, with nothing changed between runs. Run C's run 1 is the earlier one; the other five are new and were taken in turn. "Exchanged" is against the ViTPose motion from the same body.

| Run | foot | instants with legs exchanged | where | legs right, person's pictures | views renamed (legs) | drift, cm | seconds |
|---|---|---|---|---|---|---|---|
| ViTPose | left | reference | | 9 of 9 | 0 | 3.4 | 15 |
| run C, 1 | left | 14 of 46 | the end, from just after contact | 7 of 9 | 0 | 3.6 | 24 |
| run C, 2 | left | 11 of 45 | the start | 9 of 9 (none falls in the start) | 2 | 3.4 | 25 |
| run C, 3 | left | 14 of 46 | the end | 7 of 9 | 0 | 3.4 | 25 |
| c, 1 | left | 12 of 46, 3 more unknown | the end | 6 of 9 | 0 | 3.7 | 24 |
| c, 2 | left | 12 of 46, 3 more unknown | the end | 6 of 9 | 0 | 3.6 | 25 |
| c, 3 | left | 12 of 46, 3 more unknown | the end | 6 of 9 | 0 | 3.7 | 26 |

- All seven name the foot correctly. The foot's speed is read up to contact, so an exchange after contact does not show in it.
- c's extra miss (`yamal_6_03067`) is a tie, 18 px either way. Without that picture c has 6 of 8 each time, run C 6, 8 and 6.
- `yamal_8_03741` and `yamal_1_00742` are exchanged in every c run, by 49 and 119 px: not ties. c named the first one correctly when shown the single picture (`training/pose_finetunes/v10/README.md`).
- c repeats itself closely, so its three runs are nearly one test, not three. Run C varies between two outcomes.
- ViTPose is favoured, as before: the person's marks began as its own.

## Where it goes wrong

Measured for run C only, by replaying its run 1 from stored answers (no calls). In shot 8, from just after contact, **the model itself names the legs the wrong way round in 6 of the last 8 pictures. `steady` then exchanges the other 2 to agree with them.** So the handling did its job, no jumps, and made a mostly wrong stretch wholly wrong. Wrong is judged against ViTPose's names; the person's picture there agrees with ViTPose.

- The other views used (shots 1, 4 and 6) have the legs mostly right after contact, yet the 3D legs still cross. So following the legs in 3D plays a part too. Not looked into.
- Inferred for c: the same. `steady` also exchanged 2 pictures of shot 8 there, but c's single answers were not kept.

## The other clips, one run each

From ViTPose's contact body. **run C (earlier) / c.** c trained on other frames of the first five; Vinícius was in its validation set.

| Clip | verdict, instants | foot | fastest ankle, m/s | drift, cm | instants exchanged | seconds | pictures from ViTPose |
|---|---|---|---|---|---|---|---|
| Pulisic (truth right) | rough 44 / rough 44 | right / right | 10.3 / 9.6 | 3.7 / 3.6 | 0 / 0 | 16 / 24 | 0 / 3 of 48 |
| Ronaldo (truth right) | rough 8 / refused | right / right | 8.3 / 8.4 | 5.7 / 7.0 | no shared instants | 12 / 23 | 4 / 8 of 63 |
| Serie A | rough 37 / rough 37 | left / left | 14.8 / 15.2 | 3.9 / 4.6 | 0 / 0 | 19 / 27 | 0 / 1 of 88 |
| Bellingham | rough 38 / **refused** | right / left | 14.6 / 25.7 | 5.8 / 6.4 | 1 / no shared instants | 21 / 53 | 0 / **201 of 245** |
| De Bruyne | rough 16 / rough 17 | left / left | 6.0 / 6.4 | 4.8 / 4.4 | 3 / 0 (9 of 17 unknown) | 15 / 20 | 0 / 0 of 60 |
| Vinícius | refused / refused | none | | | | | 0 / 0 |

- **Bellingham says nothing about c:** the 20 s ran out and most pictures are ViTPose's.
- Pulisic against the hand-marked body: middle joint 4.8 / 5.1 cm, kicking ankle at worst 7 / 8 cm, instants without it 0 / 3.
- c's longer times come with calls that failed or ran out of time, on a service shared with a training job. They are not a property of c.
- One run each, so small differences mean nothing.

3,608 calls, 29 of them failed. No setting was changed. Repeat: `pipeline/live/motion_pose_check.py --fresh ours-c 1 [clip ...]`, then `--person`.
