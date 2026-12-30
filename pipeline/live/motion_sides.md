# Left and right from all views over the whole window (step 7, `--sides window`; 2026-12-24)

**Verdict: this was the main thing wrong with RF-DETR in the motion, and it is mostly mended.** On Lamine Yamal, which neither model trained on, run C's 3D legs are no longer exchanged in any of three stored runs (before: 14, 14 and 31 of 46 instants), and the run that named the wrong foot now names the right one. Training c still has 5 exchanged instants (before: 12). ViTPose is equal or better on five clips; on Ronaldo a motion that was refused now passes as rough and is still wrong. (A second round is at the end: Ronaldo is mostly refused again, the bar is still not met.) **So the bar for the default is not clearly met. The default is unchanged (`--sides view`).**

## What it does

Before: jumps were taken out view by view, then left was said once. A view whose model is wrong for a stretch overruled its own right pictures.

Now (`sides.py`), for the legs and for the arms apart:
1. The old per-view step still links pictures to their neighbours. Its answer is only a starting point.
2. At each instant every view is either as it stands or exchanged: all combinations of the views. Each gives six 3D joints. Its cost: how far they miss the pictures (capped, so one bad view cannot win), limbs off their own length, and a little for each view that goes against its model's name.
3. Going from instant to instant costs what the 3D joints speed up or slow down. A leg that turns into the other one must change speed at once. The cheapest way through the window is taken, and the pictures are renamed by it.
4. Left is then said once for the window, as before (`name`). The flag "left is left" for a mirrored body is as before.
5. New flag: a stretch in which most views' own names disagree with the finished legs or arms is listed in `why` and in `sides.doubtful`.

It does not know which model drew the joints. It takes about 0.2 s with 4 views. The default gives the same events as before on 8 stored runs, times aside.

## Settings

Chosen before scoring, and **not changed after**. A test on made-up naming errors, on the motions of Pulisic, Serie A, De Bruyne and Bellingham (not Lamine Yamal), was run after the first real scores: wrong instants fell from 5.5 to 2.1 and, in a second set, from 3.3 to 1.7 a run. Other settings made little difference, except that a stricter limit on speeding up was worse. So the first ones stayed.

## Lamine Yamal, truth: left foot

Old and new use the **same stored answers**. "Exchanged" is against ViTPose's old motion. Person: the 3D legs on the pictures in which a person settled left and right.

| Run | foot, old / new | instants exchanged | person's pictures | drift, cm | verdict |
|---|---|---|---|---|---|
| ViTPose | left / left | reference / 0 | 9 of 9 / 9 of 9 | 3.4 / 3.5 | rough / rough |
| run C, 1 | left / left | **14 / 0** | 7 of 9 / 9 of 9 | 3.6 / 3.7 | rough / rough |
| run C, 1, from its own contact body | **right, wrong / left** | **31 / 0** | 3 of 9 / 8 of 9 (1 tie) | 4.3 / 3.5 | rough / rough |
| run C, 2 | left / left | **14 / 0** | 7 of 9 / 9 of 9 | 3.5 / 3.7 | rough / rough |
| c, 1 | left / left | **12 / 5** | 6 of 9 / 7 of 8 (1 tie) | 3.6 / 3.4 | rough / rough |
| c, 2 | left / left | **12 / 5** | 6 of 9 / 7 of 8 (1 tie) | 3.6 / 3.4 | rough / rough |

- The answers of the earlier fresh runs were not kept, so these are: run C's stored run from two contact bodies, one new run of run C and two new ones of c. All are kept now.
- c's two runs are nearly the same, so they count as about one.
- **Why c still fails:** in the last pictures, more than 0.15 s after contact, c itself names the legs the wrong way in 3 of the 4 views. The ankles are also lost for 4 instants just before. No flag is raised, because the views agree. With the right names given, c has 0 exchanged, so its pictures would allow it.

## The other clips

One stored run a model, from ViTPose's contact body. **Old / new.**

| Clip | model | verdict, instants | foot | fastest ankle, m/s | drift, cm | person's pictures |
|---|---|---|---|---|---|---|
| Pulisic (right), 2 views | ViTPose | rough 44 / same | right / right | 10.1 / 10.1 | 3.4 / 3.4 | none |
| | run C | rough 44 / same | right / right | 10.3 / 10.3 | 3.7 / 3.5 | |
| | c | rough 44 / same | right / right | 9.6 / 9.6 | 3.6 / 3.7 | |
| Ronaldo (right) | ViTPose | **refused / rough** 11 | left / left, **wrong** | 3.6 / none near contact | 6.2 / 6.1 | none / 1 of 1 |
| | run C | rough 8 / same | right / right | 8.3 / 8.3 | 5.7 / 6.8 | 1 of 1 / 1 of 1 |
| | c | rough 10 / same | right / right | 8.4 / 7.7 | 5.6 / 5.7 | 1 of 1 / 1 of 1 |
| Serie A | ViTPose | rough 37 / same | left / left | 15.4 / 15.5 | 3.5 / 3.6 | 4 of 4 / 4 of 4 |
| | run C | rough 37 / same | left / left | 14.8 / 14.5 | **3.9 / 4.9** | 4 of 4 / 4 of 4 |
| | c | rough 37 / same | left / left | 15.2 / 14.4 | **4.6 / 5.2** | 4 of 4 / 4 of 4 |
| Bellingham | ViTPose | rough 42 / same | right / right | 11.7 / 11.5 | 5.1 / 4.5 | **6 of 7 / 7 of 7** |
| | run C | rough 38 / same | right / right | 14.6 / 12.8 | 5.8 / 5.8 | 4 of 5 / 4 of 5 |
| | c | rough 38 / same | left / left | 11.6 / 11.6 | 5.9 / 5.9 | 4 of 5 / 4 of 5 |
| De Bruyne | ViTPose | rough 18 / same | right / right | 11.4 / 11.4 | 3.4 / 3.6 | **1 of 2 / 2 of 2** |
| | run C | rough 16 / same | left / left | 6.0 / 5.9 | 4.8 / 4.2 | 2 of 2 / 2 of 2 |
| | c | rough 17 / same | right / right | 11.4 / 11.4 | 5.6 / 3.7 | 2 of 2 / 1 of 1 |
| Vinícius | all | refused: one camera | | | | |

- **ViTPose's old motion was itself wrong in two places**, by the person's pictures: Bellingham at the start (3 instants) and De Bruyne at the end (3). The new way mends both. So on those clips "exchanged against ViTPose's old motion" is no measure of right and wrong.
- **Ronaldo, ViTPose:** more joints (82% against 73%) and less shaking, so it slips under the refusing limit. But the foot is still wrong and has no speed near contact. A refusal was the better answer.
- **Worse with ours on Serie A:** limbs hold their length less well, and run C's legs are exchanged in the very first instant. At the edge of the window an exchange costs little.
- c's wrong pictures on Bellingham and run C's are the same one, `yfb_1_00637`. Not mended.
- Both our models trained on other frames of these clips, Vinícius being validation.

## Pulisic against the hand-marked body

12 joints, cm; fastest ankle in truth 10.2 m/s. Old / new.

| Cameras | model | middle joint | 9 in 10 | kicking ankle, worst | instants without it | fastest, m/s |
|---|---|---|---|---|---|---|
| stored run, 2 views | ViTPose | 5.4 / 5.4 | 12.2 / 12.2 | 36 / 36 | 4 / 4 | 10.0 / 10.0 |
| | run C | 4.8 / 4.9 | 12.3 / 12.8 | 7 / 7 | 0 / 0 | 10.3 / 10.3 |
| | c | 5.1 / 5.0 | 12.0 / 11.8 | 8 / 8 | 3 / 3 | 9.6 / 9.6 |
| hand-solved, 5 views | ViTPose | 4.4 / 4.4 | 10.1 / 10.2 | 5 / 5 | 0 / 0 | 10.7 / 10.7 |
| | run C | 4.3 / 4.4 | 13.2 / 13.3 | 43 / 42 | 3 / 0 | **11.8 / 14.6** |
| | c | 4.7 / 4.6 | 11.9 / 11.7 | 8 / 8 | 0 / 0 | 10.5 / 10.5 |

Run C, 5 views: three instants that had no ankle now have a bad one, and the speed is further off.

## What naming can no longer fix

Measured by naming every picture from a known motion (ViTPose's on Lamine Yamal, the hand-marked body on Pulisic) and solving again. Mean distance of knees and ankles from ViTPose's, cm, Lamine Yamal:

| | old | new | perfect names | share of what is left that is not naming |
|---|---|---|---|---|
| run C, 3 runs | 20, 41, 20 | 5.8, 5.9, 5.7 | 5.9, 5.9, 5.7 | **all of it** |
| c, 2 runs | 19, 19 | 11.7, 11.7 | 5.5, 5.5 | about half |

So for run C on this clip, better naming has nothing more to give; the last 6 cm are where the joints are placed. They are differences from ViTPose, not proven errors. On Pulisic, perfect names change the middle joint by at most 0.3 cm. On Bellingham and De Bruyne this cannot be read, as the ViTPose motion used for naming is wrong in places.

## Can RF-DETR carry the motion now?

**On these clips, nearly: run C with `--sides window` is close to ViTPose, no longer broken.** Not yet better, and not proven:
- one unseen clip, whose three run C runs share two sets of answers;
- its limbs hold their length less well than ViTPose's on every clip: close on Lamine Yamal and Pulisic (0.1 to 0.3 cm more), 0.6 to 1.3 cm more on the others;
- it is slower (four calls a picture), and the toes still need the ViTPose service.
- c is not the better choice here, though it swaps fewer legs in single pictures.

## Limits

- Few pictures settled by a person, and they began as ViTPose's marks.
- When most views are wrong together for a stretch, this fails and does not notice.
- With two views there is little to decide by except the names.
- The hosted model had no time limit in these runs, so no picture went to ViTPose for want of time. In the chain, after 20 s, some do.
- 3,320 calls to Roboflow, none failed.

Repeat: `pipeline/live/motion_sides_check.py score` (asks nobody at Roboflow). What came next: the second round, below.

# Second round: can it become the default? (2026-12-24, later)

**Verdict: no, the bar is not met. One clip stands in the way: De Bruyne with ViTPose, where drift rises from 3.4 to 3.9 cm** (0.2 of it was there before this round). On the pictures a person settled, that same motion went from 1 of 2 right to 2 of 2, so the rise may not be a worse motion; by the letter of the bar it is worse. On the other clips ViTPose is equal or better, but for three differences of rounding size (below). Ronaldo with ViTPose is refused again when it starts from ViTPose's contact body, as in the table. In the default chain, which starts from stock RF-DETR's, it is not ("Ronaldo in the whole chain", below). The default stays `view`.

For RF-DETR the round is mixed: Serie A is mended, **Ronaldo is lost** (rough before, now refused), and c still exchanges the legs at the end of Lamine Yamal, now with a flag.

The tables use only stored answers. Two runs of the whole chain on Ronaldo asked stock RF-DETR for the contact joints again, an estimated 32 calls at most. "First" is `--sides window` as above, "now" is with all changes. Default (`view`): the same 24 motions as before, times aside (in one, two notes stand in the other order).

## The steps, each alone

| Step | What it does | Result alone |
|---|---|---|
| a. Refuse | No speed of 3 m/s or more at the kicking ankle near contact: refused | Ronaldo with ViTPose (0.0 m/s) is refused again. The slowest other motion had 5.8, so none is refused by mistake |
| b. Edge | The first and last change of speed count twice | **No use.** Made-up errors: no change. Serie A's first instant: still exchanged. c on Lamine Yamal: still 5. On Ronaldo c got worse (right foot to left) |
| c. Flag | Knee or ankle lost for 2 instants or more, and a view exchanged there | Raised on c's Lamine Yamal (0.10 to 0.22 s, the right place), on De Bruyne with all three models, and on run C's hand-solved Pulisic, where nothing is exchanged: 1 false alarm |
| d. Hips apart from knees and ankles (not asked for) | See below | Serie A mended, Ronaldo with RF-DETR lost |

**Why step d.** The first round exchanged a whole leg at a time. But RF-DETR often names the hips right and the knees and ankles wrong in the same picture (c's Lamine Yamal shots 1 and 8 at the end; run C's shots 6 and 8). Then no choice was right. Now a view may be exchanged in part, at a cost of 0.2 per instant. The same for the shoulders against elbows and wrists.

The cost was chosen on made-up errors, not on Lamine Yamal, before scoring real clips. Wrong instants a run, on fresh made-up errors: whole legs exchanged 1.56 to 1.39; knees and ankles only **6.59 to 1.67**. Its time: about 0.5 s with 4 views (0.2 before).

## c at the end of Lamine Yamal: could anything reveal it?

**Not reliably.** Measured by forcing the right reading and comparing costs:
- **Pictures and names:** 126 for the right reading, 128 for the wrong one. No help.
- **Speed:** 56 against 59. No help: ankles are lost in between.
- **Limb lengths:** they favour the *wrong* reading (32 against 15). On the way there c's marks tear the left shin to about 60 cm (true: 40).
- **Knees not crossed:** true in every instant of the other clips, but false exactly here: his knees do cross after the kick, by up to 5 cm. This rule would confirm the error.
- **The ball's path and the contact body** say nothing 0.17 s after contact (reasoned, not tested).

Letting the hips differ (step d) was the simplest cue to try. At 0.2 it does not mend it. At 0.1 it does (0 exchanged, 8 of 9), but then c names the wrong foot on Ronaldo. That is a coin toss, so the setting was not moved. What is left is the flag.

## Serie A

Two causes, and **step b fixes neither**:
- *Legs, first instant (run C):* in the first picture shot 3 has the hips the wrong way round and shots 0 and 9 the knees and ankles. Exchanged whole, no state fitted. Step d mends it.
- *Drift:* it came from the arms, not the legs (solving the legs alone gave 3.9, the arms alone 4.9). In the first 9 instants shots 0 and 9 were exchanged as whole arms, which pulled the left elbow away (upper arm 34 to 43 cm, usually 25). Step d brings run C from 4.9 to 4.3 (default 3.9) and c from 5.2 to 4.0 (default 4.6).

## Full table: default / first / now

"X": instants exchanged against ViTPose's default motion, which is itself wrong at Bellingham's start and De Bruyne's end. Person: pictures a person settled. Drift in cm.

| Clip | Model | verdict | foot | X | person | drift |
|---|---|---|---|---|---|---|
| **Lamine Yamal** | ViTPose | rough, all | left, right | 0 / 0 / 0 | 9 of 9, all | 3.4 / 3.5 / 3.4 |
| | run C | rough, all | left, right | 14 / 0 / 0 | 7 / 9 / 9 of 9 | 3.6 / 3.7 / 3.9 |
| | run C, own contact body | rough, all | **wrong** / right / right | 31 / 0 / 0 | 3 / 8 / 8 of 9 | 4.3 / 3.5 / 4.1 |
| | c | rough, all | left, right | 12 / 5 / 5 | 6 of 9 / 7 of 8 / 7 of 8 | 3.6 / 3.4 / 3.5 |
| Pulisic | ViTPose | rough, all | right, right | 0 / 0 / 0 | none | 3.4 / 3.4 / 3.3 |
| | run C | rough, all | right, right | 0 / 0 / 0 | none | 3.7 / 3.5 / 3.5 |
| | c | rough, all | right, right | 0 / 0 / 0 | none | 3.6 / 3.7 / 3.7 |
| Ronaldo | ViTPose | refused / **rough** / refused | none / wrong / none | none | none / 1 of 1 / none | 6.2 / 6.1 / 6.1 |
| | run C | rough / rough / **refused** | right / right / none | none | 1 of 1 / 1 of 1 / none | 5.7 / 6.8 / 8.0 |
| | c | rough / rough / **refused** | right / right / none | none | 1 of 1 / 1 of 1 / none | 5.6 / 5.7 / 7.1 |
| Serie A | ViTPose | rough, all | left | 0 / 0 / 0 | 4 of 4, all | 3.5 / 3.6 / 3.4 |
| | run C | rough, all | left | 0 / 1 / 0 | 4 of 4, all | 3.9 / 4.9 / 4.3 |
| | c | rough, all | left | 0 / 0 / 0 | 4 of 4, all | 4.6 / 5.2 / 4.0 |
| Bellingham | ViTPose | rough, all | right | 0 / 3 / 3 | 6 / 7 / 7 of 7 | 5.1 / 4.5 / 4.5 |
| | run C | rough, all | right | 1 / 1 / 1 | 4 of 5, all | 5.8 / 5.8 / 5.7 |
| | c | rough, all | left | 0 / 0 / 0 | 4 / 4 / 5 of 5 | 5.9 / 5.9 / 5.8 |
| De Bruyne | ViTPose | rough, all | right | 0 / 3 / 3 | 1 / 2 / 2 of 2 | **3.4 / 3.6 / 3.9** |
| | run C | rough, all | left | 3 / 3 / 3 | 2 of 2, all | 4.8 / 4.2 / 3.0 |
| | c | rough, all | right | 3 / 1 / 3 | 2 of 2 / 1 of 1 / 2 of 2 | 5.6 / 3.7 / 4.5 |
| Vinícius | all | refused: one camera | | | | |

The kicking foot is checked against truth on Lamine Yamal, Pulisic and Ronaldo only.

**Pulisic against the hand-marked body**, default / now: middle joint, 9 in 10, cm.

| | 2 views | 5 hand-solved views |
|---|---|---|
| ViTPose | 5.4 / 5.3, 12.2 / 12.1 | 4.4 / 4.4, 10.1 / 10.2 |
| run C | 4.8 / 4.9, 12.3 / 12.8 | 4.3 / 4.3, 13.2 / 12.8 |
| c | 5.1 / 5.0, 12.0 / 11.8 | 4.7 / 4.6, 11.9 / 11.9 |

**The bar for ViTPose, by the letter.** Worse: De Bruyne's drift (+0.5 cm, 18 instants). Of rounding size: 9 in 10 on the hand-solved Pulisic (+0.1 cm), joints found on Pulisic (97 to 96 %) and the top speeds of Lamine Yamal and Bellingham (0.2 m/s). Nothing else.

**Ronaldo in the whole chain** (`run.py`, ViTPose motion, default / now; one run each):

| Contact body from | default | now |
|---|---|---|
| ViTPose | refused, 11 instants | refused, 11 instants |
| stock RF-DETR (the chain's default) | refused, 6 instants, left foot (wrong) | **rough**, 6 instants, right foot (right), 7.4 m/s |

The last one names the right foot, but the flag covers its whole length: most views' own names say the opposite. Whether its legs are right was not checked against pictures. So a refused motion can still become a doubtful rough one. This too stands against the default.

**How firm is it?** With the part cost anywhere from 0.1 to 0.4 and the edge from 1 to 3, ViTPose keeps its foot and its exchanged instants on every clip. RF-DETR on Ronaldo does not: the foot flips with the setting. That motion is 6 to 10 instants from 2 or 3 views. Refusing it is safe, but it is a loss.

## Also mended

- **A slow view could end the whole motion.** If the background following had stopped on one side, asking for pictures further out raised `picture -33 is missing`, and the chain said "refused". Reproduced on Bellingham's stored run with c, by making shot 3 stop at -30. Now the motion goes on with the pictures it has: Bellingham, rough, 38 instants, as without the stop. This changes the default too, but only where it failed before: none of the stored motions here.
- All exchanging of joints now goes through `Track.swap`, so anything kept per joint has one place to be exchanged.

Settings are in `sides.py`; `SPLIT = None, EDGE = 1.0` gives the first round's naming.

# Two identical trainings on Lamine Yamal: c and c4 (2026-12-24)

**Verdict: they differ as much as any two models here. c4 has no exchanged instant, even with `view`; c has 12 with `view` and 5 with `window`.** So one training's count of exchanged instants on this clip does not rank a recipe.

c4 (`kick-pose-v10-2-rfdetr-keypoint-two-stage-t4`) is c's training repeated with nothing changed. All start from ViTPose's contact body; `view` / `window`. Every row: rough, 46 instants, left foot (right).

| Model | instants exchanged | person's pictures | drift, cm | ankles from ViTPose's, `window`: middle / 9 in 10, cm | single pictures with ankles named the other way, of 93 |
|---|---|---|---|---|---|
| ViTPose | 0 / 0 | 9 of 9 / 9 of 9 | 3.4 / 3.4 | reference | reference |
| run C | 14 / 0 | 7 of 9 / 9 of 9 | 3.6 / 3.9 | 4.1 / 11.6 | 18 |
| c | 12 / 5 | 6 of 9 / 7 of 8 | 3.6 / 3.5 | 4.2 / 72.9 | 15 |
| **c4** | **0 / 0** | 9 of 9 / 9 of 9 | 3.6 / 3.5 | 4.2 / 17.5 | 15 |

- c and c4 name the ankles the other way in the **same number of pictures**, 15. In c, four of them (two in shot 1, two in shot 8) fall in the last pictures, where shot 6 is wrong too, so most views agree on the error. In c4 they do not coincide.
- With perfect names all three have 0, and the 9-in-10 ankle is 12 cm (run C), 16 (c) and 18 (c4) from ViTPose's.
- Asking a model twice tells nothing about this: both runs of c4 give the same table, as did both of c. Only another training does.

Any hosted model with the same 17 joints: `run.py --motion-model workspace/model`, or `motion_sides_check.py record NAME=workspace/model 1 yamal`, then `score --only NAME yamal`.
