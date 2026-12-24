# Left and right from all views over the whole window (step 7, `--sides window`; 2026-12-24)

**Verdict: this was the main thing wrong with RF-DETR in the motion, and it is mostly mended.** On Lamine Yamal, which neither model trained on, run C's 3D legs are no longer exchanged in any of three stored runs (before: 14, 14 and 31 of 46 instants), and the run that named the wrong foot now names the right one. Training c still has 5 exchanged instants (before: 12). ViTPose is equal or better on five clips; on Ronaldo a motion that was refused now passes as rough and is still wrong. **So the bar for the default is not clearly met. The default is unchanged (`--sides view`).**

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

Repeat: `live/motion_sides_check.py score` (asks nobody at Roboflow). Possible next: refuse a motion whose kicking foot has no speed near contact; make an exchange at the edge of the window cost more; flag a cross that falls where the ankles are lost.
