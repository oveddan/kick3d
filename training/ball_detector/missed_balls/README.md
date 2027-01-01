# Ball detector round 3: missed balls

**Not adopted.** Counting the match ball alone, the new model (version 3) finds more on the clips it was trained on and fewer on
Lamine Yamal's, which it never saw. It also takes more spare balls. The pipeline stays on version 2. A training set without spare
balls is built and the commands to train on it are written; nothing of it is uploaded or trained yet.

## The match ball alone

The pipeline takes the surest find for the match ball, so each match ball is counted by what the surest find is on, at cut-off 0.5:
**found / missed / a spare ball taken instead / false find** (`scores.json`, `match_and_spare_apart`).

| Pictures | Match balls | Version 2 (current) | Version 3 (new) |
|---|---|---|---|
| Lamine Yamal, never trained on | 126 | 107 / 17 / 0 / 2 | 101 / 23 / 0 / 2 |
| Pulisic front view, never trained on | 41 | 37 / 3 / 0 / 1 | 37 / 4 / 0 / 0 |
| Pulisic live view | 41 | 32 / 4 / 5 / 0 | 32 / 3 / 6 / 0 |
| Pulisic side view | 41 | 26 / 1 / 14 / 0 | 34 / 1 / 6 / 0 |
| At contact, 5 other clips | 34 | 33 / 1 / 0 / 0 | 33 / 1 / 0 / 0 |
| Held-out pictures of the 12 training clips | 120 | 95 / 20 / 3 / 2 | 108 / 8 / 4 / 0 |

The held-out pictures, by clip. The last columns are crops that show a spare ball or no ball, but no match ball: how many of them
got a find, which is always wrong.

| Clip | Match balls | Version 2 | Version 3 | Crops with no match ball | Version 2 fires | Version 3 fires |
|---|---|---|---|---|---|---|
| bellingham | 11 | 5 / 6 / 0 / 0 | 8 / 1 / 2 / 0 | 9 | 0 | 9 |
| brazil | 18 | 18 / 0 / 0 / 0 | 18 / 0 / 0 / 0 | 0 | | |
| debruyne | 5 | 2 / 3 / 0 / 0 | 2 / 3 / 0 / 0 | 0 | | |
| everton | 8 | 6 / 0 / 2 / 0 | 7 / 0 / 1 / 0 | 0 | | |
| ipswich_chelsea | 5 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 0 | | |
| ipswich_chelsea_2 | 5 | 5 / 0 / 0 / 0 | 5 / 0 / 0 / 0 | 1 | 0 | 0 |
| milan_como | 11 | 11 / 0 / 0 / 0 | 11 / 0 / 0 / 0 | 0 | | |
| milan_frosinone | 14 | 14 / 0 / 0 / 0 | 14 / 0 / 0 / 0 | 6 | 4 | 5 |
| modric | 12 | 11 / 0 / 0 / 1 | 11 / 1 / 0 / 0 | 3 | 2 | 2 |
| pulisic | 5 | 4 / 0 / 1 / 0 | 4 / 0 / 1 / 0 | 7 | 6 | 6 |
| salah | 13 | 8 / 4 / 0 / 1 | 12 / 1 / 0 / 0 | 0 | | |
| seriea | 13 | 6 / 7 / 0 / 0 | 11 / 2 / 0 / 0 | 11 | 11 | 11 |
| all | 120 | 95 / 20 / 3 / 2 | 108 / 8 / 4 / 0 | 37 | 23 | 33 |

- **Both models take spare balls.** 33 held-out pictures have a match ball and a spare one. With the finds of all their crops put
  together, the surest is a spare ball in 12 of them for version 2 and 15 for version 3.
- **The loss on Lamine Yamal is small.** Version 3 loses 10 match balls that version 2 finds and gains 4. No spare ball is involved.
- **What was wrong with the older numbers:** in 38 Yamal pictures the ball is outside the crop, so no model could find it, and they were
  scored all the same: 37 of version 2's misses and 38 of version 3's. The older numbers overstate misses for that reason. Only
  Yamal's row is touched: in every other clip's pictures the ball is in the crop.
- The held-out pictures come from the same clips as the training pictures, at least 9 frames away. They do not show how the
  model does on a new match.
- No person has checked any label or count here. "By eye" means an AI looking at contact sheets.

**Which ball is which** (`kinds.py`): the stored answers of the judge below, with 37 of the 657 boxes corrected
(`kinds_by_eye.json`), 14 of them in the scoring. An AI made the corrections, looking at contact sheets; no person has checked them. 21 of them are still spare balls in Pulisic's clip that the judge did not call spare.
Without the corrections the held-out line reads 104 / 24 / 3 / 1 and 121 / 7 / 4 / 0. The judge has not been asked about the older
scoring pictures (Yamal, Pulisic's three views, at contact): their one labeled ball is taken to be the match ball.
`spares_unboxed.json` adds spare balls there that had no box.

**The older numbers**, where a spare ball counts as a ball, are still in `scores.json` (`tables`). Found / missed / false find:
Yamal 104 / 54 / 6 and 99 / 61 / 4, Pulisic front 37 / 3 / 1 and 37 / 4 / 0, held out 125 / 40 / 3 and 154 / 12 / 2.

## Spare balls

The round added 917 boxes (465 distinct balls on frames, before cropping) from 12 clips, all as the one class "ball".

- The judge below calls 149 of the 465 a spare ball: on a cone, by the boards, or held by a ball boy. That is 307 of the 917.
  Of 24 drawn at random across the clips, 19 are spare by eye, 3 are the match ball and 2 are unclear.
- After cropping, 199 of the 799 uploaded pictures with a box show a spare ball and no match ball.

**The set without them** (`build.py match`, `manifest_match.json`): the same pictures, but spare balls lose their box and a picture
with no other box is left out. Boxes the judge called "not a ball" stay,
but for 3 on a spare ball of Pulisic's clip, corrected by eye. 760 of 951 pictures and 608 of 917 boxes remain.

| Clip | Pictures before | Left out | Kept, a spare ball's box removed | Boxes before | Boxes now |
|---|---|---|---|---|---|
| bellingham | 113 | 10 | 21 | 123 | 88 |
| brazil | 108 | 0 | 0 | 68 | 68 |
| debruyne | 28 | 4 | 7 | 29 | 18 |
| everton | 25 | 0 | 0 | 21 | 21 |
| ipswich_chelsea | 23 | 0 | 0 | 19 | 19 |
| ipswich_chelsea_2 | 10 | 0 | 0 | 6 | 6 |
| milan_como | 65 | 11 | 0 | 56 | 45 |
| milan_frosinone | 99 | 4 | 28 | 130 | 76 |
| modric | 113 | 51 | 14 | 116 | 51 |
| pulisic | 120 | 55 | 22 | 132 | 55 |
| salah | 134 | 0 | 0 | 105 | 105 |
| seriea | 113 | 56 | 0 | 112 | 56 |

To revisit:

- The older training pictures of rounds 1 and 2 were never judged. At least 80 of their whole frames (Serie A and Pulisic) have a
  spare ball boxed as "ball", and so may crops made from them.
- A match ball wrongly called a spare is lost, and its picture with it if it has no other ball.

## The judge

`judge.py` asks Gemini about each box through a Roboflow Workflow. It changes no label.

- It agrees with 72 of 80 known cases (`judge_calibration.json`): 36 of 38 balls, all 20 boxes moved onto grass or a line, and
  16 of 22 boxes the first check had dropped.
- **Spare or match ball:** useful as a count, not box by box (19 of 24 above).
- **"Not a ball": do not trust it.** Of 38 rejected boxes looked at, about 28 are plainly balls, many in or behind the net.
- **Frames left out of the round because the ball was hidden or unclear (169):** it sees a match ball in 101. By eye about 60% of
  24 sampled do show one, so some usable frames were left out.

## What is next: training without spare balls

`match_round.py` does it in two commands, once the key helper is running. With `--dry-run` either one prints what it would send
and makes no call.

    python -B match_round.py start     # judge the older scoring labels, upload, make a version, check it, start the training
    python -B match_round.py finish    # watch the training, then score versions 2 and 3 and the new model

**Stopped on 2026-12-31, nothing is trained.** The first project, `kick-pose-v9-ball-match`, was made with the annotation group
"ball", like the older ball projects. Roboflow shares labels within a group, so it refused all 3,458 label sets ("already
annotated"), and version 1 came out empty. Overwriting there would also change the older projects' boxes. `start` therefore stops
on that project; `start --fresh-project` leaves it as it is and makes one with a label group of its own.

It uploads the 2,698 older pictures and the 760 of this round to a new private project, `kick-pose-v9-ball-match-2`; the older
projects are not touched. Settings and starting model are those of version 3, so the two differ only by this round's spare balls. If
Roboflow refuses that starting model the command stops; `--from-coco` allows starting from COCO instead.

The judge's word on the older scoring labels goes into the "as judged" table of `scores.json` only; the main table keeps their
older truth. Still missing: a real set of pictures with no ball in the scoring, and a person's check of the scoring labels.

## Running it

Videos, stored runs and the pictures cut from them are not in git; everything made goes to `work/`, which git ignores.

    export KICK3D_DATA=/path/to/the/checkout/with/video/and/runs
    export KICK3D_KEYHELPER=http://127.0.0.1:8798

1. `mine.py`, `choose.py`, `propose.py`, `review_sheets.py`: find the failed frames, hold some out, propose boxes, make sheets.
2. Write the check into `verdicts.txt` and `hand_boxes.json`, then `labels.py` and `build.py`. `build.py match`, after
   step 5, makes the set without spare balls.
3. `roboflow_round.py upload`, `generate`, `verify`, `train`, `watch` (with the Python of `training/exp_unlabelled`).
4. `score_round.py` (the same Python) writes `scores.json`. It asks a model only for answers not in `work/answers`.
5. `judge.py calibrate`, `run`, `report`.

`propose.py`, `roboflow_round.py`, `match_round.py`, `score_round.py` and `judge.py` make paid calls; `judge.py report` does
not. `guard.py` keeps the never-trained-on clips out. `label_record.json` says where every box came from. The uploaded pictures carry the tag
`missed-balls-2026-12-30` on Roboflow.

Tests: `python -m pytest .`
