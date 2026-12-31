# Ball detector round 3: missed balls

**Not adopted.** The new model (version 3) finds more balls on the clips it was trained on, but most of the extra ones are
spare balls, and it finds fewer on a clip it never saw. The pipeline stays on version 2.

Found / missed / false find, surest find at cut-off 0.5 (`scores.json`):

| Pictures | Version 2 (current) | Version 3 (new) |
|---|---|---|
| Lamine Yamal, never trained on | 104 / 54 / 6 | 99 / 61 / 4 |
| Pulisic front view, never trained on | 37 / 3 / 1 | 37 / 4 / 0 |
| Held-out pictures of the 12 training clips | 125 / 40 / 3 | 154 / 12 / 2 |

The held-out pictures, by clip:

| Clip | Balls | Version 2 | Version 3 |
|---|---|---|---|
| bellingham | 27 | 5 / 22 / 0 | 24 / 2 / 1 |
| brazil | 18 | 18 / 0 / 0 | 18 / 0 / 0 |
| debruyne | 5 | 2 / 3 / 0 | 2 / 3 / 0 |
| everton | 8 | 7 / 0 / 1 | 7 / 0 / 1 |
| ipswich_chelsea | 5 | 5 / 0 / 0 | 5 / 0 / 0 |
| ipswich_chelsea_2 | 5 | 5 / 0 / 0 | 5 / 0 / 0 |
| milan_como | 11 | 11 / 0 / 0 | 11 / 0 / 0 |
| milan_frosinone | 22 | 20 / 2 / 0 | 21 / 1 / 0 |
| modric | 14 | 13 / 0 / 1 | 13 / 1 / 0 |
| pulisic | 15 | 14 / 1 / 0 | 14 / 1 / 0 |
| salah | 13 | 8 / 4 / 1 | 12 / 1 / 0 |
| seriea | 25 | 17 / 8 / 0 | 22 / 3 / 0 |

- The held-out pictures come from the same clips as the training pictures, at least 9 frames away. They do not show how the
  model does on a new match.
- Of the 29 extra balls found there, 17 are spare balls and 12 are the match ball. Bellingham's gain of 19 is 16 finds of the
  same two spare balls and 3 of the match ball.
- Only 3 held-out pictures have no ball, so false alarms are barely tested.
- No person has checked any label or count here. "By eye" means an AI looking at contact sheets.

## Spare balls

The round added 917 boxes (465 distinct balls on frames, before cropping) from 12 clips, all as the one class "ball".

- The judge below calls 149 of the 465 a spare ball: on a cone, by the boards, or held by a ball boy. That is 307 of the 917.
  Of 24 drawn at random across the clips, 19 are spare by eye, 3 are the match ball and 2 are unclear.
- 57 frames have a spare-ball box and no match-ball box. After cropping that is 199 of the 799 uploaded pictures with a box.
- Both models take a spare ball for the match ball on Pulisic's live and side views: version 2 in 19 of 82 pictures, version 3
  in 12. Version 3 gains the match ball in 12 of the 82 and loses it in 4. Those views are close to, or in, the training pictures.

So the spare-ball labels are a flaw, but they are not shown to be why version 3 does worse on Lamine Yamal: there it mostly finds
nothing, rather than another ball. What causes that was not tested.

## The judge

`judge.py` asks Gemini about each box through a Roboflow Workflow. It changes no label.

- It agrees with 72 of 80 known cases (`judge_calibration.json`): 36 of 38 balls, all 20 boxes moved onto grass or a line, and
  16 of 22 boxes the first check had dropped.
- **Spare or match ball:** useful as a count, not box by box (19 of 24 above).
- **"Not a ball": do not trust it.** Of 38 rejected boxes looked at, about 28 are plainly balls, many in or behind the net.
- **Frames left out of the round because the ball was hidden or unclear (169):** it sees a match ball in 101. By eye about 60% of
  24 sampled do show one, so some usable frames were left out.

## What would fix the round

Leave out pictures whose only box is a spare ball, or give spare balls their own class. Add a real set of pictures with no ball to
the scoring. Have a person check the scoring labels, and score match balls apart from spare ones.

## Running it

Videos, stored runs and the pictures cut from them are not in git; everything made goes to `work/`, which git ignores.

    export KICK3D_DATA=/path/to/the/checkout/with/video/and/runs
    export KICK3D_KEYHELPER=http://127.0.0.1:8798

1. `mine.py`, `choose.py`, `propose.py`, `review_sheets.py`: find the failed frames, hold some out, propose boxes, make sheets.
2. Write the check into `verdicts.txt` and `hand_boxes.json`, then `labels.py` and `build.py`.
3. `roboflow_round.py upload`, `generate`, `verify`, `train`, `watch` (with the Python of `training/exp_unlabelled`).
4. `score_round.py` (the same Python) writes `scores.json`.
5. `judge.py calibrate`, `run`, `report`.

`propose.py`, `roboflow_round.py`, `score_round.py` and `judge.py` make paid calls; `judge.py report` does not. `guard.py` keeps the
never-trained-on clips out. `label_record.json` says where every box came from. The uploaded pictures carry the tag
`missed-balls-2026-12-30` on Roboflow.

Tests: `python -m pytest .`
