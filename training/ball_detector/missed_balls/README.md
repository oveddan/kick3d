# Missed balls, round of 2026-12-30

One round of data work for the ball detector: find the frames where it failed in stored runs, label them, add them to the
data set, train on. It is the work of issue #17; the held-out pictures are cases for the eval of issue #18.

**No person has checked these labels.** An AI looked at every proposed box on contact sheets, and once more at the weak ones.

## What was done

| Step | Script | Result |
|---|---|---|
| Mine the stored runs | `mine.py` | 5,213 frames looked at |
| Guard, by video and frame number | `guard.py` | 1,202 removed: Lamine Yamal's clip 889, Pulisic's front view 237, near a hand-marked picture 75, near a label test picture 1, Ronaldo test 0. 4,011 left |
| Choose, and hold out whole spans of time | `choose.py` | 708 pictures of 12 clips: 544 to train, 164 held out |
| Propose boxes | `propose.py` | SAM 3 on six tiles and a close-up, 1,153 calls |
| Check by eye | `review_sheets.py`, `verdicts.txt`, `hand_boxes.json` | 169 left out (ball hidden or unclear), 32 boxes placed by hand |
| Labels, copies removed | `labels.py` | 396 to train, 129 held out (`held_out.json`), 14 copies left out |
| Build | `build.py` | 951 pictures: 839 train, 112 valid, from 385 frames |
| Upload, version, check | `roboflow_round.py` | version 3 of `kick-pose-v9-ball`: 3,649 pictures (3,283 train, 364 valid, 2 test) = version 2's 2,698 + 951. All 917 boxes came back where they were sent |
| Train | `roboflow_round.py train` | `rfdetr-small`, 40 epochs, from version 2's model. Still running, 30 epochs done, when this was written |
| Score | `score_round.py` | version 2 only so far, below |

The new pictures carry the batch and tag `missed-balls-2026-12-30` on Roboflow, so they can be found and taken out.
`label_record.json` has every picture with where its box came from and the verdict. Pictures are not in git.

## What the check showed

- SAM 3 often takes something else for a ball: boots, socks, keeper's gloves, white caps in the crowd, the assistant's flag,
  a league logo, a dark camera dome. Those boxes were dropped.
- The balls it misses too are the fast ones: streaks of yellow or white. 32 of them got a box by hand.
- Yellow balls were common among the new clips. So no recolored copies were made this time.
- Many pictures show spare balls on cones by the boards, or held by a ball boy. Where one had no box, the whole picture was
  not used, only close crops with nothing unsettled in them.

## Scoring rules

`score_round.py` asks both models about the same crops. Two sets: the truth `../score.py` had before, and `held_out.json`.
In the second every ball is a case of its own, because the spare ball is often the easy one.

Version 2's model at cut-off 0.5. The new model has not been scored yet.

| Held out | Balls | Found | Missed | Wrong object |
|---|---|---|---|---|
| bellingham | 27 | 5 | 22 | 0 |
| brazil | 18 | 18 | 0 | 0 |
| debruyne | 5 | 2 | 3 | 0 |
| everton | 8 | 7 | 0 | 1 |
| ipswich_chelsea | 5 | 5 | 0 | 0 |
| ipswich_chelsea_2 | 5 | 5 | 0 | 0 |
| milan_como | 11 | 11 | 0 | 0 |
| milan_frosinone | 22 | 20 | 2 | 0 |
| modric | 14 | 13 | 0 | 1 |
| pulisic | 15 | 14 | 1 | 0 |
| salah | 13 | 8 | 4 | 1 |
| seriea | 25 | 17 | 8 | 0 |
| **all** | **168** | **125** | **40** | **3** |

On the older truth it finds 104 of 164 on Lamine Yamal's clip and 37 of 41 on Pulisic's front view (`scores.json`).

## Limits

- The held-out pictures come from the same clips as the training pictures, at least 5 frames away and with repeats of a replay
  removed. They show whether the failures are fixed on these clips, not on a new match. Lamine Yamal's clip and Pulisic's
  front view are the only ones no model was trained on.
- Only 3 held-out pictures have no ball, so false alarms are hardly measured.
- The label "ball" includes spare balls. A better detector may therefore put a spare ball first; the pipeline has to choose.
- The reason a frame was mined can be wrong: the 3D ball it was compared with is off by 15 to 40 pixels in some clips.
- No stored detector runs exist for Vinicius and Ronaldo, so nothing was mined there.

## Running it

    export KICK3D_DATA=/path/to/the/checkout/with/video/and/runs
    export KICK3D_KEYHELPER=http://127.0.0.1:8798
    python -B roboflow_round.py watch 5 && python -B score_round.py      # with the Python of training/exp_unlabelled

`python -m pytest .` runs the tests. Every call to Roboflow is counted in `work/calls.jsonl` and stops at 2,500.
