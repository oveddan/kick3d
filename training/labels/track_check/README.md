# Would following the joints through the shot have settled left and right?

Measured 2026-12-24 against his own answers. Nothing here is used by the labelling page or the live chain.

**Short answer: not well enough to swap anything by itself.** The best variant found 4 of his 5 leg swaps but also swapped 3 pictures he had left alone.
That is 95 of 99 right, against 94 of 99 for keeping the model's names. It could be a "look at this one again" mark, no more.

## What was compared
- Truth: 99 pictures from 41 shots. He exchanged the legs on 5, the hips on 2 of those, the arms on none. 20 more are "cannot tell" and are not scored.
- `ronaldo_behind_01458` (dropped altogether) is in neither count.
- **Sparse**: the existing proposals of the labelled pictures only. **Dense**: the same, plus our ViTPose on every frame between them and 5 either side (3122 frames: 3089 with usable joints, 33 without; about 5 minutes).
- **Plain**: joints relative to the body's middle; each picture is joined to the one before by the smaller movement; knees with ankles, hips and arms apart.
  The path is then named once per shot by the model's own names, weighted by confidence.
- **Live's**: `Track.steady` of `pipeline/live/sequence.py`, unchanged. Hips go with the legs, and it leans a little to the model's name in every picture.
- **Neither can fix a shot that the model names wrongly throughout.** A path only says which joints belong together over time.
- All settings are in `settings.json`, written before any score was computed. None was changed afterwards. All four variants were chosen beforehand and all are shown.
  Calling "dense, live's" the best was done after seeing the scores, and rests on 5 swaps.

## Against his answers
Each cell: his swaps **caught / missed / wrongly swapped** (pictures he left alone).

### Legs

| clip | truth pictures | he swapped | sparse, plain | sparse, live's | dense, plain | dense, live's | doing nothing: right |
|---|---|---|---|---|---|---|---|
| yamal | 25 | 0 | 0 / 0 / 6 | 0 / 0 / 0 | 0 / 0 / 6 | 0 / 0 / 0 | 25 |
| seriea | 22 | 0 | 0 / 0 / 6 | 0 / 0 / 1 | 0 / 0 / 5 | 0 / 0 / 2 | 22 |
| yfb | 23 | 2 | 1 / 1 / 3 | 1 / 1 / 1 | 2 / 0 / 0 | 2 / 0 / 0 | 21 |
| rnvd | 8 | 0 | 0 / 0 / 3 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 | 8 |
| pfof | 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 |
| pulisic | 13 | 1 | 1 / 0 / 4 | 1 / 0 / 0 | 1 / 0 / 1 | 1 / 0 / 0 | 12 |
| ronaldo | 6 | 2 | 1 / 1 / 2 | 1 / 1 / 0 | 1 / 1 / 0 | 1 / 1 / 0 | 4 |
| all | 99 | 5 | 3 / 2 / 24 | 3 / 2 / 3 | 4 / 1 / 13 | 4 / 1 / 3 | 94 |

### Hips

| clip | truth pictures | he swapped | sparse, plain | sparse, live's | dense, plain | dense, live's | doing nothing: right |
|---|---|---|---|---|---|---|---|
| yamal | 25 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 25 |
| seriea | 22 | 0 | 0 / 0 / 2 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 2 | 22 |
| yfb | 23 | 1 | 1 / 0 / 3 | 1 / 0 / 1 | 1 / 0 / 3 | 1 / 0 / 1 | 22 |
| rnvd | 8 | 0 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 1 | 8 |
| pfof | 2 | 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 |
| pulisic | 13 | 0 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 | 13 |
| ronaldo | 6 | 1 | 0 / 1 / 0 | 0 / 1 / 1 | 0 / 1 / 0 | 0 / 1 / 1 | 5 |
| all | 99 | 2 | 1 / 1 / 6 | 1 / 1 / 5 | 1 / 1 / 6 | 1 / 1 / 6 | 97 |

### Arms

| clip | truth pictures | he swapped | sparse, plain | sparse, live's | dense, plain | dense, live's | doing nothing: right |
|---|---|---|---|---|---|---|---|
| yamal | 25 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 3 | 0 / 0 / 0 | 25 |
| seriea | 22 | 0 | 0 / 0 / 2 | 0 / 0 / 1 | 0 / 0 / 3 | 0 / 0 / 0 | 22 |
| yfb | 23 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 23 |
| rnvd | 8 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8 |
| pfof | 2 | 0 | 0 / 0 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 |
| pulisic | 13 | 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 13 |
| ronaldo | 6 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 6 |
| all | 99 | 0 | 0 / 0 / 5 | 0 / 0 / 1 | 0 / 0 / 7 | 0 / 0 / 0 | 99 |

## One answer carried to the rest of the shot

Ordered pairs of truth pictures in one shot: his answer on the first, carried along the path, against his own answer on the second.
"Names alone" ignores his answer and keeps the model's names. "Copied" repeats his swap or no swap on every picture of the shot.
**Legs: carrying does not beat keeping the model's names (dense, live's 202 of 216 against 207; sparse, live's 208).** It is right in all pairs of the shots where he swapped,
and loses in `rnvd_4`, `seriea_6` and `seriea_8`, where the path itself slips. One answer per shot cannot replace one per picture.

### Legs

| clip | shots | pictures | pairs | sparse, plain | sparse, live's | dense, plain | dense, live's | names alone | copied |
|---|---|---|---|---|---|---|---|---|---|
| yamal | 8 | 25 | 54 | 28 | 54 | 42 | 54 | 54 | 54 |
| seriea | 6 | 17 | 40 | 26 | 38 | 32 | 32 | 40 | 40 |
| yfb | 5 | 19 | 60 | 52 | 60 | 60 | 60 | 56 | 52 |
| rnvd | 2 | 7 | 18 | 10 | 12 | 12 | 12 | 18 | 18 |
| pfof | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pulisic | 3 | 11 | 32 | 24 | 32 | 28 | 32 | 30 | 28 |
| ronaldo | 1 | 4 | 12 | 4 | 12 | 12 | 12 | 9 | 6 |
| all | 25 | 83 | 216 | 144 | 208 | 186 | 202 | 207 | 198 |

### Hips

| clip | shots | pictures | pairs | sparse, plain | sparse, live's | dense, plain | dense, live's | names alone | copied |
|---|---|---|---|---|---|---|---|---|---|
| yamal | 8 | 25 | 54 | 54 | 54 | 50 | 54 | 54 | 54 |
| seriea | 6 | 17 | 40 | 36 | 38 | 38 | 32 | 40 | 40 |
| yfb | 5 | 19 | 60 | 54 | 58 | 44 | 58 | 57 | 54 |
| rnvd | 2 | 7 | 18 | 18 | 12 | 18 | 12 | 18 | 18 |
| pfof | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pulisic | 3 | 11 | 32 | 32 | 28 | 32 | 28 | 32 | 32 |
| ronaldo | 1 | 4 | 12 | 12 | 6 | 12 | 6 | 12 | 12 |
| all | 25 | 83 | 216 | 206 | 196 | 194 | 190 | 213 | 210 |

### Arms

| clip | shots | pictures | pairs | sparse, plain | sparse, live's | dense, plain | dense, live's | names alone | copied |
|---|---|---|---|---|---|---|---|---|---|
| yamal | 8 | 25 | 54 | 54 | 54 | 54 | 54 | 54 | 54 |
| seriea | 6 | 17 | 40 | 36 | 38 | 30 | 40 | 40 | 40 |
| yfb | 5 | 19 | 60 | 60 | 60 | 60 | 60 | 60 | 60 |
| rnvd | 2 | 7 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |
| pfof | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pulisic | 3 | 11 | 32 | 28 | 32 | 28 | 32 | 32 | 32 |
| ronaldo | 1 | 4 | 12 | 12 | 12 | 12 | 12 | 12 | 12 |
| all | 25 | 83 | 216 | 208 | 214 | 202 | 216 | 216 | 216 |

## The "cannot tell" pictures: coverage only, not accuracy

How many get a name with a clear margin (plain method). In brackets: of those, how many would be exchanged against the model.

| clip | pictures | legs sparse | legs dense | hips sparse | hips dense | arms sparse | arms dense |
|---|---|---|---|---|---|---|---|
| yamal | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| seriea | 2 | 0 (0) | 1 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| yfb | 4 | 2 (0) | 4 (0) | 2 (0) | 2 (0) | 3 (0) | 3 (0) |
| rnvd | 4 | 0 (0) | 3 (0) | 2 (0) | 2 (0) | 2 (0) | 4 (0) |
| pfof | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| pulisic | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| ronaldo | 10 | 3 (0) | 3 (0) | 4 (0) | 8 (3) | 4 (0) | 10 (3) |
| all | 20 | 5 (0) | 11 (0) | 8 (0) | 12 (3) | 9 (0) | 17 (3) |

## Where it fails
Legs, dense, live's method:
- **Missed: `ronaldo_high_wide_01169`.** The plain path itself fits the known story: it puts 1169, 1170 and 1173 on one side and the other labelled pictures on the opposite one.
  But the model names nearly half the shot wrongly, so the vote is almost a tie (0.09 of 1) and falls the wrong way. One answer from him would settle this shot. Only 1169 has a recorded answer, so this is not scored.
- **Wrong: `rnvd_4_00604`.** The legs cross at 602 to 603 and the path changes legs there. The model then names 605 to 609 wrongly, which backs up the mistake. By eye, he is right.
- **Wrong: `seriea_6_02803`.** At 2801 the model puts both legs on the same leg, so the thread is lost.
- **Disputed: `seriea_8_03586`.** The model names the front leg right here and left in the frames either side, and there is no jump between them. So the model is wrong either here or there.
  He accepted this one in 2.3 seconds. **Worth a second look by him**; until then it counts as our mistake.

Legs, dense, plain method: 13 wrong swaps. One wrong step at a crossing flips everything after it, which is the likely reason whole stretches go wrong (`yamal_1`, `yamal_6`, `yamal_8`).
Two are close votes (`seriea_2_01497` 0.08, `seriea_3_01791` 0.00). Sparse, plain is worse (24): over 4 to 80 frames a leg moves further than the legs are apart.

Hips: in 3 of his 5 leg swaps the hips were already right. Live's method moves hips with legs, so it gets those 3 wrong.

## Is a "clear margin" worth anything?
On truth pictures the clear names were right in 80 of 81 (legs, dense). Nearly all of these simply agree with the model.
Where a clear name went against the model there are 3 cases: 2 right (`yfb_4_01395`, `yfb_6_02108`), and the disputed `seriea_8_03586`.

## As a mark for a second look
Dense, live's method disagrees with the model's legs on 16 of the 348 labelled pictures in these shots. 7 have his answer: 4 were real swaps. The other 9 are not checked.

**Note, 2026-12-24, later:** he then looked at the open ones. The coordinating session counted 8 real swaps among the 12 he could judge. Counted again here from `corrections/`: 8 real swaps, 3 left as they were, and
`seriea_8_03586`, which he first left as it was and then dropped (12 with it, 11 without). So the list is useful to a person. It is still not good enough to swap by itself.

## Not checked, and limits
- 5 swaps, in 3 clips. One more or less changes the picture. Yamal, Serie A, De Bruyne and Vinicius have none, so there only harm could show.
- The pictures he answered were not drawn at random: many were chosen because models disagreed. The rates do not carry over to all 412.
- He saw the model's names when answering, which can pull him towards "leave it". His answers were not checked, apart from looking at three pictures.
- 8 shots without any answer were not followed. `ronaldo_live`, `ronaldo_side_slow` and `pulisic_front` are among them.
- The dense frames use the live service (upright or upside down only). The proposals also tried quarter turns.
- The following boxes come from `training/labels/work/tracks.json`, made when the pictures were chosen.

## Run again
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/ask_dense.py              # needs the ViTPose service on 8782; keeps what it has
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/score.py [answers folder]

These numbers use his answers as of 12:03 on 2026-12-24, the same as `training/labels/corrections_backup_20261224_1235_before_ai_fixes/`. If `corrections/` is changed by a model later, give that folder.
