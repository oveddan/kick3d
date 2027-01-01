# The new ball detector follows the ball longer after the shot on some clips, and still takes spare balls

Every stored run that has what the ball steps need went through them twice: once with the detector the pipeline
uses (`kick-pose-v9-ball-2-rfdetr-small-t1`) and once with the newly trained one
(`kick-pose-v9-ball-match-2-1-rfdetr-small-t1`). The pipeline's default is not changed.
The numbers, one row a clip, are in [results.md](results.md); everything behind them is in `results.json`.

## How the detector is swapped

The pipeline sends each hosted Workflow as its whole definition with every request. `swap.py` replaces the
detector's name in that request as it leaves. No file of the pipeline and nothing saved at Roboflow changes, and
SAM 3, the cameras, the clocks at the start and every rule stay the same.
Each output folder records its detector in `detector.txt`; after a change of `MODELS` in `swap.py`, a folder made with
another detector, or without that record, is refused until it is deleted or moved.

## What was read off the contact sheets

An AI read these from contact sheets. No person has checked them, and there is no measured truth to score against.

| clip | reading |
|---|---|
| Modric | New is better. Today's path stops at +0.40 s; the new one goes on to +2.48 s, in and out of the net, on the match ball in every row of the sheets. Just after the pass (-3.60 and -3.56 s) its path bends about 0.6 m sideways where today's runs straight, so there today's is the better one. |
| iZ68 | New is better. It adds the start of the dribble (from -4.96 s) and the ball in the net (to +0.88 s), on the match ball. From +0.32 to +0.44 s its place is off the ball in some views, but it lies on the straight line of the shot. |
| Bellingham | New is better. It starts 0.3 s earlier, on the cross as it comes down. In one close view the place is about a ball's width off. |
| WjlY | Mixed. New follows the shot to the goal and finds the ball in the net, which today's does not. But two of its places are wrong: at +0.88 s one view is on a spare ball on a cone, and at +1.20 s one view is on something small and yellow behind the net. Today's path has ended by then. |
| Lamine Yamal | Slightly better. Three more places; the ball is a faint streak in both. |
| Serie A, De Bruyne | Same. |
| Pulisic | Worse. On the newest run the paths are the same, and a passer is named where today's says "unsure". On an older run with two views (`20261229-160424-f93df4`) the new path sits on a spare ball by the boards for 20 instants (-2.92 to -1.92 s) while the match ball is being dribbled, then jumps 6 m. Today's path has a hole there. So the higher share of that run (83% against 72%) is false. |
| Ronaldo, PERs | Same, or today's by one place. |

At the kick itself, over all 104 stored live runs, today's detector gives 45 good verdicts and the new one 42. Lamine Yamal gains
three; Pulisic loses three, Bellingham two (three lost, one gained) and Ronaldo one. Most changes are one view crossing the
8 cm limit by a centimeter or two, and the contact moves by 6 cm at most, except in one Ronaldo run (22 cm).
The kicking foot never changes.

The jump test (45 m/s) does not catch the two wrong places of WjlY: both steps are slower than that.

## What is not in the table

- No whole move: Vinicius (its clocks never settled), Y1Yg (its views do not agree on the scorer), OfxG, dC6D and
  g4SP (no 3D body, or one view). Modric has no stored live run, so no row for the kick.
- Modric and Ronaldo start from the stored place of the ball at the shot, for both detectors.
- The moment of contact and the scorer come from other models, so they cannot change here.
- The counts of "the detector had the ball" in the committed table were made with an earlier rule, which also counted
  finds inside holes of up to 0.2 s in the path, for both detectors alike.
- The bodies were not made again. A different passer would change which second body is made.

An instant is 0.04 s. "The detector had the ball" means one of its finds is within 0.4 m of the finished path.

## Run it

`KICK3D_DATA` is the checkout that holds the films and the stored runs. The key helper must be running.

    python compare.py plan           # what there is, and the most calls it can take
    python compare.py whole [--first]   # the whole moves; --first: the newest run of each clip only
    python compare.py kick [--first]    # the live run's ball step
    python compare.py table          # results.md and results.json
    python pictures.py [RUN ...]     # out/pictures: the paths from above and the contact sheets; RUN: the sheets of these runs only
    python -m pytest test_ball_model.py
