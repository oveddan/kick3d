# The contact frame from the ball and the boot

Where in one shot the scorer's boot meets the ball, read off what moves in the picture instead of asked of a
vision-language model. The step itself is `pipeline/workflows_run/contact_by_ball.py`. It is not part of the chain.

1. Every picture from 1.5 s before to 1.0 s after a rough frame is looked at. ViTPose follows the kicker from
   picture to picture and gives his ankles and toes. `kick3d-ball-looks` finds the balls in a square round him.
2. One ball is followed through the finds: the way that is best seen, smoothest and nearest his boots.
3. The ball is taken to move in two straight lines that meet at some moment. The moment with the least misfit is
   where its motion changes, also when the ball is not seen just then. Three window lengths are tried, so that
   slow motion is covered.
4. That change counts when a boot is at the ball then. Of several, a strong one near the rough frame wins.
5. `found`: both signs agree and nothing speaks against it. `uncertain`: a frame is given, with what is wrong.
   `not found`: no frame, with the reason.

The rough frame says *which* kick is meant. Ball and boot say *when*.

## Run it

```sh
PYTHON=pipeline/workflow/.venv/bin/python
export KICK3D_KEYHELPER=http://127.0.0.1:8799
$PYTHON -I -B experiments/contact_by_ball/look.py --project FOLDER                  # paid; kept in out/
$PYTHON -I -B experiments/contact_by_ball/score.py --project FOLDER --truth FOLDER  # free
$PYTHON -I -B experiments/contact_by_ball/strips.py --project FOLDER                # free: pictures to check
```

`FOLDER` of `--project` holds the videos and the stored runs, which are not in git. `--truth` is the folder with the
contact eval's truth files. `--clips` takes another list in the form of `clips.json`.

## What is here

- `results.md`, `results.json`: every picked shot of the newest stored run of each clip.
- `reference/`: for each clip, the interval the contact must lie in, only for shots where both signs are clear. It is
  a second, independent reading, not truth. What was left out is listed.

  `eval_says_otherwise` names the shots where the contact eval has another frame: do not use those unchecked.
  Shots count from 0 here, from 1 on the page and in `results.md`.

The limits in `contact_by_ball.py` were set while looking at Serie A, Lamine Yamal and seven shots of Bellingham, and
`FURTHEST_FROM_ROUGH` after a wrong answer in "Pulisic, for Milan". The other clips were not used for setting them.

## What it does not do

It takes the kick and the player from the rough frame. Started at another player, it finds a contact there: on Lamine
Yamal, page shot 10, a start at 4029 on a teammate gives `found` at 4030, where the ball only flies past him. The strike
is at about 4000. So `found` does not mean that the right kick was meant.
