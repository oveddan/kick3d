---
name: kick3d
description: Turns a broadcast clip of a soccer kick, with its replays from several angles, into 3D (the kicker's body, the ball, the cameras), and judges the result. Use when asked to run a clip through this repository, to read or judge a stored run, to find out why a step refused, or to use one building block alone (cuts, camera from a frame, joints in a picture, 3D from joints and cameras, one Roboflow Workflow).
---

# kick3d

A broadcast shows a goal several times, from several angles. This project finds the frame of contact in each
angle, works out where each camera stood from the painted lines, finds the kicker's joints, and puts the angles
together into one 3D body and ball. Each step says "good", "rough" or "refused", with the reason.

## First

```
python3 tools/setup/check.py
```

It says what of the environment is there and how to get the rest. `docs/setup.md` has the setup. Below,
`python` is the pipeline's: `pipeline/workflow/.venv/bin/python`. Call everything from the root of the repository.

`steps`, `report` and `pictures` need only Python 3.10 or newer, no packages. They are free and change nothing.

## Run a clip

```
python tools/kick3d/kick3d.py run video/clip.mp4 --out pipeline/workflows_run/out/my-clip --whole-move
python tools/kick3d/kick3d.py report pipeline/workflows_run/out/my-clip
python tools/kick3d/kick3d.py pictures pipeline/workflows_run/out/my-clip
```

- The clip needs the kick from at least two angles, better three, with painted lines or the goal in view.
  Footage is not in the repository: ask for a file, and put it in `video/`, which git ignores.
- `--out` must be new or empty. `pipeline/workflows_run/out/` is ignored by git.
- `--whole-move` (only for a clip inside the repository's folder) adds the pass, the shot, the scorer, the passer and the goalkeeper over several seconds. Its
  files go to `pipeline/whole_move/out/NAME` and `pipeline/live/out/scenes/auto-NAME.json`, NAME being the last
  part of `--out` (letters, digits, hyphens). Later, from a finished run: `kick3d.py whole-move RUN_DIR video/clip.mp4`.
- stdout has one JSON event a line (format: `app/explorer/README.md`), stderr has the log. Run it in the
  background and read `report` at any time: it copes with a run that is still going.
- Exit status: 0 all there; 1 broke off; 2 wrong command, nothing started; 3 came to its end but refused something.
- The settings are those of the live page. To change one, set its `KICK3D_...` variable
  (`pipeline/workflows_run/README.md`).

What it costs, over the stored runs that came to their end:

| | paid requests to Roboflow | time |
|---|---|---|
| the chain | 35 to 86, half of them under 60 | 47 s to 5 min, half of them under 2 min 20 s |
| the whole move, on top | 7 to 179, half of them under 125 | 40 s to 4 min 10 s, half of them under 2 min 25 s |

Slower if anything else runs on the machine. Everything but `run`, `whole-move` and a hosted `workflow` is free.

## Judge a run

Read `report` first (`--json` has every field, such as `failed_checks` with each value and its limit), then open
the pictures. Never call a run good from the report alone.

| row | good | look closer |
|---|---|---|
| pick | the shots with the kick, and only those | a replay left out: open its `sheets/shot_N.jpg` |
| contact | a frame in every picked shot | one wrong frame spoils the 3D: open every `contact_N.jpg` |
| camera | 3 or more shots have one | close-ups without lines are refused, and rightly. Fewer than 2: no 3D |
| joints | as many as there are cameras | a shot with joints that is not among the body's: it did not agree with the others. Is it the same kick? |
| body, motion, fitted body, ball | `good` | `rough`: shown, but a check failed; `why` says which, with its limit |
| whole move | `good`, and so each part | the ball's row says how much of the move has it in 3D |

Pictures, in the order `pictures` lists them:

1. `contact_N.jpg`: the kicker's foot touches the ball. Not before, not after. It is the same kick in every
   picture: a shot of the pass can be picked too.
2. `camera_N_FRAME_METHOD.jpg`: the cyan lines lie on the painted lines and the goal frame.
3. `sheets/shot_N.jpg`: the shot shows the kick, or not, as the pick says.

A verdict says how well the angles agree, not how right the 3D is: nobody measured the real thing. `refused` is
an answer. Report it with its reason; do not loosen a limit to get rid of it.

## The steps, in order

cuts, sheets, pick, contact, camera, joints, body at contact, motion, fitted body, ball, scene; then the whole move.
What each needs and gives, where it runs and its Workflow definition, read from the code:

```
python tools/kick3d/kick3d.py steps
```

## One block alone

Each prints JSON. Pixels are those of a 1920 x 1080 picture, frames count from 0, places on the pitch are meters
from the middle of the goal line.

```
python tools/kick3d/kick3d.py cuts clip.mp4
python tools/kick3d/kick3d.py camera clip.mp4 --frame 283 --shot 0 535 --drawing /tmp/drawn
python tools/kick3d/kick3d.py joints frame.jpg --box 820 300 1010 560
python tools/kick3d/kick3d.py body views.json
python tools/kick3d/kick3d.py workflow kick3d-contact --inputs inputs.json
python tools/kick3d/kick3d.py rerun RUN_DIR --out pipeline/live/out/again
```

- `camera` without `--shot` finds the cuts first. Exit status 3: refused, see `why`.
- `joints` asks the pose service (`docs/setup.md`).
- `body` takes a list, one item a view: `{"shot": 0, "camera": ..., "score": ..., "people": [...]}`, with `camera`
  and `score` from `camera` and `people` from `joints`. At least two views of the same instant.
- `workflow` takes any name that `steps` lists. Hosted ones are paid. In the inputs,
  `{"picture_file": "frame.jpg"}` stands for a picture.
- `rerun` makes joints and 3D again from the contact frames and cameras of a stored run, with the older chain.
  Free. `--sequence` and `--ball` (with `--video clip.mp4`) make the motion and the ball too; the ball is paid.

## Do not

- Do not save or change Workflows at Roboflow, and do not change model ids: stored runs could no longer be compared.
- Do not ask for, print or store an API key. Requests go through the key helper (`tools/keyhelper/README.md`). If it
  refuses one, stop and say so.
- Do not commit footage, frames or runs.
- Do not write into the folder of a stored run.
