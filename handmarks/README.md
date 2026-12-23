# Hand marks: the first human-checked test set

One person marks 36 pictures of Pulisic's bicycle kick. Design: `reviews/2026-12-22/handcheck/`.

## Start

    python3 handmarks/server.py

Open http://127.0.0.1:8773. Every click is saved at once, so you can stop and come back. The pictures are not in git. If they are
missing, rebuild them with `uv run -q python handmarks/select.py` (needs `video/` and the local `baseline/sam3d/out_kick/`).

## The two steps, for each picture

1. **Feet, blind.** Right ankle, right toe tip, left ankle, left toe tip, in that order, on the bare picture. Then lock.
2. **Check the rest.** The fitted body's head, shoulders, elbows, wrists, hips and knees appear. Accept each one or drag it, then go on.

In both steps a joint can be **hidden** (behind something, his own body included) or **can't tell** (too blurred to place).
The feet can be reopened after step 2 has been seen. Each foot mark changed then carries `reopened_after_proposals`, and the first
locked marks stay in `blind`. The page never shows the fitted feet or any error; `proposals.json` does not hold the feet at all.

The magnifier in the side column shows the spot under the cursor (M hides it). A click or a drag saves exactly that spot.
A click made while the last one is still being saved is ignored, as is a second step 1 click within a quarter second: no ring appears.
In step 1, pressing on a ring and moving more than 4 screen pixels drags that mark instead of placing the next point.

**Feet only** (F, or "Feet only from here on" for every picture) locks the feet and goes on. The other joints are then *not done*, which
is not hidden or can't tell: the file has `stage` "check", `skipped` true and no mark for them. If the guesses were never on the screen, the
lock and the skip in `history` are signed "(feet only)". Without that, step 2 was opened and skipped (or the server stopped between the lock and the skip). Such a picture can be opened
again to do step 2. The feet stay locked.

## Conventions

- **Position:** pixels of the original 1920x1080 frame, as pixel **index**: a whole number is the centre of a pixel. This is what the
  cameras and `foottest/grid.py` use. A crop is drawn from pixel edges, so frame = crop corner + crop position - 0.5 (`web/coords.js`).
  `box` and `crop` in `frames.json` are whole-pixel corners, end not included.
- **Sides** are his own. **Toe** is the tip of the boot, **ankle** the joint centre, **head** the centre of the head (`training/recipe.md`).
- **In a streak**, mark the middle of the streak.

## Files

| file | what |
|---|---|
| `frames.json` | the frozen list, with its hash. Do not edit |
| `proposals.json` | the fitted body in each picture, for step 2, without the feet |
| `marks/<picture>.json` | `marks` (now), `blind` (the feet at the first lock), `history` (every change, only grows), who and when |

Each mark has: joint, x, y, status (`placed`, `hidden`, `cant_tell`), stage, origin (`clicked`, `dragged`, `accepted`, `button`), seconds,
zoom (screen pixels per picture pixel), time and who. `accepted_together` = accepted with one key along with that many joints; the
seconds are then for all of them together.

## How the 36 were chosen

12 per angle (live, side, front): 3 approach, 2 take-off, 4 inverted or contact, 3 landing. Random with a fixed seed, at least 4 video
frames (67 ms) apart within an angle. The script reads no error, label verdict or exclusion list. The phase limits were set by eye from the pictures.

They are shown in the order of `order.json` (made by `order.py`, own seed): live, side, front in turn with the phases mixed, so
stopping early still leaves a balanced set.

## How the marks will be used

**As a test set only. Never for training, for choosing thresholds, or for choosing a checkpoint.**

- Compare the stock model, the fitted body and the fine-tune against the same marks. Report the feet separately.
- For the feet use `blind`. The other joints were marked with a guess in view, so they lean towards the fitted body and will flatter it.
- The neck, the 16th joint of the recipe, is not marked.
- It is one kick by one player, marked once by one person: a useful pilot, not proof that a model works on other kicks.

## Tests

    node --test handmarks/tests/coords.test.js
    uv run -q --with pytest pytest -q handmarks/tests
    node --test handmarks/tests/pointer.test.js      # needs Google Chrome: screen, magnifier and saved mark show the same pixel
    node --test handmarks/tests/feetonly.test.js     # needs Google Chrome: feet only, and step 2 done later

`select.py` has the same name as a module inside Python. Both scripts drop this folder from the import path for that reason, so do not run
other Python from inside `handmarks/`.
