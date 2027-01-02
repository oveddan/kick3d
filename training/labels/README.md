# Joint labels for training, to correct by hand

412 pictures of the kicker from 7 clips, with joints proposed by models and a page to correct them.
Joints: the 17 COCO points, big toes and heels. The neck is computed as the middle of the shoulders.

## Pictures
| clip | train | test |
|---|---|---|
| yamal (7fq5) | 0 | 44 |
| seriea | 95 | 0 |
| yfb | 80 | 0 |
| rnvd | 48 | 0 |
| pfof | 40 | 0 |
| pulisic | 29 | 24 |
| ronaldo | 29 | 23 |
| all | 321 | 91 |

- Yamal is the demo clip: always test. So are Pulisic's front view, Ronaldo's slow side view, and frames within 2 of ones already marked by hand or held out.
- Other Pulisic and Ronaldo views of the same kick are in training. Only Yamal is a clip training never sees.
- Shots give 4 to 12 pictures each, mostly 8 or 9, not 10 to 12 plus 3 to 4: that would have passed the 450 limit.
- Left out: seriea_9, yamal_9 and pfof_1 (under 60 pixels tall), seriea_10 (a defender was followed), yfb_5 (blur), yamal_5 and rnvd_9 (no usable frames).

## Proposals
- ViTPose+ huge gives the 17 body joints. It looks at the picture upright and, if unsure or he leans, turned.
- The whole-body ViTPose (`pipeline/vitpose_wholebody/`, local, free) gives toes and heels for **all 412 pictures**. It tries upright, upside down and the body's turn, and keeps the surest.
- The feet take the left/right names of the 17-joint body.
- Small toes are stored under `extra`. They are not shown or corrected, and only exported if named in `--order`.
- 113 pictures also have a SAM 3D Body answer. It is now only a second opinion. The key helper stopped at its limit of 1500 fal calls, so the rest have none. No more are planned.

## Flags
- Body joint: ViTPose's confidence is under 0.5, or SAM 3D Body is over 8% of his height away.
- Toe or heel, with a SAM 3D Body answer: the two are over 5% apart.
- Toe or heel, without one: confidence under 0.5, further from the ankle than a foot reaches (22% toe, 14% heel), or nearer the other ankle.
- Any joint outside the video frame, or left and right in doubt.

On the 36 hand-marked Pulisic pictures (69 ankles, 60 toes, 79 others; a real miss is over 10% of his height):

| rule | real misses | joints flagged | misses caught | flags that are real |
|---|---|---|---|---|
| with SAM 3D Body | 12 | 33 | 4 (33%) | 12% |
| without (299 of the 412 pictures) | 12 | 16 | 6 (50%) | 38% |

- **The flags are weak: they miss half or more of the real mistakes.** Unflagged does not mean right.
- Toes: 6 misses of 60, 5 caught without SAM 3D Body, 3 with. Ankles: 3 misses, 1 caught either way. Other joints: 3 misses, none caught.
- Some choices (8%, turns, side names) were made on these same 36, so the numbers flatter. They say nothing sure about other clips.
- `handmarks/README.md` says the marks are not for choosing thresholds. That was one asked-for exception; the foot limits were set before this check.
- No heel was ever marked by hand, so heel accuracy is unknown.

## The page
`python3 -B training/labels/server.py`, then http://127.0.0.1:8774. `?` shows the keys.
It asks for a short list of 40 pictures (`shortlist.json`, made once): about 13 minutes at a guessed 20 s each, then his real pace.
24 are Yamal (contact, one before, one after per shot; a hand-checked test set), 11 Serie A, 4 yfb, 1 Ronaldo (all at or nearest contact).
"More pictures (optional)" at the end goes on with the rest: 285 flagged first, then 127 unflagged. All pictures are listed behind `?`.
A joint can be marked hard to tell (`n`, state `unsure`, added 12-24): the export writes it as not labelled, like a joint that is not there.
Each action is saved in `corrections/<picture id>.json`. Reloading goes to the first picture not done.

**Sides check** (`/?q=sides`): 80 training pictures (`sides_list.json`), one question: are his left and right the right way round? About 7 minutes at 5 s each.
It holds the 6 where 3D disagrees with the label, 45 where the stock model does, then 29 seen from behind (from `training/pose_finetunes/v5/sides_all.json`).
Keys: `s` swaps all, `l` legs with hips, `h` hips only (added 12-24: the hips can be right when the legs are not), `a` arms. The hips' state is read back from the saved joints, not from `swapped`.
Answers go under `sides` in the same file; joint positions are not confirmed by it. A swap of the arms also swaps eyes and ears, which are not drawn.
`export.py --sides-checked` uses these answers and leaves out "cannot tell". Without it they are ignored.

**Legs from nothing** (`/?q=blind`, added 12-24): the 25 corrected Lamine Yamal pictures again, with nothing drawn. Eight clicks each: hips, knees, ankles, big toes. About 13 minutes at a guessed 30 s each.
The page is never sent a proposal or a correction. Answers go to `blind/`. Order: `blind_list.json`, never two of a shot in a row.
`python3 -B training/labels/blind_compare.py` compares them with his corrected answers (as he left them, and after the model's review) and with ViTPose, in % of his height. It cannot split the proposals' pull from ordinary click error.

**Second sides check** (`/?q=sides2`, added 12-24): the 47 Bellingham training pictures without an answer (`sides2_list.json`), shots where he swapped legs first. The page says 4 minutes; at his pace on the earlier Bellingham ones (9 s) it is 7. All Bellingham look-again pictures were already answered.
Both lists were made once by `flight_lists.py`. All pages work without internet; only the video link needs it.

## Commands (from the project folder)
    pipeline/workflow/.venv/bin/python -B training/labels/propose.py feet    # toes and heels, local
    pipeline/workflow/.venv/bin/python -B training/labels/propose.py join    # corrections already made are kept
    pipeline/workflow/.venv/bin/python -B training/labels/export.py         # training pictures only, nothing is uploaded

Export leaves out flagged pictures he has not accepted. Unflagged ones go in unseen (101 now), mistakes included.
`--only-checked` writes only pictures a person confirmed or corrected, and counts them per clip and split. Test pictures are never written.

Money: fal about $2.46, counted as calls times the $0.02 list price, not read from a bill. Live chain on yfb, pfof and rnvd: $1.41.

## Limits and things to revisit
- A hidden foot is often placed on another player's boot, and a blurred one on his other foot. Those seen by eye were flagged.
- With SAM 3D Body, low foot confidence is not a flag. Adding it might catch more; not tried, to avoid tuning on the 36 again.
- Test pictures are mixed into the queue. If time is short, putting training first would help more.
- Running `select.py pick` again can change the pictures and orphan corrections.
