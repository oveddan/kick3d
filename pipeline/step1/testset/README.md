# Cut test set

Hand-labelled shot boundaries for eight football highlight videos, for comparing cut detectors. One `<video_id>.json` each.

## Method
Labelled by eye. No cut detector was run, and no detector output or reference list was read until the labels were written.
`make_sheets.py` decodes frames and lays them out:
1. `dense`: contact sheets over the whole video (every 5th or 10th frame), to find candidates.
2. `strip`: every frame around each candidate, to read the exact boundary.
3. `timeline`: one picture covering every frame (per-row average and centre column of each frame), to find boundaries the
   sampled sheets missed, mainly soft dissolves. Doubtful spots got another strip.

`sheets/` holds footage and is git-ignored.

## Conventions
- Frame index is 0-based decode order, as `cv2.CAP_PROP_POS_FRAMES` counts when reading from the start. The script reads
  sequentially and never seeks. For all eight files the number of frames decoded equals the count the container reports.
  Seeking with `CAP_PROP_POS_FRAMES` was not tested; a detector run for comparison should also read sequentially.
- Cut: `first == last ==` first frame of the new shot.
- Dissolve, sting, fade: `first` to `last` inclusive are the mixed or covered frames. Expect +/-2 frames on dissolve ends.
- `other`: fades to/from black, and one single black frame (nQh0yHggxbQ, 3217).
- Shots are the clean spans between transitions; shots plus gradual transitions cover every frame exactly once.
- `kind`, `framing`, `slow_motion`, `contact_frame` are judgements and much less reliable than the boundaries.
  `contact_frame` was mostly read from every 3rd to 10th frame: treat it as +/-6, worse where the note says unsure.
  It is null where no kick could be picked out.

## Counts
| video | fps | size | frames | shots | cut | dissolve | sting | other | unsure transitions |
|---|---|---|---|---|---|---|---|---|---|
| pulisic-bicycle-kick | 60 | 1920x1080 | 5310 | 13 | 5 | 6 | 1 | 0 | 0 |
| Nt8198a0acA | 25 | 1920x1080 | 3699 | 14 | 13 | 0 | 0 | 0 | 0 |
| 4ow3pfN9g88 | 50 | 1920x1080 | 7519 | 16 | 14 | 0 | 1 | 0 | 0 |
| nQh0yHggxbQ | 50 | 1920x1080 | 7754 | 14 | 10 | 1 | 1 | 1 | 1 |
| yfbTTmvIGG0 | 59.94 | 1920x1080 | 4743 | 13 | 12 | 0 | 0 | 0 | 0 |
| 6VGnwUTpIVg | 25 | 1280x720 | 4269 | 21 | 0 | 20 | 0 | 2 | 4 |
| Y1YgnpYyQfc | 29.97 | 1280x720 | 3565 | 25 | 23 | 1 | 0 | 0 | 0 |
| PfofPAS4M2I | 59.94 | 1920x1080 | 3687 | 12 | 10 | 1 | 0 | 0 | 1 |
| total | | | 40546 | 128 | 87 | 29 | 3 | 3 | 6 |

No flashes and no non-logo wipes were seen.

## How far the labels were checked
`pipeline/step1/audit/` looked at 33 of the 122 transitions (every one `ours` or `transnetv2` disagreed with, a random 15 they agreed
on, and the unsure ones). A miss shared by the labeller and the detectors would mostly not show.

## Unsure
Transitions:
- nQh0yHggxbQ dissolve 2060-2073: where it ends.
- 6VGnwUTpIVg fade in 0-33 (end) and fade out 4229-4268 (start): where the ramp begins or ends.
- 6VGnwUTpIVg dissolve 2031-2033: very faint start. Dissolve 2287-2301: long, soft, between two similar wide views.
- PfofPAS4M2I dissolve 2503-2513: both ends.

Shot attributes: live versus replay is often not decidable without a broadcast graphic, notably 6VGnwUTpIVg (an edited
compilation), PfofPAS4M2I (first four shots) and the later shots of nQh0yHggxbQ and 4ow3pfN9g88, which show more than one
goal. `kind` uses `replay_main_action` for a replay of any goal or main chance.

## Traps for a detector
- Whip pans that look like cuts in thumbnails (e.g. Nt8198a0acA around 1575, 1660, 2140, 2737; 4ow3pfN9g88 3165-3178,
  5575-5590; nQh0yHggxbQ 5400, 6335, 6495; yfbTTmvIGG0 2130, 2430, 3230).
- Animated LED ad boards and lighting or lens flare (6VGnwUTpIVg 818-841, 2783-2790) look like dissolves.

## Comparison with the earlier reference cuts (videos 1 and 2)
From `pipeline/workflow/cuts/README.md` and earlier project notes (not included), read after labelling.
- Pulisic: hard cuts 524, 880, 1205, 1380, 1524 match exactly. The reference has cuts at 1846 and 1884 where this set has one
  sting, 1842-1889: a difference of convention (it starts 4 frames earlier and ends 5 later here). All six reference
  dissolve frames (2804, 3360, 3796, 4225, 4586, 4948) fall inside the ranges here. 3360 is at the far end of 3349-3361.
  No disagreement about which boundaries exist.
- Ronaldo: the reference says 12 starts plus 3390, a real cut it had lacked; this set has those 13. The shot starts listed
  in those notes match exactly. The 12-item list itself was not found in the repository, so it was not checked item by item.
- Contact frames (Pulisic), reference / here: 273/274, 2664/2664, 3206/3202, 3654/3659, 3912/3918. The second was first put
  at 2671 here; looking at every frame again showed the reference was right.
