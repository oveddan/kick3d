# Extra training pictures labelled from the 3D runs

159 pictures, made 2026-12-24 for one overnight training. An AI looked at the 182 of the first build and at every one changed since; **no person has**. Places come from ViTPose, left and right from the chain's 3D body.

- Training set: `work/data/train/` (not in git). COCO keypoints, run C's 17 joints, same categories. **Image and annotation ids start at 0: renumber them when joining run C's set.**
- Rules: `settings.json`, fixed before any picture was cut. Added after looking (points refused by eye, and the replayed shots): `by_eye.json`. Counts, windows and files: `manifest.json`.
- To look: `work/sheet_leaning_*.jpg` (all 43), `work/sheet_others_*.jpg` (random 40), `work/all_others_*.jpg` (all 116). Left is blue, right is orange.

| clip | passed the 3D step | written | over 40 degrees | head below hips |
|---|---|---|---|---|
| Serie A | 144 | 75 | 0 | 0 |
| Bellingham | 131 | 66 | 43 | 6 |
| De Bruyne | 54 | 17 | 0 | 0 |
| Pulisic | 136 | 1 | 0 | 0 |
| Ronaldo | 20 | 0 | 0 | 0 |

- Near copies: 60 or 50 pictures a second of three kicks, really (25 for De Bruyne). `extra` in each picture gives clip, view, frame, instant and lean, for thinning.
- Eyes and ears are never labelled. Hidden joints ViTPose placed near the 3D are marked as seen, as in run C.

## Two answers that disagree with the 3D
`seriea_6` and `seriea_8` replay the very frames of `seriea_3` (+1002) and `seriea_2` (+2105). At the same moment the 3D names the legs opposite to his answer in `seriea_6_02803` (view 3, 1801) and `seriea_8_03586` (view 2, 1481); it agrees in the 3 others. By eye the 3D fits the running step better, but nobody has settled it. Those frames and 2 either side are not written; but all views share one 3D body, so if his answer at 1801 is right, up to 30 written Serie A pictures (instants 25 to 36) may have their legs exchanged.

## Revisit
- Write joints that only the 3D can place as "hidden" (flag 1). Not done here.
- Eyes and ears by run C's rule (it needs the hosted stock model).
- Instants after a crossing are thrown away. Naming each stretch by itself would keep them.
- A person should look at the sheets.

## Again
    pipeline/workflow/.venv/bin/python -B training/labels/multiview_labels/build.py      # needs the ViTPose service on 8782 only if work/vitpose.json is gone
It reads `training/labels/corrections/` as it is then: new answers remove more pictures.
