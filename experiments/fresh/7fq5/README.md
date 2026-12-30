# A clip nothing was built on: Lamine Yamal v France

This is the first result of the clip-selection pipeline on a video it had never seen. The pipeline cuts the video into shots, picks the shots that show the kick, finds the contact frame (where foot meets ball) and solves the camera (where it stood and how it was zoomed). Every setting was frozen first ([run/plan.md](run/plan.md), project commit bdffcee). The right answers were labelled by eye by a separate agent that had not seen the run ([truth/](truth/README.md)).

Clip: 6244 frames at 59.94 fps, 15 shots. Score it again from the project folder with `python3 experiments/fresh/7fq5/score.py` (writes [score.json](score.json)).

## Result (this clip only)

| step | measure | result |
|---|---|---|
| Cuts, our detector | labelled transitions found / false alarms | 14 of 14 / 0 |
| Cuts, TransNetV2 (a published cut model) | same | 14 of 14 / 0 |
| Picker | shots that show the kick, picked / picked without it | 10 of 10 / 0 |
| Contact finder, all runs (3 on each of 10 shots) | runs that gave a frame | 16 of 30 |
| | of those, on target | 14 of 16 |
| | shots with at least one frame | 6 of 10 |
| Contact finder, chosen frame (run 1's) | shots with one, and on target | 4 of 10, all 4 on target |
| Camera | frames accepted | 4 of 34 (in 2 of the 6 shots tried) |
| Cost of outside models | | $1.34 |

"On target" means within 1 frame of the label in a real-speed shot, 2 in a slow-motion shot. "Accepted" means the camera passed the pipeline's own checks. There is no hand-solved camera for this clip, so the 4 were not checked for correctness.

## What it shows

- **Cutting and picking held** on this clip. Our detector and TransNetV2 scored the same.
- **The contact finder's chosen frames were right, but it was often silent.** All 4 chosen frames are close views (kicker 600 to 755 px tall). The other 6 shots are wide views (35 to 125 px) with no chosen frame.
- **Not every answer it gave was right.** The 2 misses are runs 2 and 3 on the smallest kicker (35 px), 5 and 7 frames late.
- **No frame from any run in 4 shots:** live wide (kicker 100 px), high side wide (95 px), low behind the goal (60 px), high diagonal behind the kicker (110 px).
- **No camera at any chosen contact frame.** The 4 accepted cameras are in two wide shots (shots 6 and 9, numbering from 0), neither with a chosen frame. One of them, frame 3067, is on a contact frame that run 2 found and the label agrees with.
- The camera step was tried only on the 6 shots that had a frame from some run. The other 4 wide shots were never tried.

## Assumptions that broke on a new clip ([run/log.md](run/log.md))

1. All three contact prompts say the kick is an overhead (bicycle) kick. This one is not. The first step, asking for a box around the kick, returned nothing in 24 of 30 runs (0 of 31 on the development clips). That the wording caused it is not proven.
2. The contact step assumed a fixed list of 11 shots with hand-marked contact frames.
3. The camera step assumed every frame has a hand camera. No script passed results from picker to contact to camera; each hand-over had to be written.
4. There was no rule fixed in advance for choosing among three contact answers.

The log also lists settings tied to the old footage (logo position, ignored picture edges, grass colour, pitch size) whose effect here was not measured.

## Limits

- One clip, one kick.
- The labels are one AI model's judgement by eye. Its second look was not independent.
- The contact prompts were written for an overhead kick and were not edited.
- Scripts were copied and lightly changed to take a new video ([run/changes.md](run/changes.md)).

## A second clip, labelled only

[../4ow3/truth/](../4ow3/truth/README.md) labels a second clip's kick shots the same way: 13 of 16 shots show the strike. Nothing has been run on it. Its old test-set contact frames turned out to be 10 to 45 frames late (all 12 shots that had one).
