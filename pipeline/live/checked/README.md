# One full run of the final code, started from the demo page

2026-12-23, Lamine Yamal clip (`7fq5`), mode "Live" on `app/explorer/live.html`. Events as the page received them: `7fq5_page_run_20261223.events.jsonl`.
Scored against `experiments/fresh/7fq5/truth/7fq5-PfVlCg.json` (labelled separately, before this code existed).

| step | result | last result at |
|---|---|---|
| cuts | 15 shots, as labelled | 4 s |
| kick shots picked | 10 of 10, none wrong | 29 s |
| contact frame | 9 of 10 within 1 frame; 1 silent (low view behind the goal, kicker about 60 px tall) | 32 s |
| camera | 5 accepted, 4 refused | 61 s |
| usable for 3D (contact and camera) | 5 shots | |

61.0 s, 46 model calls, $0.61. Accepted cameras were looked at on the page for three shots (pitch lines on the paint); not measured, since this clip has no hand-solved cameras.

# A second full run, now ending in a 3D body

Same day, same clip, same page, with steps 5 and 6 added. Events: `7fq5_page_run_to_3d_20261223.events.jsonl`.

- Front half as before: 15 shots, 10 of 10 kick shots, contact 9 of 10 within 2 frames (1 silent), 5 cameras accepted.
- Joints from the stock hosted RF-DETR keypoint model in all 5 usable shots (first at 32 s, last at 53 s).
- One 3D body at the contact instant from 5 views at 55 s. Verdict "rough": the only failed check is left against right limb lengths (forearms 18 and 31 cm). Spread per joint 2 to 9 cm. Both wrists marked doubtful.
- 55.3 s, $0.62.
- Looked at on the page in two views: the joints are on the kicker, and the 3D body drawn back into the picture is 3.1 and 5.8 px from them. There is no 3D truth for this clip.

Pulisic, where a hand-marked 3D body exists (the agent's numbers, not rechecked): with hand cameras the triangulated body is a median 8 cm from it, but the kicking leg is 80 cm off, because the pose model draws the raised leg of an upside-down player on the other leg. End to end on Pulisic the chain refused to give a body: only one view had both a contact frame and a camera.

# A full run on a second clip, with ViTPose as the pose step

Same day, Serie A clip (`4ow3`), from the page, pose model ViTPose+ huge served locally. Events: `4ow3_page_run_vitpose_20261223.events.jsonl`. Scored against `experiments/fresh/4ow3/truth/`.

- Cuts: 16 shots, as labelled. Kick shots: 13 of 13, none wrong.
- Contact: 10 of 13 within 2 frames; 2 silent; 1 four frames late.
- Cameras: 6 accepted, 7 refused. Usable shots: 6. Joints in all 6.
- 3D body from 4 views, verdict "rough": the search could not settle left against right for the arms (legs settled).
- $0.71. **319 s, not about a minute**: the machine was heavily loaded by another job at the time (load average 27; the cut step alone took 51 s against 4 s before). Not a fair timing; run again on a quiet machine.
- Not looked at on the page (the pane was hidden during the run).

# A full run ending in a moving 3D body

Same day, Lamine Yamal clip, from the page, ViTPose as the pose step, sequence on. Events: `7fq5_page_run_sequence_20261223.events.jsonl`.

- Front half as before: 15 shots, 10 of 10 kick shots, contact 9 of 10 within 2 frames, 5 cameras accepted.
- One 3D body at contact from 5 views (verdict "rough": right hip and ankle left/right not settled).
- A 3D sequence of 46 instants from 0.5 s before contact to 0.25 s after, 4 views at every instant, verdict "rough" (limb lengths drift a few cm; two views' replay speed not clear-cut).
- 126 s and about $0.62: cuts done at 13 s, contact at 38 s, cameras at 85 s, the body at 86 s, the sequence 40 s more. The machine was also running a local training job; not a clean timing.
- Looked at on the page: the body plays in a loop with the kicking foot's trail, and drawn back on the wide view it sits on the kicker. No 3D truth for this clip.

- `7fq5-toes-ball.events.jsonl`: Lamine Yamal clip, full live run from the page on 2026-12-23 22:39 with ViTPose, toes, the 3D sequence and the ball. 73.9 s, 60 cents, 46 outside calls. Contact found in 9 of 10 kick shots (shot 5 silent), 5 views, body and sequence "rough", toes in all 5 views, ball "good" from 4 views at 24.9 m/s (90 km/h). The ball event has no distance from the toe in this run (it did in the stored-run test): a wiring gap to fix.
