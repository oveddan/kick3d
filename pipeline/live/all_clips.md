# The live chain on all seven clips (2026-12-24)

**Usable 3D kick: 3 of 7 clips (Yamal, Ronaldo, Serie A). Two more are borderline (Pulisic, De Bruyne). A ball worth showing: 3 of 7 (Yamal, Ronaldo, Serie A). Bellingham and Vinícius give nothing usable.**

Run: `pipeline/live/run.py VIDEO --pose vitpose --sequence --cap 1.0`, one clip at a time, nothing tuned. Every run below reached `done` with no HTTP 402 and no crash. Serie A, Bellingham, Vinícius and De Bruyne are the clean reruns (`pipeline/live/out/all-clips/<name>-clean/`), made after commit 3b4fa42 added the `ours` pose choice. Yamal with ViTPose was not rerun (`pipeline/live/checked/7fq5-toes-ball.events.jsonl`).

How unseen these are: Yamal and Pulisic are clips the chain was developed on; Ronaldo and Pulisic shots were used to develop the contact step; the 3D sequence had been run on Serie A.

## Table

"Contacts" is frames given / kick shots picked; "on truth" is within 2 frames, of the given frames that have a truth.

| Clip | s | $ | shots / picked | contacts (on truth) | cameras | 3D body (views) | sequence (instants) | toes: views, 3D | ball: verdict, views, m/s |
|---|---|---|---|---|---|---|---|---|---|
| Yamal, ViTPose | 74 | 0.60 | 15 / 10 | 9/10 (9 of 9) | 5 | rough (5) | rough (46) | 5; both | good, 4, 24.9 |
| Yamal, `ours` | 95 | 0.62 | 15 / 10 | 10/10 (9 of 10) | 5 | good (5) | rough (46) | 5; both | good, 4, 24.8 |
| Pulisic | 56 | 0.40 | 14 / 6 | 4/6 (4 of 4) | 2 | rough (2) | rough (44) | 2; left only at contact | rough, 2, 18.6 |
| Ronaldo | 77 | 0.42 | 14 / 8 | 6/8 (5 of 6) | 4 | good (4) | rough (9) | 4; both | rough, 4, 20.3 |
| Serie A | 71 | 0.70 | 16 / 13 | 13/13 (11 of 13) | 6 | rough (6) | rough (37) | 6; both | rough, 2, 18.0 |
| Bellingham | 61 | 0.59 | 13 / 11 | 9/11 (3 of 8, weak labels) | 2 | rough (2) | refused | 2; no | refused |
| Vinícius | 50 | 0.41 | 11 / 8 | 5/8 (0 of 3, weak labels) | 1 | refused | refused | 1; no | refused |
| De Bruyne | 112 | 0.45 | 11 / 8 | 6/8 (no truth) | 4 | rough (4) | rough (19) | 4; both | rough, 2, 33.6 |

## The pose choice `ours` on Lamine Yamal

One full paid run each (`pipeline/live/pose_models.md`; outputs in `pipeline/live/out/all-clips/yamal-ours/`).

| | ViTPose | ours |
|---|---|---|
| seconds / cost | 74 / $0.60 | 95 / $0.62 |
| 3D body, views | rough (right ankle left/right unsettled), 5 | **good**, 5 |
| sequence | rough, 46 instants | rough, 46 instants |
| ball | good, 4 views, 24.9 m/s | good, 4 views, 24.8 m/s |

The 21 s are not mostly the pose model: the contact and camera answers came later in this run. `ours` also got a contact frame on shot 5, 9 frames late, which is the contact step and not the pose model. Toes and the motion still come from ViTPose.

## What the truth is

- **Yamal:** `experiments/fresh/7fq5/truth/`, labelled by an AI by eye before the code existed.
- **Pulisic:** contact frames 273, 2664, 3206, 3654, 3912, 4361; hand-marked 3D body. Kicking leg: right.
- **Ronaldo:** frames marked earlier by an AI from every frame (431, 1176, 1458, 2704, 3160, 2924; `training/labels/shots.json`). Against the rougher cut test set (+/-6) it is 3 of 6. Kicking foot: right.
- **Serie A:** `experiments/fresh/4ow3/truth/`, an AI by eye from every frame.
- **Bellingham, Vinícius:** only the cut test set's contact frames (AI by eye, +/-6, many marked unsure). A miss of 12 to 44 frames may be partly the label.
- **De Bruyne:** none.
- Kicking foot is not recorded for Serie A, Bellingham, Vinícius or De Bruyne.

## Per clip

- **Yamal:** a believable 3D kick with a ball. Kicking foot named left. First thing wrong (ViTPose): shot 5 gets no contact frame.
- **Pulisic:** a 3D body and a ball, neither to be trusted as shown. Kicking foot named right (correct). Against the hand-marked body: median 8 cm, worst 23 cm (right wrist), kicking ankle 16 cm. All 12 joints are flagged doubtful and one arm is drawn as a zigzag. The ball goes 16 degrees downward and 56 degrees off straight at goal: I would not show that number. First thing wrong: cameras refused on shots 9 and 11.
- **Ronaldo:** a believable 3D kick with a ball. Body "good" from 4 views; kicking foot named right (correct). The motion is poor: 9 instants only, forearm length swings from 25 to 43 cm. Ball "rough", 20.3 m/s. First thing wrong: no contact on shot 3; shot 5's frame (1526) is wrong.
- **Serie A:** a believable 3D kick with a ball. Body on the player in the pictures, from 6 views; kicking foot named left. Ball 18.0 m/s, close to the 17.4 and 17.6 of the two earlier runs, though marked "rough" this time (2 views, centre 10 cm from the ankle). First thing wrong: shots 4 and 7 have contact frames 70 late and 30 early, the same two as before.
- **Bellingham:** nothing usable. 9 contact frames but only 2 cameras, so every joint is flagged, and there is no motion and no ball. First thing wrong: no contact on shots 1 and 2 (an earlier run had both), then cameras refused on 7 of 9.
- **Vinícius:** nothing usable. One camera, so no 3D. First thing wrong: no contact on shots 0, 2 and 6, then cameras refused on 4 of 5.
- **De Bruyne:** borderline. For the first time there is a 3D body and motion, on the player in the pictures from 4 views, kicking foot named right. But the chain says left and right may be mirrored, one view misses by 8% of his height, the motion shakes and does not agree with the contact body, and the ball is 68 cm from the ankle at 33.6 m/s (121 km/h), which I would not show. First thing wrong: no contact on shots 5 and 6, two cameras refused.

## Failures common to two or more clips, most frequent first

1. **Cameras refused** (7 of 7 clips, about 28 shots that had a contact frame), nearly always "0 markings confirmed on real paint": close and low views. It leaves Vinícius with no 3D and Bellingham and Pulisic with 2 views.
2. **Contact frame missing or wrong** (7 of 7). No frame on about 12 picked shots; clearly wrong frames on Ronaldo and Serie A; the answers also change from run to run (Bellingham).
3. **Limbs change length in the motion** (5 of the 5 clips that got a motion): every sequence is "rough".
4. **Ball speed shown when the ball is not "good"**: `use: true` on every "rough" ball (Pulisic, Ronaldo, Serie A, De Bruyne). Clearly should not be shown on Pulisic and De Bruyne.
5. **Left and right not settled** (Yamal with ViTPose, Serie A, De Bruyne).

## Earlier, not clean

The first pass (2026-12-23) lost shots to refused calls (HTTP 402) on Serie A, Bellingham, Vinícius and De Bruyne, both first try and retry. Those runs are in `pipeline/live/out/all-clips/<name>/` and `<name>-run1/` and are not counted above. Pulisic and Ronaldo had no 402.
