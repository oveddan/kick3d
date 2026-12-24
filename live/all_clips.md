# The live chain on all seven clips (2026-12-23)

**Usable 3D kick: 3 of 7 clips (Yamal, Ronaldo, Serie A), with Pulisic borderline. A ball worth showing: 3 of 7 (Yamal, Serie A; Ronaldo only "rough"). Bellingham, Vinícius and De Bruyne gave nothing usable.**

**Four clips were not tested cleanly.** The outside model account ran out of credit mid-run (HTTP 402, "would exceed your available credits given your current in-flight requests") on Serie A, Bellingham, Vinícius and De Bruyne, so shots were silently skipped. Each was run once more after 30 s and hit 402 again. Both runs are listed. Bellingham and De Bruyne say little about the chain itself.

Run: `live/run.py VIDEO --pose vitpose --sequence --cap 1.0`, one clip at a time, no code changed. Outputs in `live/out/all-clips/<name>/` (`<name>-run1` is the first attempt). Yamal was not rerun: `live/checked/7fq5-toes-ball.events.jsonl`.

How unseen these are: Yamal and Pulisic are clips the chain was developed on; Ronaldo and Pulisic shots were used to develop the contact step; the 3D sequence had been run on Serie A.

## Table

"Contacts" is frames given / kick shots picked; "on truth" is within 2 frames, of the given frames that have a truth. "402" is the number of shots lost to credit at the picker or contact step. Every run reached `done`; no crashes.

| Clip | s | $ | shots / picked | contacts (on truth) | cameras | 3D body (views) | sequence (instants) | toes: views, 3D | ball: verdict, views, m/s | 402 |
|---|---|---|---|---|---|---|---|---|---|---|
| Yamal | 74 | 0.60 | 15 / 10 | 9/10 (9 of 9) | 5 | rough (5) | rough (46) | 5; both | good, 4, 24.9 | 0 |
| Pulisic | 56 | 0.40 | 14 / 6 | 4/6 (4 of 4) | 2 | rough (2) | rough (44) | 2; left only at contact | rough, 2, 18.6 | 0 |
| Ronaldo | 77 | 0.42 | 14 / 8 | 6/8 (5 of 6) | 4 | good (4) | rough (9) | 4; both | rough, 4, 20.3 | 0 |
| Serie A, run 1 | 63 | 0.64 | 16 / 13 | 9/13 (6 of 9) | 3 | rough (3) | rough (37) | 3; both | good, 3, 17.4 | 4 |
| Serie A, retry | 66 | 0.57 | 16 / 12 | 6/12 (6 of 6) | 4 | rough (4) | rough (38) | 4 (one foot in one of them); both | good, 3, 17.6 | 6 |
| Bellingham, run 1 | 57 | 0.38 | 13 / 7 | 4/7 (1 of 4) | 3 | rough (3) | rough (42) | 3 (one foot in one of them); left only at contact | rough, 3, 17.4 | 7 |
| Bellingham, retry | 28 | 0.11 | 13 / 3 | 0/3 | 0 | refused | refused | none | refused | 12 |
| Vinícius, run 1 | 62 | 0.35 | 11 / 7 | 5/7 (0 of 3) | 0 | refused | refused | none | refused | 4 |
| Vinícius, retry | 49 | 0.33 | 11 / 7 | 5/7 (0 of 2) | 1 | refused | refused | 1; no | refused | 4 |
| De Bruyne, run 1 | 44 | 0.17 | 11 / 3 | 2/3 (no truth) | 1 | refused | refused | 1; no | refused | 6 |
| De Bruyne, retry | 48 | 0.14 | 11 / 4 | 0/4 | 0 | refused | refused | none | refused | 8 |

This job cost $3.50 (the Yamal run was earlier).

## What the truth is

- **Yamal:** `fresh/7fq5/truth/`, labelled by an AI by eye before the code existed.
- **Pulisic:** contact frames 273, 2664, 3206, 3654, 3912, 4361; hand-marked 3D body. Kicking leg: right.
- **Ronaldo:** frames marked earlier by an AI from every frame (431, 1176, 1458, 2704, 3160, 2924; `labels/shots.json`). Against the rougher cut test set (+/-6) it is 3 of 6. Kicking foot: right.
- **Serie A:** `fresh/4ow3/truth/`, an AI by eye from every frame.
- **Bellingham, Vinícius:** only the cut test set's contact frames (AI by eye, +/-6, many marked unsure). Weak evidence: a miss of 12 to 36 frames may be partly the label.
- **De Bruyne:** none.
- Kicking foot is not recorded for Serie A, Bellingham, Vinícius or De Bruyne.

## Per clip

- **Yamal:** a believable 3D kick with a ball. Kicking foot named left. First thing wrong: shot 5 gets no contact frame.
- **Pulisic:** a 3D body and a ball, neither to be trusted as shown. Kicking foot named right (correct). Against the hand-marked body: median 8 cm, worst 23 cm (right wrist), kicking ankle 16 cm, which is better than its own flags suggest. But only 2 cameras were accepted, all 12 joints are flagged doubtful, and one arm is drawn as a zigzag. The ball goes 16 degrees downward and 56 degrees off straight at goal: I would not show that number. First thing wrong: cameras refused on shots 9 and 11 (no paint found).
- **Ronaldo:** a believable 3D kick with a ball, the best new result. Body "good" from 4 views and on the player in the pictures; kicking foot named right (correct). The motion is poor: 9 instants only (-0.12 to 0.2 s), forearm length swings from 25 to 43 cm. Ball "rough" (miss up to 8.9 cm), 20.3 m/s. First thing wrong: no contact on shot 3; shot 5's frame (1526) is wrong.
- **Serie A:** a believable 3D kick with a ball in both runs, and the two agree (17.4 and 17.6 m/s). Kicking foot named left. Body on the player in the pictures. First thing wrong: run 1, shots 4 and 7 had contact frames 70 late and 30 early; both runs, credit.
- **Bellingham:** nothing usable. Run 1 gave a body and a speed, but in the pictures the raised kicking leg is not followed at all: the skeleton lies flat while the boot is up at the ball. Kicking foot named right. Ball "rough": centre 46 cm from the ankle. The retry lost every contact frame to credit. First thing wrong: credit, and then the legs.
- **Vinícius:** nothing usable. Contact frames were found; cameras were refused (mostly "0 markings confirmed on real paint"): 0 of 5 in run 1, 1 of 5 in the retry. This is the chain failing, not credit.
- **De Bruyne:** nothing usable. At most one camera, so no 3D. Credit took most shots at the picker, so this is not a fair test.

## Things that would mislead a viewer

The ball event says `use: true` on Pulisic and Bellingham as well, so the page would show a launch speed for both.
