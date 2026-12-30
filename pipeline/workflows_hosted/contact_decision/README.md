# Gemini Decision 2 inside a hosted Workflow

**It runs** (probed 2026-12-27, 4 hosted requests, `probe.py`, full requests and answers in `results.json`). Its accuracy on the contact frame was **not** measured.

    {"type": "roboflow_core/decision_model@v1", "name": "ask", "media": "$inputs.sheet",
     "model_version": "gemini-decision-2", "question_type": "predicate", "question": "In tile 36, has ...?",
     "api_key": "rf_key:account"}

| block, model | pictures | HTTP | seconds | probability of yes |
|---|---|---|---|---|
| `decision_model@v1`, `gemini-decision-2` | 1 | 200 | 2.1 | 0.21 |
| `decision_model@v1`, `gpt-6-luna` (control) | 1 | 200 | 1.6 | 0.00 |
| `open_ai_decisions@v1` (the block of 12-24, control) | 1 | 200 | 1.7 | 0.00 |
| `decision_model@v1`, `gemini-decision-2` | 2 | 200 | 2.2 | 0.21, 0.96 |

- `rf_key:account` is accepted: Roboflow's own key, so by the block's description paid from credits. The charge itself was not looked at.
- One question a block. A list of pictures is accepted, but the source gives each picture its own model request, so the model still does not see the frames of a shot together, as it does in `pipeline/live/contact.py`. Only a recorded clip does that (read in the source, not run).
- The block is in the public source at v1.12.0 (2026-12-23) and not at v1.11.0; the package installed here is 1.10.2.
- The block list (`/workflows/blocks/describe`) was not read: the key helper refuses that path.

## Does it read the picture? Yes, but one frame does not tell it whether the ball was struck

`sees.py`, 10 more hosted requests, 2026-12-27. Ronaldo, slow side view, contact at frame 2704; one shot only. Same question text for every picture in a row.

| question | -60 | -40 | -25 | +6 | +8 | +10 | grey picture |
|---|---|---|---|---|---|---|---|
| "Has the ball already been struck by the kicker's foot in this picture?" (fixed before any answer) | 0.98 | 0.98 | 0.72 | 0.96 | 0.98 | 0.98 | 0.47 |
| "Is a goal frame with a net visible in this picture?" (added after seeing the first row) | 0.99 | - | - | 0.01 | - | - | 0.08 |

- The second row can only be answered from the picture, and all three are right.
- The first row does not separate before from after. In the "before" frames the ball is in the air from the cross, so "already struck" may be read as the cross; that reason was not tested.
- Before asking, two "after" frames (+18, +26) were swapped for +6 and +8, because the ball had left the picture.
- Answers: `sees.json`, `sees_goal.json`.

## All frames as a batch, reduced to one frame inside the Workflow (2026-12-27)

**It works as one request a shot. As an exact step it is worse than the sheets method: 17 of 35 for both variants, sheets 29.**

`batch.py`, `kick3d-contact-strips.json`, `kick3d-contact-touching.json`; a row a shot with every answer in `batch_results.json`. Nothing is saved on Roboflow.

- **How:** a batch of pictures, `decision_model@v1` (one question a picture, 16 at a time), then a custom Python block that takes all answers (`is_dimensionality_reference` on the answers, `output_dimensionality_offset: -1`) and returns one frame. It worked first time; the dimension-collapse block was not needed or tried.
- **Limits met:** none on size. Up to 169 pictures, 13 MB of JPEG and 26 s in one request, nothing split. One HTTP 429 (rate limit) in 97 requests; it worked when sent again.
- **strips:** 5 consecutive frames side by side, a new strip every 2 frames. "Does this player's foot strike the ball within this strip...?"
- **touching:** every frame alone. "Is this player's foot touching the ball in this picture?"
- **Rule, both:** the neighbours of the highest answer down to 0.9 of it, their weighted middle; no frame under 0.5.
- Questions, rule and pictures were fixed before scoring. One change before it: square strip tiles became the sheets method's 16:9 tiles, after an unlabelled De Bruyne shot showed the kicker cut off.
- **Stretch:** 2.2 s before to 0.6 s after the rough frame, which is what the hosted exact step looks at. (0.75 s and 0.05 s are the laptop chain's numbers; scored below from the same answers.)
- **Boxes:** the six stored by the sheets design run by script; the one-request version kept only one box a shot.

Right = within 2 frames of the reference frame. "Sheets" is `kick3d-contact-exact`, existing numbers. Triples are sheets, strips, touching.

| clip | sheets | strips | touching | no frame given | median s a shot | model calls a shot |
|---|---|---|---|---|---|---|
| Lamine Yamal | 9/10 | 5/10 | 2/10 | 1, 1, 1 | 37, 8, 14 | 3, 83, 169 |
| Pulisic (sheets tuned on it) | 6/6 | 4/6 | 6/6 | 0, 0, 0 | 32, 9, 16 | 3, 83, 169 |
| Ronaldo | 6/6 | 5/6 | 6/6 | 0, 0, 0 | 31, 5, 7 | 3, 34, 71 |
| Serie A (sheets tuned on 7 of 13) | 8/13 | 3/13 | 3/13 | 0, 0, 0 | 29, 7, 12 | 3, 69, 141 |
| **reliable, all** | **29/35** | **17/35** | **17/35** | 1, 1, 1 | 31, 7, 13 | 3, 69, 141 |
| reliable, sheets not tuned on | 18/22 | 11/22 | 9/22 | 1, 1, 1 | 33, 7, 12 | 3, 66, 136 |
| Bellingham (weak) | 3/10 | 2/10 | 3/10 | 1, 0, 0 | 31, 8, 13 | 3, 80, 162 |
| Vinícius (weak) | 1/3 | 1/3 | 1/3 | 0, 0, 0 | 27, 7, 10 | 3, 64, 131 |

De Bruyne has no reference frames. One run each. Every method starts from the rough frame (one more request). Sheets finds the kicker itself; the two new ones were given his box, so their seconds and calls leave that out.

- **Why "touching" fails:** it finds a real touch, but not always the kick. On six Serie A shots it answers exactly 30 frames early, on Lamine Yamal 6 and 8 105 early. Five of these were looked at: in all five the kicker is controlling the ball. On the two volleys (Pulisic, Ronaldo), with one touch each, it is 12 of 12.
- **Laptop chain's shorter stretch, same answers:** strips 16, touching 19 of 35. The reference frame is inside it on only 27 of 35 (34 in the long one).
- **Looked at afterwards:** taking the single highest picture instead of the rule gives strips 21, touching 18. Still under 29.
- A possible use, not tested: "touching" on the few frames round a kick already found by the sheets.
