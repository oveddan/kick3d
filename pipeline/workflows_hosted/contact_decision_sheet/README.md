# The decision block on the contact sheet: "which tile?"

Written 2026-12-28 before any answer was seen. Results are added below the line.

`kick3d-contact-exact` (29 of 35) with the block that reads the two contact sheets changed from `google_gemini@v8` (`gemini-4-argon`, text) to `decision_model@v1` (`question_type: choice`). Two definitions, one a model: `gemini-decision-2`, `gpt-6-luna`. Inline only, nothing saved.

**Fixed**
- **Stages.** 1: six frames, where is the kicker? This asks for boxes, which no choice question can give, so it stays on the Gemini block. 2: 24 tiles spread over the stretch. 3: the 24 consecutive frames round the tile named in 2. Stages 2 and 3 are the decision block. Three model calls a kick, as before.
- **Question.** The existing wording, word for word, but its last line (the JSON reply) becomes: `Answer with the number of that tile, or "none of these" if the boot never meets the ball in these tiles.`
- **Options.** "1" to "24" and "none of these": 25 (the block's source allows 2 to 255).
- **Rule.** The option the block chooses. "none of these" in stage 2 or 3 gives no frame, as null does today. A small block (`ChoiceAsText`) writes the choice in the form the old blocks read; how sheets are made and how a tile becomes a frame is their unchanged code.
- **Score.** Right = the frame is within 2 of the reference frame; no frame = wrong. 35 strong kicks, one run each.
- **Probabilities kept.** Of the chosen tile, and of the tile that shows the reference frame, in stage 3 (0 of 35 can be asked when that frame is not on the sheet: then empty).

**Second test, also fixed beforehand ("same pictures")**: in the run above stage 1 is asked again and stage 3's sheet depends on stage 2's answer, so its sheets are not the pictures the Gemini block saw. So the two sheets stored from the 29 of 35 run are also given to the decision block, same questions, in one request. Scored on the stored last sheet alone. This is the comparison where only the block differs. Which frame each stored tile shows is worked out by finding the tiles the two stored sheets have in common.

---

## Result (2026-12-28, 140 hosted requests, one run each, no request failed)

`sheet.py table`; every answer in `results.json`. Nothing in the question, options or rule was changed after the first answer. One fix to the bookkeeping, before scoring: `offsets` did not know the sheet used when the first sheet gave no tile (Lamine Yamal 5).

Right = within 2 frames. "Whole" = the full chain with the block swapped. "Same pictures" = the two sheets stored from the 29 of 35 run.

| clip | Gemini block, sheets | whole, `gemini-decision-2` | whole, `gpt-6-luna` | same pictures, `gemini-decision-2` | same pictures, `gpt-6-luna` | strips | each frame alone |
|---|---|---|---|---|---|---|---|
| Lamine Yamal | 9/10 | 7/10 | 3/10 | 8/10 | 5/10 | 5/10 | 2/10 |
| Pulisic | 6/6 | 2/6 | 2/6 | 2/6 | 4/6 | 4/6 | 6/6 |
| Ronaldo | 6/6 | 5/6 | 4/6 | 5/6 | 4/6 | 5/6 | 6/6 |
| Serie A | 8/13 | 1/13 | 0/13 | 1/13 | 3/13 | 3/13 | 3/13 |
| **all** | **29/35** | **15/35** | **9/35** | **16/35** | **16/35** | **17/35** | **17/35** |
| no frame given | 1 | 6 | 14 | 3 | 9 | 1 | 1 |
| median s a kick | 31 | 15 | 12 | 2.4 (last two stages only) | 1.4 (same) | 7 | 13 |
| model calls a kick | 3 | 3 | 3 | 2 | 2 | 69 | 141 |

- The probability of the chosen tile, `gemini-decision-2`, whole: right 0.25 to 0.92 (middle 0.42), wrong 0.18 to 0.67 (middle 0.27). They overlap. `gpt-6-luna`: right 0.08 to 0.24, wrong 0.08 to 0.24.
- "Same pictures" leans on the Gemini block: its last sheet was placed by that block's first-sheet answer.
- The block has no thinking setting; the Gemini block ran with `thinking_level: low`. So the difference may be the model or the thinking, not the question form.

Looked at afterwards:
- On the stored last sheets, always answering tile 14 (where the first sheet's tile was put) gives 23 of 35: the second look by the decision block is worse than none.
- `gemini-decision-2` is mostly a little late: whole, 12 of its 14 wrong frames are late, and 24 of 35 are within 4 frames (Gemini block 30). Same pictures: 26 within 4.
- `gemini-decision-2`, whole, at a probability of 0.5 or more: 6 right, 1 wrong (that one is 169 frames off).
