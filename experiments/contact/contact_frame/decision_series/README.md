# The last look as a series of separate pictures, asked of a decision model directly

Written 2026-12-28 before any answer was seen. Results are below the line.

Outside any Workflow: one request to OpenRouter's decisions API (`POST /api/v1/decisions`) with every frame as its own picture. A Workflow's decision block takes one picture a call.

**Fixed**
- **Kicks.** The 35 strong ones. Right = within 2 frames of the label; within 4 is also counted; no frame = wrong.
- **Frames.** The 24 consecutive frames of the last sheet stored from the 29 of 35 run (`../../../../pipeline/workflows_hosted/contact_exact/out/exact`), the ones "same pictures" used. That sheet was placed by the Gemini block's first look, so finding the stretch is not tested here. The label is among the frames for 33 of 35.
- **Crop.** The sheet's own window. The kicker boxes of that run were not stored, so each window was found by matching the tile to the frame (`crops.py`), and first and last tiles of five kicks were compared by eye. Cut from the 1920-wide film at its own size, no smaller than the sheet's tile (480 wide) and no larger than 768, JPEG quality 90.
- **Request.** `state`: "Frame 1:", picture, "Frame 2:", picture, ... "Frame 24:", picture.
- **Question**, type `choice`: "These are consecutive frames of a soccer kick, in order. In which frame does the foot first touch the ball?"
- **Options.** "1" to "24" and "none of these". The probability of each is kept.
- **Rule.** The option the model chooses. "none of these" gives no frame.
- **Second rule, reported apart.** The probability-weighted middle of the numbered options at or above 0.9 of the top one, rounded to a frame. No frame if the top one is "none of these".
- **Models.** `~typesafe/jev-latest`, `google/gemini-decision-2`, `openai/gpt-6-luna-decisions`: in OpenRouter's list on this day with picture input and decision output. One run each, and a second run on yamal 1, pulisic 0, ronaldo 0, seriea 0 and seriea 2.
- **If too many pictures or too much data:** one change, stated, and both reported.

**Not the same as the sheets run**
- The sheet's question is longer (what to look at, that dribbling touches are not the kick) and carries a description of the shot. This one is a single line with neither.
- The pictures here are as large as or larger than the tiles, and compressed once less.
- Always answering tile 14 of these sheets gives 23 of 35 (measured earlier, in `contact_decision_sheet`): the first look already puts the kick near there.

---
**The one change** (after the first 9 requests, before any scoring). Jev refuses the narrow crops: HTTP 400, "Invalid image dimensions", at 480 by 270; it took 768 by 432, and the first informal try took 512 by 288. All 24 pictures and the 0.5 to 1.8 MB are accepted by all three. So there is a second version, `wide`: the same windows, every picture enlarged to 768 by 432, nothing else changed. All three models are run on both versions, and both are reported. The repeats are on both.

## Result (2026-12-28; 242 requests, $0.29; nothing in the question, options or rules changed after the first answer)

Right = within 2 frames, first run. A kick with no answer counts as wrong. "Wide" is the changed version.

| clip | Gemini Argon, sheets, whole chain | `gemini-decision-2`, stored sheet | `gpt-6-luna`, stored sheet | always tile 14 | series: Gemini Decision 2 | wide | series: Luna | wide | series: Jev | wide |
|---|---|---|---|---|---|---|---|---|---|---|
| Lamine Yamal | 9/10 | 8 | 5 | 7 | 8 | 8 | 6 | 7 | 2 | 5 |
| Pulisic | 6/6 | 2 | 4 | 4 | 6 | 6 | 1 | 1 | 2 | 2 |
| Ronaldo | 6/6 | 5 | 4 | 6 | 5 | 5 | 2 | 3 | 2 | 4 |
| Serie A | 8/13 | 1 | 3 | 6 | 3 | 3 | 6 | 9 | 1 | 4 |
| **all, within 2** | **29/35** | **16** | **16** | **23** | **22** | **22** | **15** | **20** | **7** | **15** |
| all, within 4 | 30 | 26 | 22 | 30 | 29 | 29 | 20 | 23 | 10 | 16 |
| middle rule, within 2 / 4 | | | | | 22 / 29 | 22 / 29 | 15 / 20 | 20 / 23 | 7 / 9 | 15 / 17 |
| "none of these" | 1 | 3 | 9 | | 1 | 1 | 5 | 6 | 3 | 4 |
| request refused | | | | | 0 | 0 | 8 | 4 | 16 | 0 |
| median s a kick | 31 | 2.4 | 1.4 | | 2.5 | 2.6 | 0.9 | 0.8 | 0.8 | 0.7 |
| calls a kick (these frames only) | 3 | 2 | 2 | | 1 | 1 | 1 | 1 | 1 | 1 |
| cost a kick | | | | | $0.0027 | $0.0027 | $0.0006 | $0.0008 | $0.0004 | $0.0005 |

- **None of them beats always answering tile 14**, the place where the first look put its tile. So the series has not been shown to add anything to the first look, which the Gemini block made.
- Against the same model on the stored sheet, the series is better: Gemini Decision 2 22 to 16 (8 kicks gained, 2 lost, first version). The question also differs, and here the sheets run is one run each.
- Top probability, right against wrong frame (middle, range). Gemini Decision 2: 0.43 (0.18 to 0.90) and 0.35 (0.15 to 0.68); wide 0.41 (0.13 to 0.94) and 0.37 (0.15 to 0.76). Luna wide: 0.23 (0.08 to 0.47) and 0.15 (0.12 to 0.22). Jev wide: 0.33 (0.19 to 0.67) and 0.26 (0.13 to 0.61). A little higher when right, overlapping everywhere.
- Repeats, same option: Gemini 2 of 5 (the others 1, 1 and 2 frames apart), wide 5 of 5. Luna 3 of 4 (the fourth "none of these", then 13), wide 3 of 3. Jev wide 3 of 5 (the others 1 and 6 apart).
- Luna's refusals: HTTP 400, "This request requires moderation, and image moderation is not available on this endpoint". They come and go: seriea 2 was refused once and answered the next time. Not asked again. Of the kicks it answered, 15 of 27 and wide 20 of 31.
- 24 pictures and 2.6 MB in one request were never too many. The limit was not looked for.
- Gemini Decision 2's misses on Serie A are nearly all late, by 3 to 9 frames.
- Every request was sent with three running at once, so the seconds may be a little long.
