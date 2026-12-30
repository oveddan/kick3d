# Making the Gemini steps faster

Measured 2026-12-29 on the inputs of one finished run of each of the eight clips (`early/*/normal-1`): 107 shots, 70 with a rough contact. Laptop load 5 to 57.

- **Works:** draw the sheets on the laptop (`sheets_on_the_laptop.patch`) and start each shot on its own answer (`definitions/pick-no-judge.json`, saved as `kick3d-pick-one-shot`), without the question about the whole video.
- **Does not:** other models, smaller pictures, questions folded or asked at once in contact-exact.

| script | what |
|---|---|
| `prepare_inputs.py` | rebuilds the inputs of each run; asks nobody |
| `build_variants.py` | writes `definitions/`; the originals are only read |
| `ask_variants.py` | asks them; `score.py`, `score_pick.py` read the answers |
| `totals_faster.py` | seconds of a whole run, from its own timeline (an estimate, not a run) |
| `what_is_sent.py`, `time_sending.py`, `jpeg_tiles.py`, `jpeg_crops.py`, `picture_by_address.py` | the uploading |
| `save_variant.py` | saves one definition under a new name |

`answers.jsonl`: every answer, with its seconds and the load. The first pass of `label` had up to 23 requests in flight (two copies ran by mistake); the second pass is the one used.
