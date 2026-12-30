# Rough contact search: Gemini 4 Argon against Gemini Decision 2 (2026-12-27)

**Not finished: stopped on cost after one run of one clip.** The full test (7 clips, 64 shots, both models, two runs each) would cost about $28; the limit was $8. Spent: $2.41, 60 calls.
There is no run-to-run spread and no other clip yet, so this does not say which model finds the kick better.

What differs: only the rough search ("has the kick already been struck?" on up to 40 frames spread through the shot). The exact step after it (box, sheet, tile) is `pipeline/live/contact.py`'s own, asked anew for each.

| Lamine Yamal, 10 shots, run 1 of 2 (the method was developed on this clip) | Decision 2 | Argon |
|---|---|---|
| rough frame within 10 of the reference frame | 6 of 10 | 7 of 10 |
| final frame within 2 of the reference frame | 9 of 10 | 9 of 10 |
| no frame given | 1 of 10 (shot 5) | 1 of 10 (shot 5) |
| median seconds a shot, 8 at once (rough search alone) | 18 (4) | 24 (11) |
| dollars a shot (rough search alone) | 0.045 (0.004) | 0.197 (0.165) |

Final frames: within 2 of each other on 9 of 9 shots where both gave one; both gave none on shot 5.
Reference frames were marked by eye by an AI.

Pulisic, Ronaldo, Serie A (reliable reference frames), Bellingham, Vinícius (weak) and De Bruyne (none): **not run**.

## Why it is dear

Argon's rough search costs about $0.0047 a frame, some 40 times Decision 2's. The exact step costs $0.036 a shot in both.

| Estimate from this clip, by each shot's number of frames | dollars |
|---|---|
| everything as planned | 28.1, of which 2.4 is spent |
| one run of both on the other three clips with reliable reference frames | 6.3 more, 8.7 in all |

## How Argon is asked

The prompt (`ARGON` in `compare.py`) was written once, before any score, and not changed; no formatting fix was needed. Unavoidable differences: the frame numbers are listed before the pictures instead of beside each one, and the pictures are compressed as JPEG a second time. Argon uses short thinking, as in the chain's tile question.

## Files

`compare.py` runs (paid; it keeps its own total and stops at $7.50) and prints the table (free); see its first lines. `results.json`: one entry a shot, model and run, with the answer for every frame. `out/calls.jsonl` (not in git): every call and its cost.
