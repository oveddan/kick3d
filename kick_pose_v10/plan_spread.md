# Spread: plan, 2026-12-24 (on disk before the first request)

**Question:** how much do two identical trainings differ? c's gain on Lamine Yamal did not come back in d, so one training cannot be read alone.

- c's dataset version (`kick-pose-v10`, version 2) is trained again three times with the same request: c2, c3, c4. Nothing is uploaded.
- Each is scored on every table c is on, with the rules unchanged.
- Report for each measure the lowest, highest and range over the four.
- **From here on "better" means outside that range on the good side, and "worse" outside it on the bad side.** For a variant trained twice, both trainings must be outside. The same five measures as in `plan_d.md` decide; the rest are reported.
- Four trainings give a range that is probably too narrow: by chance alone, a fifth identical training falls outside it about 2 times in 5 on any one measure, on one side or the other. Two of two outside on the same side is rarer, about 1 in 15 for each side. With five measures, one "better" is weak evidence.
- Asking twice: c is asked a second time on the 25 checked Lamine Yamal pictures, once. Report how far joints move and whether a swap or a big miss changes.

## Added at 14:10, after the recipe was read and before these were asked

Our dataset versions stretch every picture to 576 x 576, so the pose head was trained on bodies cut from stretched pictures. The serving code cuts bodies from the picture as sent, in its own shape. A probe with c (`mirror_probe.json`) shows fewer big misses on Lamine Yamal when the picture is stretched first: 5 against 12 of 502. That was seen on one model and one clip, so it is tested, not used:
- c, c2, c3 and c4 are asked every scoring picture again, stretched to 576 x 576, and the joints are brought back to the picture's shape. Same rules, same tables.
- **It counts as better if, on the five deciding measures, all four models together improve on at least two (sum over the four models lower) and get worse on none.**
