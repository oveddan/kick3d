# Does the answer depend on where the runs are cut?

A run is one request: a block of consecutive frames. Each run decides only its own frames; the overlap is the extra frames it gets on each side to look at. Made by `test_boundaries.py`, on the open-source engine on one machine.

Default run length 500, compared with: 300, 500 shifted by 250, 777, 1000, 120, 17 shifted by 5. Compared: final transitions, candidates before the minimum shot length, and the change score of every frame; also the default against one call on the whole video (candidates).
`Every frame alone` puts a boundary on both sides of every frame; it calls the block's function directly, not through the engine. The control repeats it with only half the needed context: a count above 0 shows the check can see a boundary bug (0 means that video has nothing close enough to show it).

| video | settings tried | fps | frames | transitions | frames of context needed | overlap used | identical across run settings | identical with every frame alone | control: differences with short overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4ow3pfN9g88 | 7 run settings + every frame alone | 50 | 7519 | 15 | 10 | 12 | yes | yes | 9 |
| 6VGnwUTpIVg | 7 run settings + every frame alone | 25 | 4269 | 24 | 6 | 8 | yes | yes | 31 |
| Nt8198a0acA | 7 run settings + every frame alone | 25 | 3699 | 13 | 6 | 8 | yes | yes | 0 |
| PfofPAS4M2I | 7 run settings + every frame alone | 59.94 | 3687 | 10 | 12 | 14 | yes | yes | 31 |
| Y1YgnpYyQfc | 7 run settings + every frame alone | 29.97 | 3565 | 25 | 6 | 8 | yes | yes | 2 |
| nQh0yHggxbQ | 7 run settings + every frame alone | 50 | 7754 | 12 | 10 | 12 | yes | yes | 11 |
| pulisic-bicycle-kick | 7 run settings + every frame alone | 60 | 5310 | 13 | 12 | 14 | yes | yes | 51 |
| yfbTTmvIGG0 | 7 run settings + every frame alone | 59.94 | 4743 | 12 | 12 | 14 | yes | yes | 0 |
| 7fq5-PfVlCg | 7 run settings + every frame alone | 59.94 | 6244 | 14 | 12 | 14 | yes | yes | 7 |

## Differences

None.

## From reading the code

- The minimum shot length is applied once, after the runs are merged (`merge()` in `run_cloud.py`). The block also fills a per-run `shots` output with that rule; the client ignores it, and it is final only when one run is the whole video.
- No candidate can be counted twice: each run keeps only frames in its own range, and the ranges do not overlap.
- Longest look: the dissolve test compares frames up to 2 x span away on each side (span = 0.1 s, at least 3 frames); the flash test up to 0.1 s plus 1 frame. The overlap is 2 x span + 2 frames, so it is long enough at any frame rate, as long as the span and flash lengths are left at their defaults. The client computes the overlap from its own constants and does not send those settings, so changing them in the Workflow alone would not change the overlap.
- Not covered: videos with a variable frame rate, and the hosted service.
