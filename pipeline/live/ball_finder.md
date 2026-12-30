# Who looks for the ball: SAM 3, our detector, or both (2026-12-24)

**Not a safe default yet. `both` gives the same verdict and views as SAM 3 on 6 of 7 clips. On Bellingham it turns "good" into "rough" and the speed is no longer shown. On Lamine Yamal it shows 27.1 m/s where SAM 3 gives 24.5. It clearly saves time on two clips (2.5 and 3.6 s), and on Bellingham it can be much slower.**

`pipeline/live/run.py ... --ball-finder sam3|detector|both`. The default is `sam3`, whose answers did not change: identical to the old code on five stored runs.

## How `both` works
1. Our detector gets every crop SAM 3 would get, all at once.
2. If a detector call fails or takes over 10 s, SAM 3 is asked for that picture.
3. The usual filters and contact step run. In each view with no ball at contact, or one the other views do not agree with, SAM 3 is asked for the picture at contact and the two after. Its masks are added to the detector's.
4. If still fewer than two views agree, SAM 3 does everything, as before.

The `ball` event says `finder, detector_calls, sam3_calls, seconds` and, for `both`, `backup` {fired, views, everything, failed, detector_failed}.

## One row per clip
Only the ball step, on stored runs. "Miss" is the middle one of the views, cm. "Shown" is `launch.use`. Seconds: median (lowest to highest) of 3 tries, nothing reused.

| Clip | Finder | Verdict | Views | Miss | Speed, m/s | Shown | Seconds | Detector calls | SAM 3 calls | Backup |
|---|---|---|---|---|---|---|---|---|---|---|
| Lamine Yamal | sam3 | good | 3 of 5 | 2.7 | 24.5 | yes | 5.8 (4.6 to 6.0) | 0 | 65 | |
| | detector | good | 3 of 5 | 3.5 | 27.1 | yes | 2.6 (2.5 to 3.0) | 65 | 0 | |
| | both | good | 3 of 5 | 3.5 | 27.1 | yes | 3.3 (3.1 to 3.7) | 65 | 4 | shots 1, 9 |
| Pulisic | sam3 | rough | 3 of 3 | 3.0 | 18.6 | no | 6.9 (6.5 to 7.4) | 0 | 51 | |
| | detector | rough | 3 of 3 | 3.2 | 18.9 | no | 6.7 (6.4 to 7.4) | 51 | 0 | |
| | both | rough | 3 of 3 | 3.2 | 18.9 | no | 6.8 (6.4 to 7.4) | 51 | 0 | no |
| Ronaldo | sam3 | rough | 5 of 5 | 6.4 | none | no | 1.7 (1.7 to 2.2) | 0 | 21 | |
| | detector | rough | 5 of 5 | 8.5 | none | no | 0.9 (0.8 to 9.1) | 21 | 0 | |
| | both | rough | 5 of 5 | 8.5 | none | no | 0.9 (0.8 to 9.1) | 21 | 0 | no |
| Serie A | sam3 | rough | 3 of 4 | 1.7 | 17.9 | no | 6.9 (6.1 to 8.0) | 0 | 66 | |
| | detector | rough | 3 of 4 | 1.5 | 17.6 | no | 2.7 (2.3 to 3.2) | 66 | 0 | |
| | both | rough | 3 of 4 | 1.5 | 17.6 | no | 3.3 (2.9 to 3.9) | 66 | 2 | shot 9 |
| Bellingham | sam3 | **good** | 3 of 4 | 5.0 | 16.4 | **yes** | 13.7 (13.2 to 14.5) | 0 | 65 | |
| | detector | rough | 2 of 4 | 2.7 | 16.3 | no | 7.8 and 8.5 (2 tries) | 65 | 0 | |
| | both | **rough** | 3 of 4 | 4.8 | 16.2 | **no** | 9.0, 9.6, 20.9, 36.3 (4 tries, see below) | 65 | 6, 6, 19, 65 | shots 3, 7 |
| Vinícius | all three | refused: no 3D foot | - | - | - | - | 0 | 0 | 0 | no |
| De Bruyne | sam3 | rough | 4 of 4 | 3.1 | 32.3 | no | 3.5 (3.3 to 5.5) | 0 | 34 | |
| | detector | rough | 4 of 4 | 4.2 | 32.2 | no | 2.0 (1.5 to 4.3) | 34 | 0 | |
| | both | rough | 4 of 4 | 4.2 | 32.2 | no | 2.0 (1.6 to 4.3) | 34 | 0 | no |

`detector` was not asked separately: it is the first half of `both`, so its seconds are that half plus its own 3D.

## Is `both` as good, and what does it save?
| Clip | Same or better verdict and views? | Seconds saved |
|---|---|---|
| Lamine Yamal | yes, but the speed shown is 2.6 m/s higher. No true speed exists; earlier SAM 3 runs gave 24.8 to 25.1 | **2.5** |
| Pulisic | yes | none |
| Ronaldo | yes | 0.8 when the model is awake; 7 lost when it was asleep |
| Serie A | yes | **3.6** |
| Bellingham | **no**: good to rough. One view misses by 11.5 cm, the limit is 8 | about 4 in two tries, 7 and 23 lost in the other two |
| Vinícius | yes, both refuse | none |
| De Bruyne | yes | 1.5 at the median, less than the spread |

## Most of these clips were in the detector's training
Only Lamine Yamal was not. So `both` was also tried with the versions of the detector that never saw the clip (SAM 3's answers are those of the first try, so no times). This is closer to a new clip.

| Clip | sam3 | detector, clip never seen | both, clip never seen | SAM 3 calls in `both` |
|---|---|---|---|---|
| Pulisic | rough, 3 views | **refused** | rough, 3 views, 18.9 m/s | 9 |
| Ronaldo | rough, 5 | rough, 5 | rough, 5 | 0 |
| Serie A | rough, 3 | rough, 3 | rough, 3, 17.6 m/s | 2 |
| Bellingham | good, 3 | rough, 2 | good, 3, 15.2 m/s (SAM 3: 16.4) | 6 |
| De Bruyne | rough, 4 | rough, 4 | rough, 4, 32.5 m/s | 0 |

The backup does its job: the detector alone fails on Pulisic, `both` does not. Bellingham is good here and rough above, so that clip sits on the edge.

## What went wrong, and why
- **The model sleeps.** The first detector call after a rest made the step 9 s instead of 1 (Ronaldo, try 1). Two other versions took over 10 s to wake. One throwaway call when a run starts would hide it. Not built.
- **Large crops.** Bellingham and Pulisic send 17 and 14 MB, because the detector gets crops at their own size, up to 1920 px. When the upload was slow, 7 and 13 of Bellingham's 65 calls passed the 10 s limit.
- **36 s is over the chain's limit of 30 s**, so a live run would have lost the ball. It came from an earlier rule: any failed call sent everything to SAM 3. Now only the failed pictures go to SAM 3. The 20.9 s try used the new rule. The other tries had no failed call, so the change does not touch them.
- With every detector call failing (simulated on stored answers), `both` gives exactly SAM 3's answer on all six clips.
- Much of the time saved on Serie A and Bellingham is not the calls: SAM 3 returns more masks, and the 3D search over them takes 2.0 and 6.2 s against 0.3 and 0.7.

## The runs used
Lamine Yamal: `pipeline/live/out/cam-check-yamal`, a full run. The other six: `pipeline/live/out/cam-diagnosis/body-after/<clip>`, the 3D steps rerun with the new cameras. All were made up to 13 minutes before the camera change was committed, while it was being tested; their camera counts match `cameras.md`.

## Limits
- Seven clips, one with no ball step at all. Timed from one laptop; another job shared the key helper during try 1.
- "Same verdict" is agreement with SAM 3, not truth.

## Next, in this order
1. Shrink crops over 1024 px before sending. Roboflow resizes them to 1024 anyway. It would cut Bellingham's and Pulisic's upload by about a third.
2. Wake the detector at the start of a run.
3. Do not ask about the 4 pictures before contact: the 3D step uses none of their masks. That is up to 4 of 17 calls a view, for SAM 3 too.
4. Then measure again, Bellingham and Lamine Yamal's speed above all, before changing the default.

Again: `pipeline/live/ball_finder_check.py` (`try N`, `unseen`, `table`).
