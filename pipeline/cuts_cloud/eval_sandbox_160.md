# Cut detector, run through the Workflow

`cut_chunk.json` on the open-source engine, with an imitation of the hosted Python sandbox (images become JPEG); not the hosted service; frames sent as 160. Scored by `pipeline/step1/bench/score.py` (2 frames at 25 fps, scaled by fps).
The detector's settings were developed with the eight videos, so their score is not a fair test. Seconds include reading the video.

| video | found | missed | false alarms | cut | dissolve | sting | other | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4ow3pfN9g88 | 15 of 15 | 0 | 0 | 14/14 | - | 1/1 | - | 15.2 |
| 6VGnwUTpIVg | 17 of 22 | 5 | 7 | - | 16/20 | - | 1/2 | 5.5 |
| Nt8198a0acA | 13 of 13 | 0 | 0 | 13/13 | - | - | - | 7.3 |
| PfofPAS4M2I | 9 of 11 | 2 | 1 | 8/10 | 1/1 | - | - | 8.0 |
| Y1YgnpYyQfc | 24 of 24 | 0 | 1 | 23/23 | 1/1 | - | - | 4.3 |
| nQh0yHggxbQ | 12 of 13 | 1 | 0 | 9/10 | 1/1 | 1/1 | 1/1 | 16.4 |
| pulisic-bicycle-kick | 12 of 12 | 0 | 1 | 5/5 | 6/6 | 1/1 | - | 10.8 |
| yfbTTmvIGG0 | 12 of 12 | 0 | 0 | 12/12 | - | - | - | 9.9 |
| **eight development videos** | 114 of 122 | 8 | 10 | 84/87 | 25/29 | 3/3 | 2/3 | 77 |
| **7fq5-PfVlCg (the only unseen video)** | 14 of 14 | 0 | 0 | 13/13 | 1/1 | - | - | 12.6 |

## Every miss and false alarm (0-based frame)

| video | what | type | first | last |
|---|---|---|---|---|
| 6VGnwUTpIVg | missed | other | 0 | 33 |
| 6VGnwUTpIVg | missed | dissolve | 787 | 790 |
| 6VGnwUTpIVg | missed | dissolve | 989 | 992 |
| 6VGnwUTpIVg | missed | dissolve | 3637 | 3640 |
| 6VGnwUTpIVg | missed | dissolve | 3944 | 3947 |
| 6VGnwUTpIVg | false alarm | cut | 2146 | 2146 |
| 6VGnwUTpIVg | false alarm | cut | 2158 | 2158 |
| 6VGnwUTpIVg | false alarm | cut | 2189 | 2189 |
| 6VGnwUTpIVg | false alarm | cut | 2197 | 2197 |
| 6VGnwUTpIVg | false alarm | cut | 2788 | 2788 |
| 6VGnwUTpIVg | false alarm | cut | 2864 | 2864 |
| 6VGnwUTpIVg | false alarm | cut | 2898 | 2898 |
| PfofPAS4M2I | missed | cut | 1075 | 1075 |
| PfofPAS4M2I | missed | cut | 1432 | 1432 |
| PfofPAS4M2I | false alarm | dissolve | 3398 | 3398 |
| Y1YgnpYyQfc | false alarm | cut | 452 | 452 |
| nQh0yHggxbQ | missed | cut | 5945 | 5945 |
| pulisic-bicycle-kick | false alarm | cut | 1846 | 1846 |

## Against the standalone detector

Differences (frame, frame, type): `{"6VGnwUTpIVg": {"only_workflow": [[259, 259, "dissolve"], [2898, 2898, "cut"]], "only_standalone": [[260, 260, "dissolve"], [2897, 2897, "cut"]]}, "PfofPAS4M2I": {"only_workflow": [[2505, 2505, "dissolve"], [3398, 3398, "dissolve"]], "only_standalone": [[2504, 2504, "dissolve"], [3399, 3399, "dissolve"]]}, "pulisic-bicycle-kick": {"only_workflow": [[4589, 4589, "dissolve"]], "only_standalone": [[4585, 4585, "dissolve"]]}}`
