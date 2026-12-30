# Picking the shots of the main action

`contact_sheets.py` cuts a video into shots, `label_shots.py` asks a vision model about each one, `rank.py` makes the
shortlist and scores it. Usage is at the top of each file.

## Results (`google/gemini-4-argon`)
| where the shot boundaries came from | videos | main-action shots found | false candidates | picture measures alone |
|---|---|---|---|---|
| hand-labelled boundaries (`pipeline/step1/testset/`) | 4ow3pfN9g88, 6VGnwUTpIVg, PfofPAS4M2I, Y1YgnpYyQfc, nQh0yHggxbQ, yfbTTmvIGG0 | 67 of 67 | 0 | 65 of 67, 15 false |
| end to end, with our own cut detector | pulisic-bicycle-kick, Nt8198a0acA | 14 of 14 | 0 | 14 of 14, 3 false |

- The end-to-end row is the two videos the design was developed on. **There are no held-out videos for the end-to-end path.**
- The two rows are not added together: the first was given the true boundaries.
- A candidate counts for one true shot only, and a true shot for one candidate.
- This is the easy question (play against celebration, crowd and graphics). Grouping replays by goal is not scored.
- Median contact-frame error is 11 to 27 frames per video.

## Rehearsal
    /usr/bin/python3 pipeline/step1/pick/rehearse.py

A plumbing test against a fake local server with canned answers. It says nothing about how good a model's answers are.

## Spending cap
`--cap` is approximate: a call that costs more than the amount set aside for it can pass the limit.
