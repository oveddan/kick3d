# Refused cameras: why, and what one change recovers (2026-12-24)

**Of 28 refused cameras on seven clips, 22 cannot be solved from the contact frame: too little paint is in view. For 16 of those, no other frame we tried in the shot gave a right camera either. Looking at other frames of the same shot recovers 4: Pulisic 1, Ronaldo 1, Bellingham 2. Clips with 3 or more views: 6 of 7, was 4. Bellingham goes from nothing usable to a "good" body from 4 views. Vinícius still has one camera and no 3D.**

## Why they were refused

Sorted by eye from every refused contact frame, the rest of its shot, and the cameras the solver found. A camera has 7 unknowns and a line gives 2 equations, so up to 3 markings are not enough.

| Clip | refused | (a) too little paint in the contact frame | (b) 4 or more markings to be seen, finder found no camera | (c) camera found and looks right, check refused it |
|---|---|---|---|---|
| Yamal | 4 | 4 (shots 3, 7, 10, 11) | | |
| Pulisic | 2 | 2 (9, 11) | | |
| Ronaldo | 2 | 2 (5, 9) | | |
| Serie A | 7 | 5 (4, 5, 7, 10, 12) | 2 (11, 13) | |
| Bellingham | 7 | 3 (6, 8, 11) | 2 (5, 7) | 2 (9, 10) |
| Vinícius | 4 | 4 (3, 4, 5, 7) | | |
| De Bruyne | 2 | 2 (3, 7) | | |
| **All** | **28** | **22** | **4** | **2** |

- **"0 markings confirmed on real paint" misleads.** It describes the wrong guess of the classical fallback. The learned solver had already said "no camera found" on 26 of the 28. A looser check would have let wrong cameras in.
- (a) is a player against grass or the crowd, with none, one or two lines, or two or three nearly parallel ones. In 6 of the 22 (Yamal 7 and 10, Pulisic 9, Ronaldo 9, Serie A 10, Bellingham 6) the camera turns within 3 s to where a right camera can be found.
- (b) The lines are there but blurred, faint or behind players.
- (c) Bellingham 10 was right. Bellingham 9 lies on the lines, but its distance is known only to 39%, so refusing it was correct.

## The change

One thing, for every refused shot, no setting per clip (`cam/elsewhere.py`). It replaces the retry 8 frames earlier, which never gave a camera in these runs.

1. The networks look at up to 14 other frames within 2.5 s of contact. The 5 that show the most markings are solved as before.
2. A broadcast camera stands still. A camera is kept if it passes the old checks on its own frame, or if 3 frames that look different ways put it in the same place (within 8% of the distance, the limit the checks already use).
3. The tracker of the sequence step carries it to the contact frame. If the pan is too blurred for the tracker's own limits, wider ones are tried, and then at least 3 markings at contact must confirm it.

The classical answer on the contact frame still wins if it is accepted.

## Before and after

Camera step run on the stored contact frames, all shots at once. 3D steps rerun with `--from-run`, ViTPose, sequence, no ball.

| Clip | cameras | camera step, s | 3D body | middle miss per view, % of his height | motion |
|---|---|---|---|---|---|
| Yamal | 5 → 5 | 28.3 → 28.9 | rough → rough, same | same | same |
| Pulisic | 2 → **3** | 11.4 → 15.0 | rough → rough, 12 → 4 doubtful joints | 1.3, 1.9 → 1.5, 2.9, 2.1 | rough → rough |
| Ronaldo | 4 → **5** | 17.8 → 18.2 | good → good | 2.8, 3.2, 1.6, 2.9 → 2.8, 3.7, 3.1, 1.9, 4.6 | refused → rough, 6 instants |
| Serie A | 6 → 6 | 29.2 → 28.9 | rough → rough, same | same | same |
| Bellingham | 2 → **4** | 25.6 → 25.7 | rough, 12 doubtful → **good**, none doubtful | 1.3, 1.8 → 4.1, 1.1, 2.4, 1.0 | refused → rough, 38 instants |
| Vinícius | 1 → 1 | 20.2 → 19.2 | refused | | refused |
| De Bruyne | 4 → 4 | 23.2 → 23.1 | rough → rough, same | same | same |

No camera was lost and none of the old ones moved. Time added: 0 to 4 s a clip; up to 6 s in runs that shared the machine with another test.

## Are the new cameras right?

The body from the other views, drawn into the new one. The views already in use miss by 1 to 5%, a few by more.

| New camera | found | body from | miss |
|---|---|---|---|
| Pulisic 9 | 40 frames later | 2 old views | 29 px, 4.9% |
| Ronaldo 9 | 17 frames earlier, by agreement | 4 old views | 12 px, 6.2% |
| Bellingham 7 | 60 frames later, blurred pan | 2 old views; 3 others | 22 px, 6.5%; 12 px, 3.7% |
| Bellingham 10 | contact frame, by agreement | 2 old views; 3 others | 18 px, 4.4%; 11 px, 2.7% |

- **Pulisic 9 against the hand-checked camera:** 0.5 m apart, 18 px (3%) on his body.
- **The same route forced on the 24 shots whose camera we already had**, as if contact had been refused: 22 accepted, middle error 1.1% of his height. The next to worst is 5.2%, the worst 14.7% (Vinícius 1, where a player-sized point near the penalty spot stands in for him). That camera seems to move while filming, which breaks step 2.

## What got worse, and limits

- **Pulisic's kicking ankle: 14 → 35 cm** from the hand-marked body, and marked doubtful. The middle joint improves, 8.5 → 6.5 cm. The new camera is not the cause: with the three hand-checked cameras the ankle is still 29 cm off. The pose model draws it in the wrong place in that view.
- **Ronaldo's body** moves by 3 cm (middle joint; worst 6). Two old views fit slightly worse, one better. Its motion is weak either way: the first stored run had 9 instants, the rerun without the new camera none, with it 6.
- **The 3-marking rule was set after seeing these clips.** Two markings always fit, so they prove nothing; on Yamal 7 such a camera was 8.7% off. The other limits were also chosen on these clips, so there is no unseen test.
- Found but not used: Yamal 7 and Serie A 11 (only 2 markings at contact), Serie A 10 and Bellingham 6 (lost in the pan), Yamal 10 (3 s away).
- Not run: a full paid run from video to the end. The camera step was run through the runner's own code on stored contact frames.
- Next: Vinícius and De Bruyne need another source of cameras (the players or the stands), not a looser check.
