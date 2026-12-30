# Tracking players in pitch metres and matching them across replays (issue #14)

One clip (Ronaldo's overhead kick), five shots, 210 frames, outlines already on disk. One clip is a feasibility test, not a success rate.

## Result
- **Same outline as the seed-based tracker in 203 of 210 frames.** That tracker was itself eye-checked on two shots only.

| shot | same | not the same |
|---|---|---|
| live | 25/25 | |
| high_wide | 22/25 | 1164, 1168, 1169: nothing chosen |
| behind | 24/25 | 1452: a second outline of Ronaldo chosen |
| side_slow | 62/62 | |
| pitch_level | 70/73 | 3150, 3173: nothing chosen; 3193: a second outline of Ronaldo, with bits of another player |

- In none of the 7 was a different player followed (`failures.jpg`).
- **If the lowest point is assumed to be on the grass, it fails: 0 of 210**, the wrong player is named. (Same settings with height switched off; not a separately tuned baseline.)
- The settings were fixed before the first scoring and not changed after it.
- In both reported runs every per-shot track program is solved to optimality with the head-count cap not reached; the script now stops otherwise. Setting changes (`--ablate`) record it instead.

## Is the kicker found without a hand-placed point?
Yes on this clip, for the choice itself. The inputs are not free of hand work:
- The search regions are centred on Ronaldo's hand-marked hip. "Everyone" is everyone near him.
- The ball's 3D place and the strike time come from `speed.py`, which starts from ball positions marked by eye.

How it chooses, and what was tried:
- **Outline nearest the ball in the picture at the strike** (used): right in 5 of 5 shots, 0.00-0.09 m from the ball. Over all shots the next identity is 0.82 m away (median); within a single shot the runner-up can be close (0.21 m in live).
- **Pitch place nearest the ball**: right in 3 of 5. In live and high_wide De Sciglio (Juventus 2) comes out nearer.
- **Highest lowest-point at the strike**: right in 5 of 5, no ball place needed, but only suits an airborne kick.
- Still right with the ball moved 0.5 m (20/20 random directions) or 1 m (19/20), and with the strike time wrong by up to 0.12 s; wrong at +0.20 s.

## Same player, different shots
16 identities, 7 seen in two or more shots, 3 in all five (Ronaldo, De Sciglio, Lucas Vazquez). The joins look right by eye at three instants (`identities.jpg`); there is no ground truth for the others. The referee in pitch_level is split in two (4 and 15).

Median distance between matched tracks at the same real time, metres:

| pair | players | all | kicker | nearest wrong player |
|---|---|---|---|---|
| live - high_wide | 5 | 0.25 | 0.88 | 2.81 |
| live - behind | 4 | 0.65 | 0.85 | 3.08 |
| live - side_slow | 3 | 0.94 | 1.03 | 3.18 |
| live - pitch_level | 4 | 1.00 | 1.05 | 3.02 |
| high_wide - behind | 4 | 0.54 | 1.58 | 6.58 |
| high_wide - side_slow | 4 | 0.89 | 1.97 | 5.57 |
| high_wide - pitch_level | 4 | 1.08 | 1.92 | 5.47 |
| behind - side_slow | 3 | 0.74 | 0.20 | 1.53 |
| behind - pitch_level | 4 | 0.78 | 0.51 | 1.90 |
| side_slow - pitch_level | 4 | 1.05 | 0.31 | 1.94 |

- Joins further than 3.5 m apart are refused, so these are slightly flattering; the largest kept is 1.97 m.
- **The shots agree to 0.02-0.15 m across the rays** (median per pair): that is how far the rays through the middle of Ronaldo's outline (seed-based choice) miss each other. This cannot see errors along the rays, in depth or in some clock offsets, so it does not show that the cameras and clocks are that good, or how much of the 0.2-2 m is the one-camera guess of depth.
- Kicker at the strike against the hip triangulated from hand marks: live 0.87, high_wide 1.68, behind 0.03, side_slow 0.21, pitch_level 0.53 m.

## Where it breaks
1. **In the air.** Within 0.12 s of the strike, "lowest point on the grass" puts him 3-6 m off in four shots. In pitch_level (camera 1.15 m up) it is about 54 m off, and in 9 of 18 frames the ray does not reach the grass within 200 m. Allowing 0-1.3 m of height fixes the identity, but his place along the view stays a smoothed guess. Hidden feet look the same as a jump, so "height" does not prove a player is airborne.
2. **Outlines that change shape.** Four of the five frames with nothing chosen have a stray or detached piece (a foot behind De Sciglio, a bit of another boot); in 3150 the hanging leg is left out. The lowest point jumps and the frame is skipped.
3. **Two outlines on one man** (1452, 3193): either may be chosen.
4. **Weak cameras.** pitch_level's distance to the other shots is about the same for good, weak and fail frames (1.00, 0.81, 0.89 m), so the low camera angle dominates, not the verdict.
5. **Body size matters at pitch level.** Without it, Ronaldo's pitch_level track no longer joins the others (0/73 there; 65/73 if that shot chooses alone).

Most other settings barely matter: doubling the height price, and halving or doubling the walk and start price, gives 202-203; without kit colour inside a shot, 197. **Halving the height price has no result:** pitch_level's program was not solved to optimality within 30 minutes (tried twice; the other four shots were solved). `results.json` marks that run; its 133 (0/73 in pitch_level) comes from an unfinished solve and is not a finding.

## Limits of the data
- Search regions are 640 px (1080 in side_slow): 3-11 outlines a frame; 163 of 1254 touch the region's edge. Players come and go because of the region, and a cut-off player has a false lowest point.
- 1145 of 1254 outlines are in tracks. Only Ronaldo can be scored.

## What a real version needs
1. Full-frame detection with outlines in every frame (for example RF-DETR-Seg, not tested here).
2. An automatic ball track and strike time.
3. Solve place and height from all shots together, once tracks are matched, instead of one camera at a time.
4. Feet and hips from a pose model instead of the lowest outline row; drop small detached pieces; merge duplicate outlines.
5. More clips, with several players labelled, including grounded kicks and crowded boxes.

## Files
`track_pitch.py` (method in its header), `figures.py`, `results.json` (all numbers, both runs, setting changes), `tracks.json` (shot -> frame -> outline -> track, identity, pitch xy), `topdown.jpg`; footage pictures, git-ignored: `failures.jpg`, `identities.jpg`.

    uv run -q --with matplotlib --with scipy python experiments/tracking/pitch/track_pitch.py            # 1-2 min
    uv run -q --with matplotlib --with scipy python experiments/tracking/pitch/track_pitch.py --ablate   # about 5 min
