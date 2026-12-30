# Everybody near the play

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/everyone.py EVENTS_OR_RUN_FOLDER VIDEO NAME --base STORED_SCENE

Adds the players near the play to a stored automatic scene and writes a new one,
`pipeline/live/out/scenes/auto-NAME-everyone.json` (`show.html?scene=auto-NAME-everyone`). No value is typed in for a
clip. It starts from the cameras, clocks and ball of a finished whole move; it is not part of the whole move yet.
`--against SCENE` holds the result against another scene. A base that was refused gives a scene in the run's folder only.

## Steps

| file | what |
|---|---|
| `everyone_who.py` | every 0.2 s, everybody in every view (RF-DETR through the key helper, joints by ViTPose), placed on the pitch |
| `everyone_link.py` | which places are the same man over time; a man met twice at an instant by different views is made one |
| `everyone_keeper.py` | the goalkeeper is named by his own step and left to it |
| `everyone_teams.py` | sides by shirt, against the scorer's and the passer's |
| `everyone_follow.py` | each man through each view |
| `everyone_body.py` | his 3D motion with `bodies.make`, one process a man; in pieces where he is lost for a while |
| `everyone_mixed.py` | poses that are another man's are dropped, and only those men made again |
| `everyone_scene.py` | the scene, its checks, `everyone.json` and `everybody.jpg` (all skeletons on all views) |

## Who counts

Within 10 m of the ball at some instant, or within 5 m of the penalty area at the shot; met at 4 instants or more; on
the pitch; in one of the two teams' shirts. Everybody else is listed in `everyone.json` with the reason.
Not drawn: instants with fewer than two views, and what follows once a man's limbs no longer hold.

## Results, 29 December

"Met" counts tracks, not men: officials, far players and fragments are in it. "Right" is by eye on stills, about five
instants a clip (two for Bellingham), not every frame. The hips are against the hand-made scene, middle over the instants
that both have; they share the footage and much of the code, so it is a comparison, not a measurement of truth.

| clip | met | followed | with a body | length of his body, middle (range) | right by eye | hips, middle a man | seconds | paid calls |
|---|---|---|---|---|---|---|---|---|
| Serie A | 25 | 10 | 10 | 3.7 s (1.3 to 7.4) | 10 of 10 | 5 to 16 cm | 142 | 710 |
| Yamal | 20 | 11 | 11 | 4.9 s (2.9 to 4.9) | 11 of 11 | 6 to 18 cm | 137 | 559 |
| Modric | 28 | 9 | 9 | 3.3 s (2.1 to 5.5) | 9 of 9 | 3 to 7 cm | 157 | 467 |
| Pulisic | 25 | 10 | 10 | 1.9 s (0.9 to 3.2) | 9 of 10, 1 unsure | 3 to 11 cm | 162 | 462 |
| De Bruyne | 6 | 0 | 0 | - | - | - | 28 | 109 |
| Bellingham (base refused, not shown) | 22 | 16 | 13 | 1.6 s (0.9 to 2.0) | 13 of 13 | 6 to 18 cm | 83 | 217 |

Seconds of Serie A, Yamal and Modric are of runs with the people finder's answers stored; the calls are what a first run
paid. The machine was shared, load 5 to 46.

## What breaks

- Two views only (Pulisic): nothing checks a match. Defender 5 may be two men, one in each view; he is drawn, "rough".
  One defender is there as two roles (4 and 7), as he was lost in between.
- Short clips (De Bruyne): nobody else is met at four instants, so nobody is added.
- Players in a crowd: two or three pieces, limbs that swap legs, bodies that end early. In Bellingham 3 of 16 have none.
- After the ball leaves midfield the cameras leave most players: on Serie A 3 to 4 of the 10 are left from the shot on.
- Shirts near each other: a defender 17 from his goalkeeper's colour was left out until the nearer shirt decided.
- A limb's length may vary up to 17% and still be "rough", as the rule for the other players has it.
