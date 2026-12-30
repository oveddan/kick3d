# The goalkeeper, on stored runs

How he is chosen, followed and judged, and `goalkeeper.py`, which adds him to a stored whole move. In a running whole
move `goalkeeper_side.py` uses the same steps (README.md). The results below were measured on stored runs, with every
picture looked at; since then he is looked at as often as the other two men (`goalkeeper_follow.py`). On Serie A that
made no difference: hips 4.6 and 11.2 cm from the hand-made ones, before it 4.5 and 12.8 (middle, nine in ten within).

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B pipeline/whole_move/goalkeeper.py EVENTS_OR_RUN_FOLDER VIDEO NAME [--against HAND_SCENE]

It writes `pipeline/whole_move/out/NAME-goalkeeper/` (`goalkeeper.json`, `check.jpg`, `asked_SHOT_TIME.jpg`) and, unless he
is refused, the scene `pipeline/live/out/scenes/auto-NAME-goalkeeper.json`: a copy of the stored scene with him added. If the
stored scene was itself refused, or there is none, no scene goes to the page.

## Steps

1. `stored_setup.py`: cameras and clocks from the stored scene, or from the free steps of `run.py`.
2. `goalkeeper_ask.py`: everybody in every view at the shot (stock RF-DETR pose, paid); who may be within 20 m of
   the attacked goal gets a number (`numbered_people.py`).
3. Two answers a view. Gemini, through the saved Workflow `kick3d-who-goalkeeper` (`pipeline/workflows_hosted/who_goalkeeper`).
   And a rule, `goalkeeper_rule.py`: near the goalmouth, in a shirt unlike the others'. It leaves out the scorer and
   whoever stands behind the goal line, and gives no answer when two men come out about the same.
4. The views' picks must be one man, within 1.5 m. Both answers name him: "found". One does: "unchecked", at best
   rough. They name different men: refused. An answer whose own views mean different men counts as no answer.
   If he is not "found" at the shot, 0.6 s later is tried too.
5. He must be in the attacked penalty area or within 5 m of it.
6. `goalkeeper_follow.py`, with the functions of `pipeline/passer/keeper_follow.py`, follows him, `bodies.make("keeper")` solves the body, `verdicts.py` judges it. All three
   are used as they are.
7. He is cut from the first instant after which his limbs never hold their length again: `limbs_give_way`, with the
   limits of the chain's own check (8% for the middle limb, 20% for the worst, in 8 of 10 instants) over 0.2 s round
   each instant, both broken to the end. A stretch in the middle that breaks them and recovers stays drawn.

## Hand-set values it does without

`keeper_stretch`, `keeper_parts`, `keeper_late_views`: `bodies.py` finds the stretch from the tracks.
`keeper_came_out`, `keeper_start.json`: step 3. `keeper_shirt_limit`, `keeper_colour_in_each_view`: the defaults, for
every clip (the hand-made Modric scene needed others).

## Results, 2026-12-29

| clip | Gemini, views | rule, views | verdict | body drawn, s from the shot |
|---|---|---|---|---|
| Serie A | 3 of 3, right | 3 of 3, right | rough | -1.60 to 2.48 |
| Yamal | 4 of 4, right | 4 of 4, right | rough | -3.45 to 0.23, limbs fail from 0.25 |
| Modric | 3 of 3, right | 3 of 3, right | refused, body ends before the shot | limbs fail from -0.12 |
| Pulisic | 2 of 3, right; he is not in the third | 2 of 3, right | rough, mostly two views | -0.87 to 0.52 |
| Bellingham | 2 of 3, right; none in the third | 2 of 3, right | refused, body ends before the shot | limbs fail from -0.57 |
| De Bruyne | 2 of 2, right | 2 of 2, right | refused, no body at the shot | - |
| Ronaldo | 2 of 2, right | 1 of 2 right, a steward in the other | rough, unchecked | -0.20 to 0.56 |
| Vinicius | - | - | refused before him: the two views disagree on the scorer | - |

The rule was changed after looking at Serie A and Modric (scorer left out, staff behind the line left out, bigger
tiles for wide views), so its score on those clips is not a test of it. The other clips it met unchanged. The cut
(step 7) was chosen after looking at Serie A, Yamal and Modric. Read more strictly, "from the first instant beyond the
limits", it would leave almost nothing of Serie A: 46% of the instants drawn there are beyond both limits.

Serie A has him only from -1.60 s because two views are needed: before about -2.2 s no camera has him in the
picture, and from then to -1.6 s only view 6 does.

Distance from the hand-made goalkeeper, cm, middle and nine in ten within, where he is drawn:

| clip | hips | hands |
|---|---|---|
| Serie A | 4.0, 7.7 | 5.2, 12.2 |
| Yamal | 6.6, 11.6 | 6.8, 13.3 |
| Pulisic | 5.2, 6.8 | 6.5, 9.4 |
| Ronaldo (20 instants) | 12.9, 39.6 | 27.6, 50.2 |

The hand-made one is a reconstruction from the same pictures, not a measurement.

## Known faults

- A dive breaks the body: Yamal's from 0.25 s.
- In Yamal, view 4's camera is off beside him: 88% of its poses are left out.
- The rule can take a steward on a raised stand for a man on the pitch (Ronaldo, view 8).
- The 0.6 s try sees him lying down, and the people model then often misses him.
