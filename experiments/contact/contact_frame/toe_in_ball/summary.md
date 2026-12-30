# Toe in the ball at contact (Pulisic clip)
Measured only. Run: `pipeline/workflow/.venv/bin/python -B experiments/contact/contact_frame/toe_in_ball/measure.py`. All numbers are in `results.json`. cm are from the ball centre (under 11 = inside). "Segment" = closest point of the ankle-toe line.
Two bodies exist. v1 `scene/` draws the `kick.json` body. The v2 page draws that one and an automatic (SAM 3D) body.
**1. Drawn ball:** radius 0.11 m in `scene/`, `v1/` and `v2/`, no scale. Regulation is 0.11. Only the highlight halo is bigger (0.165).
**2. v1 scene.** 60 per second, linear between frames. Contact = offset 0 (live 273, side 3206, front 2664). No heel.

| offset | -6 | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| toe cm | 219 | 189 | 157 | 124 | 85 | 41 | **11.0** | 36 | 61 | 87 | 114 | 142 | 171 |
| ankle cm | 199 | 171 | 142 | 112 | 79 | 45 | **11.0** | 29 | 57 | 85 | 115 | 146 | 177 |

At 0 the toe is on the surface (0.0 cm), not near the centre. The segment is at 5.1 cm, 5.9 inside.
**3. Ball at contact.** Not resting. One flight fit, broken at the strike, using pictures before and after. Contact time is fixed at 0. Its own sd at 0 is about 1 cm (4 views).

| check | result |
|---|---|
| fit projected vs detected ball at 0 | side 4.8 px (5 cm), front 15.5 px (11 cm), live no detection (1.0-5.6 px at ±1) |
| side + front pictures alone at 0 | 12.6 cm from the drawn ball |
| separate flights before and after | 4.8 cm apart, closest at offset 0.01, midpoint 5.2 cm from drawn ball |
| refit without front view | ball moves 14.6 cm (without other views 0.4-3.8) |

**4. Hand marks within 4 frames** (6 pictures; side -2 has toe and ankle "can't tell", front +4 has only an ankle, 6.1 cm off). Radii: 1.0 = on the ball's outline in that view.

| picture | hand toe / ankle, radii | scene miss toe / ankle, cm | toe mark status |
|---|---|---|---|
| live 0 | 0.93 / 1.07 | 3.3 / 2.5 | placed |
| front 0 | - / 0.90 | - / 3.0 | can't tell |
| side +2 | - / 1.29 | - / 2.0 | can't tell |
| live +4 | 3.93 / 3.12 | 7.7 / 2.6 | placed |


At live 0 the line of sight of the hand toe never comes closer than 10.3 cm to the ball centre.
The automatic body's toe there is 0.43 radii and misses the hand toe by 7.2 cm (5.6 cm if pushed 15% to the boot tip).
**5. Hand triangulation:** toe 0 cases. Ankle 2: offset 0 is 11.1 cm (scene ankle 3.1 cm off), +4 is 109 cm. AI by-eye marks (the scene foot's input, not truth) triangulate at 0 to toe 9.6, ankle 12.0 cm.
**6. Other fits at contact** (body every 2nd frame).

| body | toe | ankle | segment |
|---|---|---|---|
| v1 scene (= v2 "hand") | 11.0 | 11.0 | 5.1 |
| SAM fit (= v2 "automatic") / control "current" | 4.8 | 14.8 | 1.7 |
| control (learned noise) / jointed | 5.3 / 5.2 | 14.3 / 14.2 | 1.7 |
| no body / jointed 67 ms | 0.9 / 3.2 | 17.4 / 21.0 | 0.9 / 3.2 |
| RONALDO, v2 automatic (other clip) | 6.1 | 25.0 | 6.1 |


SAM toe is the big toe inside the boot. Pushed to the boot tip it is 7.5 cm. In v2 playback it dips to 2.1 cm at offset -0.1.
**7. One-frame shift.** The scene toe moves 19.7 cm from -1 to 0 and 10.5 cm from 0 to +1.
Foot one frame earlier: toe 23.0, segment 22.4 cm. One frame later: toe 12.3, segment 4.5 cm. As is: 11.0 and 5.1.

**The ball the scene foot was fitted against.** `experiments/first_kick/sequence/fit.py` pulls the segment to 12 cm (sd 6) from its own ball, then draws `ball.json`.
Its ball is not stored. Rebuilt roughly from the same marks, it is 12.4 cm from the drawn one (scene segment 17.3 cm from it).

## What the numbers say
- **Toe/ankle fit off at the blurred frame:** supported for the automatic body (toe 7.2 cm from the one hand mark). Not supported as the main cause for the scene body (3.3 cm toe, 2.5-3.0 cm ankle). Toe depth cannot be checked (0 triangulations).
- **Nothing keeps the foot on the ball's surface:** supported. SAM fits have no ball term (segment 1.7 cm). The scene fit's term used another ball, 12 cm away, and acts on the segment, not the toe.
- **Ball drawn oversized:** not supported. 0.11 m, no scale.
- **Ball centre itself wrong:** cannot tell. Checks disagree by 5 to 15 cm, far more than the stated 1 cm. Without the front view the SAM toe is 15.0 cm out.
- **One-frame time slip:** would clear the toe (12.3 to 23.0 cm), but a late slip leaves the segment at 4.5 cm. The ball's two flights meet at offset 0.01; the foot's clock was not tested.
- **Fixes:** supports a surface constraint against the drawn ball (after checking the ball) and a better automatic toe; does not support shrinking the ball or a time shift alone.
