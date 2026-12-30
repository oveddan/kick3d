# The passer: can we also show him playing the long ball?

A feasibility check on one clip (`video/4ow3pfN9g88`, Serie A). Nothing in the live chain or the page was changed. Numbers are in `results.json`; pictures stay in `out/` (not in git).
There is no 3D truth for this clip: "agree" below means the views agree with each other, which is not the same as being right.

**Short answer: yes.** Six shots show the pass, from four camera places, all at real speed. The missing piece in the chain is the camera at the pass: its line check does not know the halfway line or the centre circle.

- **The pass** is at frame 113, 1329, 1623, 2625, 3434, 4141 (shots 0, 2, 3, 6, 8, 9), found by eye. It comes 3.38 to 3.40 s before the shot on goal in every view.
- **Same recording twice:** shots 2 and 8, and shots 3 and 6. So four views, not six. Shot 3 starts only 10 pictures before the pass; shot 6 is the same view with 104.
- **The chain's own cameras are refused at the pass** in every view: solved afresh, and followed back from the shot on goal. In shots 3 and 6 the following breaks on the way.
- **A refit works.** One place and one lens per shot, fitted to the lines at both ends of the pan with the halfway line and centre circle added (`joint.py`). Lines are then met within 0.4 to 2.2 px near the pass. The stored camera places move by 0.5 to 3.1 m. Whether that would change the scorer's stored 3D was not tested.
- **Independent test:** the ball in the pass picture (not resting: he dribbles it at 2 to 4 m/s), not used in the refit, lands within 13 cm of the same spot in all six shots.
- **The body at the pass:** all 17 joints, verdict "good" by the chain's own checks. Weak spots: the kicking (left) ankle, blurred, 20 cm off in shot 0; the ankles and right knee rest on few views.
- **The ball in flight:** found in 66 of 68 sampled pictures. Any two views give the flight; one view alone does not.
- **Who he is:** the shirt in shot 9 reads 31.

By hand in this check, and not automatic yet: the pass frame, and which player he is.

## What was built (2026-12-27)

**The cameras are not the chain's.** `joint.py`, function `refit`, frees each camera's place and lens and counts the halfway line and centre circle. Its places differ from the chain's stored ones by 2.2 m (shot 0), 1.0 (2), 0.5 (3), 0.6 (6), 1.3 (8) and 3.1 (9). The passer and the long ball use these cameras. The scorer and the ball at the shot still use the chain's.

| Part | Result | Weak spot |
|---|---|---|
| Track of the passer (`motion.py`) | 91 instants, 1.5 s before the pass to 0.3 s after. Views miss the hips by 2 to 4 cm (middle), 7.4 at worst | leaving one view out moves it by up to 12 cm |
| His body in motion (`motion.py`) | the chain's motion step, called unchanged, says "good" over the whole 1.8 s; no joint missing | the view behind the goal is 9.6 cm off, the others about 2 |
| Ball, pass to trap (`ball3d.py`) | 68 of 70 instants measured, each by three or four views; they miss by 3 to 5 cm (middle), 9.4 at worst | two points at 2.20 and 2.24 s after the pass are fitted, not measured: a wrong sighting there |
| One scene (`scene.py`, `combine-scene.json`) | runs in the local Workflow engine and hosted, same answer | see below |

- **How the motion step was called:** `sequence.make` has an argument `true`, made for scoring, that takes cameras and clocks from outside. It gets ours. It smooths lightly; the track does not.
- **Clocks.** Views differ by up to a picture. The flying ball gives the differences at the pass, the scorer's body gave them at the shot. Both together put the pass at -3.364 to -3.376 s in the four views; the scene uses the middle, -3.37 s. With no such correction the body also comes out "good", and its joints move by 6 cm (middle), 25 at worst: take that as part of the uncertainty.
- **The limits in `ball3d.py`** were tightened after a first run let one wrong sighting through.

## The scene

`out/scene.json`, 72 kB, from -4.87 to 0.24 s. Shape (numbers shortened):

```json
{"units": "metres, seconds", "time_zero": "foot meets ball at the shot on goal",
 "axes": "origin mid goal line, x into the pitch, y along the goal line, z up",
 "joint_names": ["nose", "...", "right_ankle"],
 "players": [{"role": "passer", "times": [-4.8694, "..."], "joints": [[[60.862, -3.684, 1.756], "17 of these"], "..."], "track": [[61.089, -3.717], "..."]},
             {"role": "scorer", "times": [-0.7, "..."], "joints": ["..."], "track": ["..."]}],
 "ball": [{"t": -3.3694, "xyz": [56.989, -5.149, 0.104], "kind": "measured"}, {"t": -1.1694, "xyz": ["..."], "kind": "fitted"}],
 "events": [{"name": "pass", "t": -3.3694}, {"name": "trap", "t": -0.6}, {"name": "shot", "t": 0.0}],
 "cameras": {"at_pass": ["refitted"], "at_shot": ["the chain's"]},
 "quality": {"note": "...", "passer_joints": {}, "ball_pass_to_trap": {}, "scorer": {}, "scene": {}}}
```

Numbers in the sample are copied from the real file; words stand for what was cut.

**What is not in it, or not right**
- **Empty stretches:** the passer from -3.07 s, the scorer before -0.70 s, and the ball from the trap to the shot (-0.61 to 0). The ball before the pass was not looked for here; the long scene has it.
- **Two sets of cameras meet at the trap.** The ball's last point (refitted cameras) is 23 cm from the scorer's nearest ankle (stored cameras). That is about the size of a foot plus the ball, so no clash shows, but it does not prove the two sets agree.
- **The scorer and the ball at the shot are the stored run unchanged,** both "rough", with the faults they had.
- **By hand:** the pass picture in each view, and which player he is.

Run in this order with `pipeline/workflow/.venv/bin/python -B pipeline/passer/NAME.py`: `cameras`, `joint` (17 minutes), `person` (needs the pose service), `ball_at_pass`, `body`, `flight`, `flight_fit`, `extra`, `clocks`, `motion` (pose service), `ball3d`, `scene` (add `--hosted` for one hosted run), `collect`. `ball_at_pass`, `flight`, `ball3d` and `scene` need `KICK3D_KEYHELPER`. `refine.py` holds the paint search with the added markings; run by itself it shows that holding the stored camera place is not good enough.

Then, for the long scene and the checks on it, in this order, after the above:

1. `long_cameras`: a camera for every picture of shots 0, 8, 6 and 9.
2. `long_follow` (pose service): both players' joints in every picture of those shots.
3. `long_fill` (pose service): looks again where a man was lost, at the place the other views give.
4. `long`: one 3D body per instant for each man, with the chain's motion step.
5. `goal_look` (`KICK3D_KEYHELPER`; paid calls unless the answers are kept): every sighting of the ball from the trap to the net.
6. `goal_ball`: that ball in 3D, to `out/ball_goal.json`. Offline.
7. `back_ball` (`KICK3D_KEYHELPER`; paid calls unless kept): the ball followed back from the pass, to `out/back_ball.json`.
8. `back_touch` (`KICK3D_KEYHELPER`, pose service; paid calls unless kept): touches on the ball from before the pass to the net, and the nearest person at each, to `out/back_touch.json`. Needs `long_motion.json`, `ball_goal.json` and `back_ball.json`.
9. `keeper_follow` (pose service): the keeper's joints, from the man nearest the ball at the first touch after the shot.
10. `keeper`: his body per instant and how the ball left him, to `out/keeper.json`. Offline.
11. `long_scene`: puts players, ball and notes together into `pipeline/live/out/scenes/seriea-pass-long.json`. Needs `long_motion.json`, `keeper.json`, `ball_goal.json`, `back_ball.json` and `back_touch.json`.
12. `others_follow` (`KICK3D_KEYHELPER`, pose service; paid calls unless kept): the other players near the play, and their joints.
13. `others`: their bodies, to `out/others.json`. Offline.
14. `all_scene`: the long scene with them added, to `pipeline/live/out/scenes/seriea-pass-all.json`.

Only checks, which no other step needs: `touches` (after step 7; the touch rule on the ball and the two players alone, to `out/touches.json`), and `resync` and `resync_centre` (after step 11).

## The long scene (2026-12-28)

`pipeline/live/out/scenes/seriea-pass-long.json` (`live.html?scene=seriea-pass-long`). Times in seconds, 0 at the shot.

**Players.** Passer -5.61 to -1.95 (180 instants), scorer -5.44 to +4.10 (458 instants); both have gaps.

**Ball.** 237 points from -5.61 to +2.28, no hole; 235 measured, 2 fitted.

| Stretch | Time, s | Points | From |
|---|---|---|---|
| before the pass | -5.61 to -3.41 | 56 | `back_ball.py` |
| pass to trap | -3.37 to the trap | 70 (68 measured, 2 fitted) | `seriea-pass.json` |
| trap to shot | -0.60 to -0.04 | 15 | `goal_ball.py` |
| shot into the goal | 0.00 to +2.28 | 96 | `goal_ball.py` |

**Events.** pass -3.37, trap -0.60, shot 0.00, goal line 1.18.

**By rule now:** the pass, the trap and the shot show up as sudden changes in the ball's path, and the nearest ankle names who touched it (passer, scorer, scorer). Without the point at the pass, the pass comes out at -3.363. This is a check: the event times in the scene are unchanged.

**Still by hand:** the views were lined up in time with pass pictures picked by hand (and the search back began at the ball's place in them); identity was checked by eye on cut-outs; 19 pictures of the scorer were dropped where a pose was more than 25 cm off the others' body, or next to such a picture.

## The scene with refitted cameras (2026-12-28)

`KICK3D_CORRECTED=out_seriea_shot6 pipeline/workflow/.venv/bin/python -B pipeline/passer/refit_scene.py` (about 7 minutes, no model asked)

Each view met the painted lines, but the views disagreed by up to 20 cm on where a player is. `fit_views.py` fits all four cameras together, on the lines and on the players. The players and the ball are then placed again from the same stored poses and sightings (`ball_sightings.py`). The ball is not used in the fit: the views miss it by 1.8 cm in the middle, 4.0 before. Everything is written to `out_seriea_shot6/`; `out/` is only read.

## Another clip

The scripts run on Serie A unless `KICK3D_CLIP` names another clip of `clip.py`, which holds all that
differs between clips. For the Lamine Yamal clip, with no long pass, the files go to `out_yamal/`:

    export KICK3D_CLIP=yamal KICK3D_KEYHELPER=http://127.0.0.1:8796
    for step in window_cameras long_cameras long_follow window_clocks window_ball window_net \
        window_early long_fill long window_keeper keeper_follow keeper window_scene others_follow \
        others all_scene; do
        pipeline/workflow/.venv/bin/python -B pipeline/passer/$step.py || break
    done

The `window_` scripts are only for such clips. `window_net.py` follows the ball off the post and into
the net, with the free finder of `motion_finder.py`, and finds both events from the ball's path.
`window_early.py` carries the ball's search on to before the third view begins. 
`left_right_rule="window"` in `clip.py` settles left against right from all views at once; `limb_sides.py` then
puts back limbs that traded places where the hips would be turned against the shoulders. Serie A does
neither, but for the folder `out_seriea_shot6_sides`: there (`"both"`) the bodies are made by both rules, and
only the left and right of the legs is taken from the second. The last step writes `pipeline/live/out/scenes/yamal-all.json`.

For the Pulisic clip use `KICK3D_CLIP=pulisic` and leave out `window_early`: a cross in the build-up,
a yellow ball, a bounce before the goal. The files go to `out_pulisic/`, the scene to
`pipeline/live/out/scenes/pulisic-all.json`. `window_ball.py` replaces `clocks.json` with the ball's clocks, so
run `window_clocks` again before running it a second time.

For the free kick of `video/nQh0yHggxbQ` use `KICK3D_CLIP=modric`: the files go to `out_modric/`, the
scene to `pipeline/live/out/scenes/modric-all.json`. It has three steps more. `hand_camera.py` comes first: it
makes the cameras of the close view, which shows too few lines, from points marked by hand. After
`keeper`, `fit_views.py` fits the cameras of all views together, here with the ball. Then
`window_ball.py again` and `window_net.py again` place the ball anew from what was found before,
without asking a model, and `long_fill`, `long`, `keeper_follow` and `keeper` make the bodies anew.

For the Bellingham clip use `KICK3D_CLIP=bellingham`, also without `window_early`: a throw-in, a header,
an overhead kick. `hand_camera.py` comes after `window_cameras`, for shot 10. The scorer wears white
(`scorer_wears_white`). Everybody stands in a crowd, so the finder looks at several pieces of each
picture (`people_area`), the stretches in which another player hides the one followed are listed by hand
(`hidden_in_view`), and mixed tracks were put together by shirt number (`tracks_by_eye`). The files go to
`out_bellingham/`, the refitted version to `out_bellingham_fitted/`, the scene to
`pipeline/live/out/scenes/bellingham-all.json`. In the crowd `leaves_out_other_shirts` drops the pictures in
which a man's pose lies on a shirt of the other team. The scene uses shot 7 only until it swings after
the ball (`clear_range`); the fit has all of it, as the ball sets its clock after the bounce.

For the Ronaldo clip use `KICK3D_CLIP=ronaldo`, with the steps of the free kick but without
`hand_camera`. Three of its views are in slow motion: `shot_speed` says how fast each runs, and every
script then reads its clock from it. The video has 25 pictures a second, too few for a foot swung at
the ball, so three bodies are made for each (`bodies_per_picture`), as many as the slow views show.
In one picture the joint fit takes the wrong paint and moves the camera by 57 pixels; such pictures are
left out of the fit (`largest_jump_in_fit`). The files go to `out_ronaldo/`, the refitted version, which
the page shows, to `out_ronaldo_fitted/`, the scene to `pipeline/live/out/scenes/ronaldo-all.json`.

The page shows the version with refitted cameras, in `out_pulisic_fitted/`:
`KICK3D_CLIP=pulisic KICK3D_CORRECTED=out_pulisic_fitted pipeline/workflow/.venv/bin/python -B pipeline/passer/refit_scene.py`
(about 10 minutes, no model asked). Where a view shows too little to say where its camera looks, such as
the crowd, it is left without one (`leaves_out_loose_cameras`). Four short exchanges of a man's legs that
the rules miss are listed by hand (`legs_exchanged_by_hand`).

## Toes

`app/scene_format/add_toes.py NAME` finds both big toes of every player of a finished scene and puts them into its `k3d-` file. `toes_seen.py` asks the local pose service, `toes.py` places them with the chain's own rule, and `toes_check.py` draws the check sheets. Everything goes to `out_toes/CLIP/`; no scene file of this folder is changed.
