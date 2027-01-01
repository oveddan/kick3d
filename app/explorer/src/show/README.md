# The demo page

`http://localhost:8781/show.html` plays stored runs and stored scenes. Nothing on it is worked out live.

Every choice on the page is also in its address, and the address bar follows what you click. So set the
page up as you want it, then copy the address.

| Parameter | Values | Without it |
|---|---|---|
| `scene` | name of a stored scene, such as `example-seriea-pass-and-shot`; wins over `run` | the first example of the menu, if there is no `run` either |
| `run` | name of a stored run | none |
| `style` | `new`, `classic`: the look; `classic` is the page as it was before the chart over the whole clip. `look=classic` does the same. The switch is under More | `new` |
| `units` | `mph`, `metric`: the unit of every speed on the page; `metric` is m/s, with km/h beside it where there is room. The scenes and runs are in m/s either way | `mph` |
| `player` | whose own curves the chart shows, by his id in the scene, such as `scorer`, `passer`, `keeper`, `defender-1`; a click on him, his name or, with `numbers=on`, his row does the same | those of the whole move |
| `view` | `single`, `tiles`, `3d` | `single` |
| `shot` | the main shot, by its number in the video | the first with a pose |
| `shots` | the shots shown as tiles, by their numbers in the video, such as `0,7,8` | all usable ones |
| `no_camera` | `on`, `off`: also the angles without a solved camera in the row of angles | `off` |
| `t` | seconds from contact to open at, such as `-0.4` | `0` |
| `speed` | `1`, `0.5`, `0.25`, `0.1` | `1`; in the 3D of one kick `0.25` |
| `look` | `side`, `goal`, `above`, `wide`; in a whole move `whole` (the ball and the players but for the scorer's team mates, always filling about 60% of the picture), `pitch`, `ball`, `scorer`, `goal`, `above` | near the shot's own camera |
| `eyes` | in the 3D, through whose eyes it is seen, by his id in the scene, such as `scorer`, `keeper`; alone it opens the 3D | the free camera |
| `video` | `on`, `off`: at an angle, the 3D alone from that same camera | `on` |
| `fly` | seconds the camera takes from one angle to another, or into and out of the 3D; `0` cuts | `0.4` |
| `pose` | `on`, `off` | `on` |
| `labels` | `on`, `off`: in the 3D, the text inside the picture: the speeds of the foot and the ball, the distance to the nearest defender, the cameras' names and, with `names=on`, the players' names. A video keeps its own either way | `off` |
| `numbers` | `on`, `off`: the panel with the numbers, the table of players and "About these numbers", beside the picture. The classic look always has it, and a comparison opens with it | `off` |
| `names` | `on`, `off`: in a whole move, the players' names over them on the video and, with `labels=on`, in the 3D. The switch is under More | `off` |
| `face` | `on`, `off`: a short pointer from the head to where the player faces, from his ears and nose | `on` |
| `smooth` | `on`, `off`: the poses smoothed over 0.16 s, for display only; the numbers never use it | `on` |
| `repair` | `on`, `off`: a joint that jumps away for a moment is put back between where it was before and after, for display only | `on` |
| `max_bone` | a bone longer than this many times the player's own usual length has a joint in the wrong place | `1.4` |
| `min_bone` | the same for an arm or leg bone, or a side of the trunk, that is too short | `0.6` |
| `longest_bridge` | the most seconds between the good moments on either side of such a joint; over a longer hole it is not drawn | `0.4` |
| `min_views` | in how many views a joint must have been measured to be drawn | `2` |
| `max_fit_share` | on a video: how far a pose may be from the player's own 2D joints, as a share of his size in the picture | `0.15` |
| `least_fit_px` | the pixels (of the 1920 wide picture) that are always allowed, however small he is | `8` |
| `max_fit_px` | a cap in pixels on top, whatever his size, or `none` | `none` |
| `show_weak` | `on`, `off`: what those limits and the repair take out, drawn faint where it was measured | `off` |
| `unseen` | `faint`, `full`: on a video, a player whom that view does not see himself (hidden, or not found for more than about 0.8 s on end) drawn faint and without his name. Only for scenes that say in which pictures each player was found | `full` |
| `blend` | `on`, `off`: in slow motion, a fade from each picture of the video to the next | `off` |
| `footprint` | `on`, `off`: in the 3D, what a replay camera sees of the grass, for the camera under the pointer, else for the shot last on screen | `off` |
| `lines` | `on`, `off` | `off` |
| `close` | `on`, `off` (close-up on the kicker; in a whole move, on the ball) | `on` for one kick, `off` for a whole move |
| `example` | in a comparison of pictures: a number from 1 | 1 |
| `sound` | `on`, `off` | on, unless turned off before for this clip |
| `debug` | `1`: how far the pose and the ball are from what the run found in 2D, in every shot | off |
| `selftest` | `1`: instead of all this, load and draw every scene and show a table of what worked | off |

Example: `show.html?run=run4-pulisic&view=tiles&shots=0,7,8&t=-0.4&speed=0.25`

- The defaults are at the top of `settings.ts`.
- A 3D view turned by hand is not in the address, only the preset it started from.
- A browser plays sound only after the first click or key on the page.

- "Ball position is approximate in this angle" appears where the pose or the ball is in the middle more than 15 cm off.
  Only stored runs hold the 2D points for this, so scene files never show it.
- A ball point more than 30 cm off the straight way between its neighbours is drawn faint.

- A second click on the picture of the angle on screen hides its video, a third shows it again. While it
  is hidden, drag to look around; the next click flies back to the camera. A shot without a solved
  camera keeps its video.

- In the 3D every replay camera turns and zooms as it did when it filmed the present moment, smoothed like the
  poses. Where a shot has no camera for that moment, its marker keeps the nearest one and is drawn faint. A click on
  a marker flies into that camera, like a click on its picture.

- "Through the eyes of" puts the camera at a player's eyes and turns it with his head (`eye_view.ts`), never towards
  the ball. His right goes from ear to ear; ahead goes from between the ears to halfway between his nose and his eyes. A
  direction no neck allows (over 110° from the trunk), or that comes faster than a head turns (1200° in a second), is
  left out: a hole is crossed on the way between its two sides, and after 0.5 s without a head the shoulders say where he
  looks. The picture is 90° wide. His own head and the replay cameras are not drawn. Dragging does nothing there.
- The view is averaged over 0.3 s for the direction (`TURN_WINDOW`) and 0.2 s for the place (`PLACE_WINDOW`), weighted to
  the middle. Tried on all players of the four examples from 0.1 to 0.5 s: at 0.3 s the shake from one picture to the next
  is 2 to 9 times less, while how far a head turns in half a second stays within 8%. (Measured before the neck check and the
  filling of gaps in time.)

- `min_views` and the `fit` limits are one rule, in `confidence.ts`, for the video, the tiles and the 3D. Where a
  scene does not say how many views saw a joint, or how far a pose is off, nothing is hidden. A joint that the
  ball placed (`placed_from_ball` in the scene) was measured by no view: its limbs are drawn faint, with any limit
  and on the live page too (`placed_from_ball.ts`).

- The repair (`body_repair.ts`) checks every player against himself: his usual bone lengths, and how fast a
  body can move. It also fills holes no longer than `longest_bridge`. Hips or shoulders that are too wide for longer
  than that are drawn at their usual width, round the middle that was measured. The kicking leg below the hip is never
  touched round the kick, and the numbers never use a repaired pose.

- The chart over the whole clip is also its timeline: drag along it to move the time. `speeds.ts` works out the
  speeds, `story.ts` picks the two or three that are shown, `story_chart.ts` draws them. Speeds are the slope of a
  line fitted to the measured positions over 0.2 s (`RUN_WINDOW`; a hand over 0.1 s), never the poses as they are
  smoothed and repaired for display, not across a hole or an event of the ball, and without the joints that fail
  `min_views`. A run is the middle of the hips along the grass. The foot is the ankle, as in the panel. The speed
  of a passing foot that the ball placed is drawn as in doubt, and no peak is named.
- The 3D of a single kick lasts under a second of seven, so the chart shows that stretch alone. The thin line
  under it is the whole clip: its marked part is the kick, exactly under the chart, its ends are the rest, each at a
  scale of its own (`time_scale.ts`).
- Every event of a scene has a line and a name (`event_names.ts`). The name has one side of its line for good, chosen
  from what is beside it; the playhead goes by behind the letters, and behind the plate of a value. Events too close
  for two names share one ("Goal line, post, net").
- The delivery to the scorer is the last `pass`, `cross` or `header` before the shot (`deliveryOf`). Its two tiles are
  called by what it is, and have a dash in a scene without one, so that the panel has the same shape for every scene.
- A whole move ends when the first of the players who are there to the end is gone (`endOfMove` in `move_end.ts`):
  those whose 3D stops within 0.7 s of the last one's. What was measured after that is not shown and not counted.
- The table of players is in one order in every scene, and scrolls where it is longer than its room.
- The foot has a curve only while it swings at the ball, from its slowest moment before the peak to its slowest one
  after (`swingRound`). Before that it runs, and in a stride it is about twice as fast as the body.
- The ball's curve runs over the whole move, from the first place the ball was measured to the last, and breaks
  where it was not seen. Right after the shot it is left out for as
  long as it reads more than the checked speed off the shot allows (its own plus or minus, at least 1 m/s); "About
  these numbers" says for how long and what it read. A pale band as high as the plus or minus goes from the shot to
  where the curve starts. A faint line joins two parts across a touch, never across
  a hole (`curve_joins.ts`).
- What no body can do is dotted: a run above 10.5 m/s, or one that changes by more than 25 m/s in a second. The
  limits are at the top of `speeds.ts`. No such stretch counts for a top speed.
- One number, one source. A player's top speed on the chart is the one of his row. "Ball" is the speed off the
  foot, as on the panel; the curve is "Ball along its path". A scene of a whole move has the checked speed off the
  foot in its own file, as the examples do. For a `k3d-CLIP-all` without one it is taken from the scene of the same kick
  alone, `k3d-CLIP`, if that is rated good and has the same contact frames (`scene_source.ts`). Without either it shows the highest speed along the path, marked "not checked".
  Every speed is put in the reader's unit and rounded in `speed_text.ts` and nowhere else, and every reading of the
  present moment is `readingAt`.
- "Players" in the 3D frames the near post, the keeper, the scorer, the ball and the defenders near the scorer; one
  further off than 6 m counts as if he stood at 6 m (`pointsToFrame`).
- With `names=on`, only the scorer, the passer, the keeper and the defender who gets nearest to the scorer always have their names;
  the others have them under the pointer, on their row too, or when they are chosen.
- A name goes where it covers no drawn player, nor his own head or raised hands, and where its line crosses none
  (`name_places.ts`). Players the scene does not hold are not known to it.
- The angles are numbered for the page, those with a pose first. A shot's number in the video is in the tooltip and
  in the address.
- A scene whose file says `kind: "comparison"` holds several bodies of one man. It opens in the 3D from above, paused
  at contact, with every name, the poses as stored (`smooth` and `repair` off) and its captions large in place of the
  speeds (`comparison_panel.ts`). These defaults do not go along to the next clip.
- A comparison whose file has `examples` shows no 3D: one large picture at a time, with the joints of a single model and
  of several cameras on it, and the hand marks (`examples_page.ts`, `example_drawing.ts`). The left and right arrows step.
- An angle has two extents. `footage` is its shot of the video, from cut to cut, and is what plays and loops
  (`played_span.ts`); `moments` are the pictures whose camera is known, and only on those are the players and the ball
  drawn (`isCameraKnownAt`). A scene older than the format has cameras for the pass and the shot only: the rest of
  its footage plays as video alone. Its cuts are those of the clip's `bestRun`; without that run the footage is as long as
  the timeline, and may run on into the next shot.
- The menu offers the few scenes of `EXAMPLES` in `clip_menu.ts`, and what is on the page. Their files are made by
  `app/scene_format/make_examples.py`, so that all have the same things filled in. Every other scene and run opens by
  its address.
- "Ran" is the way a player ran while he was measured, not in the whole clip.
- Close-up, sound, the stored runs of a clip, the shots shown as tiles and the choices of display are under More.
- The two looks: `show.css` has the classic one first and the new one on top of it, and `theme.ts` has the colours
  of what is drawn on the canvas for both.

- Between two measured instants a player is drawn on a straight line if they are no further apart than 0.05 s or 1.5
  of his own usual steps, whichever is longer. Over a longer gap he stays at the nearest instant for half a step, then
  is not drawn. For the ball the limit is 0.06 s.

Keys: space plays, left and right step one picture, 1 to 9 pick a shot like a click, F flies into the 3D and back,
T shows the tiles.

## Building it

The page is TypeScript: `app/explorer/src/show.ts` and the modules in this folder. The browser loads what
`tsc` makes of them, `app/explorer/show.js` and `app/explorer/show/*.js`; those are not in git. In the root of
the repository:

- `npm ci` once, and `npm run build` after every change. Without a build the page does not open.
- `npm run watch` builds at every save; an open page then reloads itself.
- `npm run typecheck` only checks the types.
- `npm test` runs the tests of what is decided without drawing, in `tests/explorer/`. It needs no build.

An import names the built file (`./clips.js`). `scene_format.ts` has the types of a scene file,
`old_scene_format.ts` those of the format before it, and `run_events.ts` those of a stored run.

## When the file format changes

One file reads the format `kick3d-scene`: `scene_file.ts`. It turns a file into the page's own model,
which is written down at the top of `scene_model.ts`; nothing else on the page sees the file.

1. Change the types in `scene_format.ts`, then `scene_file.ts`, and add the new version to `VERSIONS_READ`.
2. Open `show.html?selftest=1`. Every scene should say "loaded".

A file with an unknown version, or without a field the page needs, is not shown: the page names the
field. What may be missing: the ball, a view's cameras, a player's 3D, names, events.
