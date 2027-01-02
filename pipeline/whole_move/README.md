# The whole move

The live run makes 3D for about half a second round the shot. `pipeline/whole_move/` takes the live run's events and
its video and makes the rest: a camera for every picture, the ball from the pass to after the shot, who
passed it, and the passer and the scorer in 3D. Nothing about a clip is typed in. The live run may still be
going: each step starts as soon as the events it needs are there, so start it together with the live run.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B pipeline/whole_move/run.py EVENTS_FILE VIDEO NAME [--quick CUTS] [--no-goalkeeper]

It works in `pipeline/whole_move/out/NAME`. `summary.json` there has the verdict on each part. The scene goes to
`pipeline/live/out/scenes/auto-NAME.json` unless the whole is refused; then it stays in the folder as `scene.json`.

**What there is, is shown.** A weak part is shown and called rough; a part that is missing or not where the pictures
have it is left out; `why` of the last event has a plain line on each. The whole is refused only without a body of
the scorer, or if the views cannot be put together. Without a ball the scorer is still shown.

| Switch | What it does | Without it |
|---|---|---|
| `KICK3D_WHOLE_STRICT=1` | one refused part refuses the whole move | what there is, is shown |
| `KICK3D_WHOLE_SPARE_BALL=0` | a second ball that lies about is not taken out of the ball's path | it is, with one more request |
| `KICK3D_WHOLE_KICK_IN_HOLE=0` | a clear kick while the ball is hidden, or beside a single wrong point, is not looked for | it is, and such points are left out |
| `KICK3D_WHOLE_REPAIR_JUMPS=0` | places that the ball cannot have flown through, out of its way and back (`ball_jumps.py`), stay | at most two in a row become the way between the places beside them, as `interpolated` points (`ball_repair.py`); more are a hole. `quality.ball.repaired` tells each |
| `KICK3D_WHOLE_BALL_FLIGHT=0` | after the shot, points the ball cannot have come to stay, and its flight is not carried on (`ball_flight.py`) | such points are left out, and where the views lose the ball its flight is calculated on to the goal line, as `fitted` points |
| `KICK3D_WHOLE_SOLVER=1` | one body of fixed limb lengths is fitted to each man (`one_body.py`, the Workflow `body-solver` on this laptop) | the triangulated bodies stay |
| `KICK3D_GOALKEEPER=0` | no goalkeeper, as `--no-goalkeeper` | he is made |
| `KICK3D_WHOLE_FULL_STRETCH=1` | after the scene is published it is written again, as `auto-NAME-full.json`, with every player from the first to the last instant that two views have him and the 3D agrees it is the same man (`longer_players.py`, `full_stretch.py`); the bodies already shown do not change, and where two views lose him nothing is drawn | the scene is written once, and a player ends at the first hole in his poses |

**The ball after the shot.** A calculated flight has gravity, drag and one steady spin. It ends at the goal line, on
the ground or after 1.5 s. The scene has an event `goal line` only if the ball, measured or calculated, passes it
clearly inside the goal; `quality.ball.flight` says where it passes and how sure that is. A calculated crossing counts
as 0.2 m unsure at least: nearer than that to a post or the bar it is called unclear, and there is no event.

`--quick` names the cuts that make it fast (`quick.py`); without it `tiles,looks,short,cameras` are made; `all` adds
`views`, which costs too much accuracy; `none` makes none.
The poses come from a ViTPose service of its own (`pose_server.py`), started and stopped by `run.py`: the same
model and answers as the service on port 8782, but it answers all waiting questions together.

| Starts at | What |
|---|---|
| a view's `camera` event | its cameras for all pictures; the ball in whole pictures of it |
| a view's `joints` event, and its cameras are done | the scorer in that view |
| `body3d` | which views are used; the clocks, from the scorer's joints and then from the ball; the ball's path; the passer; both bodies |
| the clocks | the goalkeeper, beside all of the above; the scene waits for him 10 s at most |
| `body3d_seq` | the scene |

The goalkeeper is made unless `KICK3D_GOALKEEPER=0` or `--no-goalkeeper` is given (`goalkeeper_side.py`; how he is
chosen and judged: `GOALKEEPER.md`). He works in `pipeline/whole_move/out/NAME/keeper`. If he is refused or fails,
the scene is written without him. If he is late, it is written without him, and once more with him when he is done, up to
120 s later, as `auto-NAME-keeper.json`. His verdict never counts for the whole move.

## Events

While it runs it adds a line to `pipeline/whole_move/out/NAME/events.jsonl` the moment each piece exists: one JSON
object a line, numbers only, no pictures. The lines are also printed, each beginning with `EVENT `.

Every event has:

| Field | Meaning |
|---|---|
| `t` | seconds since the program started. With the live server that is about when the live run started |
| `made` | only for what was made of a view before it was known that the view is used: when it was made. `t` is then when it was told |
| `start` | when the program that made this began, on the clock of `t`. On every event but `whole_start`, `whole_done`, `whole_refused` and the last `whole_keeper` |
| `seconds` | from `start` until this was made, so waiting for Roboflow is in it. `t` can be later than `start` + `seconds`: cameras and joints made view by view are told only once the views agree. Draw from `start`, not from `t`. A program that tells several things (`whole_ball`) has the same `start` on each; its last one has the whole length. For `whole_done` and `whole_refused` it is the whole run |
| `step` | the name of the event, always beginning with `whole_` |
| `where` | `"Roboflow, hosted Workflow"`, `"Roboflow, hosted model"` (called directly, not a Workflow) or `"This laptop, local code"` |
| `workflow` | list of the Workflow definitions asked; only with `"Roboflow, hosted Workflow"` |
| `what` | one sentence in plain words, to show as it is |

Units: metres and seconds. `time`, `times`, `from`, `to` are seconds from the shot, negative before it. A place
is `[x, y, z]`: origin mid goal line, x into the pitch, y along the goal line, z up, as in `app/scene_format/`.
A `shot` is the live run's number of the cut. A joint list has the 17 joints of `app/scene_format/fields.py`, `null` for
a joint that is not known.

| `step` | When | Its own fields |
|---|---|---|
| `whole_start` | once, first | `name`; `shots`: the views used; `left_out`: `{shot: reason}`; `window`: `[from, to]`, the most that is looked at; `body_solver`: whether one body is fitted to each man (`KICK3D_WHOLE_SOLVER=1`) |
| `whole_cameras` | once a view, in any order | `shot`; `from`, `to`; `pictures`: how many have a camera; `line_miss_px`: middle distance from the painted lines |
| `whole_scorer` | once a view, in any order | `shot`; `from`, `to`; `pictures`: in how many he was found |
| `whole_clocks` | once | `late`: `{shot: seconds}`; `miss_cm`: `{shot: number}`; `used`: list of shots; `left_out`: `{shot: reason}` |
| `whole_ball` | once a batch | `points`: `[{"time", "place"}]`, only the new ones; `direction`: `"back"`, `"ahead"` or `"between"`; `rough`: always `true` |
| `whole_touches` | once | `touches`: `[{"time", "place", "change", "kind"}]`, `change` in m/s, `kind` `"touch"` or `"bounce"`; `points`: how many ball points were kept; `late`: as in `whole_clocks`, now settled by the ball |
| `whole_passer` | once | `verdict`: `"found"`, `"none"` or `"refused"`; `time` and `distance` (metres from the ball to his nearest joint), `null` unless found; `why`: the reasons, also touches nobody was near enough to have made, or `null`; `scorer_touches`: `[{"time", "distance"}]` |
| `whole_passer_track` | once a view, only if he was found | `shot`; `from`, `to`; `pictures` |
| `whole_bodies` | once a man; with the body solver also `solved`, `before` (the triangulated `joints`) and `solve_seconds` | `role`: `"scorer"` or `"passer"`; `from`, `to`; `bodies`: how many; `times` and `joints`: about 10 bodies a second, for drawing; `placed_from_ball`: as in the scene, the joints that the ball placed and no view measured, `{joint, from, to}`, or null |
| `whole_keeper` | up to four times | `state`: `"chosen"`, then `"body"`, then `"shown"` or `"left_out"`; if he is late, `"left_out"` first and the others after it. See below |
| `whole_scene` | once, only if the whole is not refused; again, with another `address`, for a late goalkeeper, and for players shown for longer (`KICK3D_WHOLE_FULL_STRETCH=1`) | `address`: what to fetch, `/scenes/auto-NAME.json`; `page`: `/show.html?scene=auto-NAME`; `from`, `to`: the ball's first and last time |
| `whole_done` | last, if the whole is not refused; after a late goalkeeper once more, with him, and after players shown for longer once more | `verdict`: `"good"` or `"rough"`; `why`: list, a line on every part that is cut short or left out, and one if the live run gave no motion of the kicker, so that the scorer's is the whole move's own; `parts`: `{"ball" / "passer" / "scorer": {"verdict", "why"}}`; `seconds`; `paid`: requests; `keeper_seconds`: only in the second one, when he was there (`seconds` stays); `longer_seconds`: the same for the players shown for longer; `goalkeeper`: as his last event, missing if he is switched off |
| `whole_refused` | last, instead of `whole_done` | as `whole_done`, with `verdict` `"refused"`; `reasons`: list of sentences to show |

`whole_keeper`, by `state`:

- `"chosen"` (hosted Workflow `kick3d-who-goalkeeper`): `choice`: `"found"` or `"unchecked"`; `why`; `views`: the shots he was
  named in; `place`: his hips; `time`: the instant he was looked for.
- `"body"` (this laptop): `verdict`: `"good"` or `"rough"`; `why`; `views`: the shots his body is made from; and `from`, `to`,
  `bodies`, `times`, `joints` as in `whole_bodies`. It ends where his limbs stop holding their length, often in the dive.
- `"shown"` or `"left_out"` (after `whole_scene`): `in_scene`; `verdict`: `"refused"` if left out; `why`; `views`; `from`, `to`;
  `waited`: seconds the scene waited for him. If shown he is in the scene's `players` with `role` `"keeper"`.

- `whole_done` or `whole_refused` is always the last event; only `whole_done` can come twice. After a refusal, steps may be missing.
- Ball points come outwards from the shot, both ways at once, then those in between: sort them by `time`.
  They are rough. A later batch can hold a time again; the later one counts. The scene's ball replaces them all.
- The last ball points and the bodies are the same coordinates as the scene: nothing has to be moved.
- The move ends where the ball ends: when it lies still, is lost, or leaves every view, at most 2.5 s after the
  shot. So the bodies and the scene can end before `window` does, and the views' cameras after them.
- New fields may be added; ignore what you do not know.

One line of each kind (made up, to show the shape):

    {"t": 0.0, "step": "whole_start", "where": "This laptop, local code", "what": "The live run is read: three views show enough before the shot.", "name": "seriea", "shots": [0, 6, 8], "left_out": {"3": "the same camera place as shot 6"}, "window": [-5.0, 2.5]}
    {"t": 19.6, "step": "whole_cameras", "where": "This laptop, local code", "what": "Every picture of this view now has a camera, held on the painted lines.", "shot": 8, "from": -4.96, "to": 1.2, "pictures": 309, "line_miss_px": 0.93}
    {"t": 41.2, "step": "whole_scorer", "where": "This laptop, local code", "what": "The scorer is followed back and forth from the shot in this view.", "shot": 6, "from": -4.96, "to": 0.0, "pictures": 123}
    {"t": 54.0, "step": "whole_clocks", "where": "This laptop, local code", "what": "The views are lined up in time by the scorer's joints.", "late": {"0": 0.0, "6": 0.053, "8": 0.04}, "miss_cm": {"0": 0.8, "6": 1.8, "8": 0.8}, "used": [0, 6, 8], "left_out": {}}
    {"t": 61.3, "step": "whole_ball", "where": "Roboflow, hosted Workflow", "workflow": ["kick3d-ball-looks"], "what": "The ball is found in several views and placed in 3D where they meet.", "points": [{"time": -0.08, "place": [12.66, 7.13, 0.23]}, {"time": -0.16, "place": [13.11, 7.29, 0.48]}], "direction": "back", "rough": true}
    {"t": 136.0, "step": "whole_touches", "where": "Roboflow, hosted Workflow", "workflow": ["kick3d-ball-track"], "what": "Where the ball suddenly changes speed, somebody touched it.", "touches": [{"time": -3.36, "place": [56.83, -5.12, 0.17], "change": 22.3, "kind": "touch"}], "points": 151}
    {"t": 144.5, "step": "whole_passer", "where": "Roboflow, hosted model", "what": "The person nearest the ball at the touch before the scorer's is the passer.", "verdict": "found", "time": -3.36, "distance": 0.27, "why": null, "scorer_touches": [{"time": -0.6, "distance": 0.22}]}
    {"t": 160.1, "step": "whole_passer_track", "where": "This laptop, local code", "what": "The passer is followed both ways from the pass in this view.", "shot": 0, "from": -4.96, "to": -2.8, "pictures": 55}
    {"t": 204.0, "step": "whole_bodies", "where": "This laptop, local code", "what": "One 3D body an instant, from all views that see him.", "role": "passer", "from": -4.9, "to": -2.68, "bodies": 112, "times": [-4.9], "joints": [[[60.1, -3.2, 1.62], null]]}
    {"t": 205.2, "step": "whole_scene", "where": "This laptop, local code", "what": "The scene is written and held against the pictures.", "address": "/scenes/auto-seriea.json", "page": "/show.html?scene=auto-seriea", "from": -4.88, "to": 1.2}
    {"t": 205.3, "step": "whole_done", "where": "This laptop, local code", "what": "The whole move is finished.", "verdict": "good", "parts": {"ball": {"verdict": "good", "why": ["98% of the instants are measured"]}}, "seconds": 205.3, "paid": 41}
    {"t": 150.0, "step": "whole_refused", "where": "This laptop, local code", "what": "The whole move is not shown.", "verdict": "refused", "parts": {"passer": {"verdict": "refused", "why": ["two people are about as near the ball"]}}, "reasons": ["passer: two people are about as near the ball"], "seconds": 150.0, "paid": 64}

### In the live page's stream

With `KICK3D_WHOLE_MOVE=1` the live server starts the whole move together with the live run and sends these events as
they come, so between those of the live run: the first after `body3d`, most before `done`. They are unchanged but for one
more field: `run_t`, seconds since the live run started. The stream then ends after `whole_done` or `whole_refused`, not
after `done`; if the live run fails the whole move is stopped. Without the variable the stream ends as it always did. NAME is then the run's id. If the program
breaks off, the server itself sends a `whole_refused` with empty `parts`. A stored run that has these events
replays them the same way, at the time they came. In the file of the recording (`app/explorer/runs/ID/recorded.jsonl`)
`t` is the time since the live run started, as for all other events, and `whole_t` the event's own `t`; `start` stays on the clock of `whole_t`.
