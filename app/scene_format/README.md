# The scene format: `kick3d-scene`, version 1

One JSON file for one goal: the players in 3D, the ball, and the cameras to draw them on the video. A single kick from a live run and a scene with many players are the same file; a single kick has one player, the `kicker`.

```
pipeline/workflow/.venv/bin/python -B app/scene_format/convert.py --all     # rebuild every file from its source
pipeline/workflow/.venv/bin/python -B app/scene_format/convert.py k3d-pulisic
pipeline/workflow/.venv/bin/python -B app/scene_format/add_toes.py k3d-yamal-all   # offline scenes: find the toes, then rebuild the file
pipeline/workflow/.venv/bin/python -B app/scene_format/make_examples.py    # the scenes of the demo page's menu
pipeline/workflow/.venv/bin/python -B app/scene_format/check.py --all       # one line a file; exit status 1 if one is wrong
pipeline/workflow/.venv/bin/python -B app/scene_format/check.py k3d-pulisic --table
```

Files go to `pipeline/live/out/scenes/k3d-NAME.json` and are not in git. The page's server gives them at `/scenes/k3d-NAME.json`.

- **To change the format:** change `fields.py` (the only list of fields; the writer and the checker both use it) and the converter that fills the field, then run `convert.py --all`, `check.py --all` and `example.py`. Raise `FORMAT_VERSION` if a page that reads the old files would break. Never edit an output file.
- **To add a scene:** add a row to `sources.py`. A live run needs its name and its video. An offline scene needs its file's name and its clip in `pipeline/passer/clip.py`.
- **An example for the menu of the demo page:** `make_examples.py` writes `example-NAME.json`, a copy of a scene that is there already, with what it lacks filled in from the project's own files: the menu's title, the scorer's name where another scene of the same kick has it, the checked ball speed (`speed_off_foot`, with its plus or minus in `quality.ball.launch.give_ms`) from the scene of the kick alone, and what the ball meets after the shot, by the rules in `pipeline/passer/goal_events.py`. For those rules it also needs the clip's own `pipeline/passer/out_CLIP/clocks.json` (not for Serie A), and it makes that folder, empty, if it is not there. `quality.example` says what was filled in and from where; what a scene has already is never replaced but for that speed and the title. To add one, add a row there and one in `app/explorer/src/show/clip_menu.ts`. Run it again when a source was built again.
- **Toes of an offline scene:** `add_toes.py NAME` asks the local pose service (port 8782) for them, places them with the scene's own cameras and clocks (`pipeline/passer/toes.py`), and rebuilds the file. The row in `sources.py` names their file: `toes="out_toes/CLIP/toes.json"`. Run it again whenever the scene was built again: `convert.py` leaves out toes that were made for another body, and says so. Answers of the service are kept, so a second run only asks for what is new.

## Fields

Metres and seconds. Time 0 is the foot meeting the ball at the shot. Origin at the middle of the goal line, x into the pitch, y along the goal line, z up. Frames count from 0 in the whole video. `null` means not known.

| Field | What it is |
|---|---|
| `format`, `version`, `name`, `title` | `kick3d-scene`, 1, the file's name, words for the screen |
| `kind`, `captions` | left out in a kick or a move. `kind` "comparison": several bodies of one man, which the page draws as stored, with every name and no speeds. Its `captions`: `figures` (`value` and `label`, both text; shown large) and `lines` (sentences) |
| `examples` | only in a comparison, and may be left out. With it the page shows no 3D but single pictures, one at a time: `title`, `shot`, `frame`, `one_picture` and `several_views` (each a `name` and `joints`: x and y in pixels by the joint's name), `hand_marks` (the same, marked by a person), `wrong_joints` (ringed), two `figures` and `lines` |
| `made` | `how` ("live run" or "built offline"), `date` of the source, `source` (the run or scene), `by_hand` (what a person chose, in sentences) |
| `units`, `axes`, `time_zero` | the paragraph above, in the file |
| `video` | `path` from the project folder (of a video outside it only the file name, which a page cannot load), `fps`, `width`, `height`, `frames` (how many) |
| `joint_names` | the 17 joints, in the order of every body |
| `players` | see below |
| `ball` | `points`: `t`, `xyz`, `kind` ("measured" or "fitted"). `filled`, which may be left out: `t` and `xyz` of places in short holes between the points, on the straight way; they are only drawn, and no number may come from them. `speed_off_foot`: `metres_per_second`, `verdict` (null: never judged), `show` (whether a page may show it), `why` |
| `events` | `name`, `t`, `player` (an `id`, or null) |
| `views` | see below |
| `sound_shot` | the shot whose sound goes with the kick: the first one that shows it |
| `quality` | notes of the source, in its own shape; nothing should depend on them |

**A player:** `id`, `role`, `name` (null unless the owner has confirmed it and it is typed into `sources.py`, `player_names`, or the source has it), `team` (null unless the source has it), `shirt_number` (read by eye from pictures and typed into `sources.py`; null if nobody did), `kicking_foot` ("left", "right", null), `kicking_foot_from` ("swing and sight lines to the ball" where it is the foot that swings, or whose lines of sight pass nearest the ball, at the pass; left out where it is from the kick itself), `times`, `joints` (one body for each time: 17 places, null where a joint is missing), `toes` (`left` and `right`, one place for each time; null if not looked for), `verdict` ("good", "rough", "refused") with `why`, and `doubtful` (joints not to trust at contact; empty for offline scenes, which do not say). A refused player has no times. Three more lists, one entry for each time, say how well he was seen; the next section says how to use them.

**How well an instant was seen**

| List | An entry | Null |
|---|---|---|
| player `support` | 17 whole numbers: how many views measured each joint | the whole list, if the source does not say (a refused run) |
| player `score` | 17 numbers, 0 to 1: the pose model's score for the joint, the middle of the views that see him | the whole list in live runs, which do not store it |
| player `miss_cm` | centimetres from the body to the joints seen in a view: the middle of the joints, then of the views | the whole list in live runs, which do not store it |
| player `toe_support` | `left` and `right`, a whole number an instant: how many views measured that toe, 0 where there is none | the whole list if there are no toes; the field may be left out, as in live runs |
| view `fit_px` | `{player id: [one number a picture]}`: pixels from his drawn joints to those found in that picture, the middle of shoulders to ankles | where he was not found in that picture, or his joints there are not stored: in live runs all but contact |

- `placed_from_ball` (left out if there are none) lists joints that are where they are because the player played the ball there and one view alone saw his foot: `joint` (its number), `from` and `to` (seconds), more than once for a joint that was measured in between. `support` is 0 in that time. They are not measured.
- `support` is never 1: the motion step needs two views to place a joint. 0 is a joint that was not measured and is there only because its neighbours in time were smoothed over it, or is missing.
- A view counts when it has a pose on both sides of the instant, at most 3 pictures apart. `support` is counted before points far off are thrown out, so a few joints that were (`taken_out` in the source, not stored by joint) keep their count.
- `score` is the model's own opinion, and it can be sure and wrong. `fit_px` is the direct answer to "does the drawn body miss the player in this picture".
- `fit_px` null does not mean a bad fit, only that nothing was found to compare with: he may be hidden, out of the picture, or another man was found there.
- The Serie A scene is read from a corrected copy (`corrected` in `sources.py`, made by `pipeline/passer/refit_scene.py`): its cameras were fitted together, and the players and ball placed again. `seriea-pass-all.json` itself is as it was.
- An offline scene did not store its counts of views: the motion step is run again without a model (`pipeline/passer/show_support.py`, about a minute a clip), and the counts are used only if it gives the stored body exactly.

**A view** is one shot of the video: `shot`, `title`, `first_frame` and `last_frame` of the whole shot, `contact_frame`, `speed` (seconds of the kick in one second of video; under 1 in slow motion), `used` (whether the 3D was made with it) with `why` not, and lists side by side: `times`, `frames`, `cameras`; and `fit_px`, above.

- Every view has its own `times`. They need not be the players' times: see the next section.
- `frames` has the picture at that time, `cameras` its camera; both null where there is none. In a live run two times can have the same frame.
- A view that was not used can still have one camera, at contact.

**A camera** is 14 numbers: place x, y, z (metres); rotation from world to camera by rows (3 to the right, 3 down, 3 forward); focal length in pixels; lens term k1. With `right, down, forward` = rotation x (point - place), `u = right / forward`, `v = down / forward`, `bend = 1 + k1 (u² + v²)`:

`pixel = (width / 2 + focal · u · bend, height / 2 + focal · v · bend)`

## What is drawn between two instants

- **A player** is on a straight line between two of his instants if they are no further apart than 0.05 s or 1.5 times his own usual step (the middle one of his steps), whichever is longer. Over a longer gap he stays at the nearest instant for up to half a usual step, then disappears. Before his first and after his last instant he also stays for half a step.
- **The ball** is on a straight line between two points up to 0.06 s apart. Over a longer gap, and outside its points, there is none.

The rule is in the code twice: `app/scene_format/drawn.py` for the converter and the checker (with a thousandth of a second for rounded times), and `app/explorer/src/show/scene_model.ts` for the page (`bodyAtTime`, `ballAtTime` and the constants over them). Change both together.

## What the checker says

One line a file. **ok**: the file is as the format says, and in no view is a body more than 20 cm, or the ball more than 40 cm, from what was seen (the middle of its pictures there). **WRONG**: one of these does not hold; exit status 1. **NOT COMPARED**: the format is right, but the source found nothing to hold the 3D against; no fault, and no praise.

- The line says at what share of the instants there was something to compare with in at least one view, and in what share of the pictures they are drawn in. A live run stores the kicker's joints at contact only, so nearly all of his motion is not compared.
- After "not compared" come the players, and the views of a player or the ball, that were never held against anything.
- A live run says which sighting of the ball it used. An offline scene does not: where a picture has several, the nearest is taken, which flatters, and the line says how often.
- The joints and the ball in the pictures are the ones the 3D was made from. A small distance says that the views agree, not that the 3D is right.
- `--table` prints each view and player, and what was compared of each.

## Example

`k3d-pulisic.json`, with long lists cut:

<!-- example: made by example.py -->
```
{
  "format": "kick3d-scene",
  "version": 1,
  "name": "k3d-pulisic",
  "title": "Pulisic, bicycle kick",
  "made": {"how": "live run", "date": "2026-12-27", "source": "run4-pulisic", "by_hand": []},
  "units": "metres, seconds",
  "axes": "origin mid goal line, x into the pitch, y along the goal line, z up",
  "time_zero": "foot meets ball at the shot",
  "video": {"path": "video/pulisic-bicycle-kick.mp4", "fps": 60.0, "width": 1920, "height": 1080, "frames": 5310},
  "joint_names": ["nose", "... 16 more"],
  "players": [{"id": "kicker", "role": "kicker", "name": null, "team": null, "shirt_number": null, "kicking_foot": "right", "times": [-0.5, "... 45 more"], "joints": [[[6.643, -6.109, 1.395], "... 16 more"], "... 45 more"], "toes": {"left": [[6.537, -5.843, -0.007], "... 45 more"], "right": [null, "... 45 more"]}, "support": [[2, "... 16 more"], "... 45 more"], "score": null, "miss_cm": null, "verdict": "rough", "why": ["limbs keep their length: {'upper arm': [[0.269, 2.0], [0.27, 2.5]], 'forearm': [[0.252, 2.4], [0.231, 3.3]], 'thigh': [[0.451, 6.7], [0.411, 4.4]], 'shin': [[0.396, 3.6], [0.375, 3.3]]} (should be 8 in 10 instants within 8% (middle limb), 20% (worst); values: metres, cm off)"], "doubtful": []}],
  "ball": {"points": [{"t": 0.0, "xyz": [7.425, -6.852, 1.793], "kind": "measured"}, "... 11 more"], "speed_off_foot": {"metres_per_second": 19.5, "verdict": "good", "show": true, "why": []}},
  "events": [{"name": "shot", "t": 0.0, "player": "kicker"}],
  "views": [{"shot": 0, "title": "Angle 1", "first_frame": 0, "last_frame": 523, "contact_frame": 274, "speed": 1.0, "used": true, "why": [], "times": [-0.5, "... 45 more"], "frames": [244, "... 45 more"], "cameras": [[53.016, "... 13 more"], "... 45 more"], "fit_px": {"kicker": [null, "... 45 more"]}}, "... 5 more"],
  "sound_shot": 0,
  "quality": {...}
}
```
<!-- end of example -->
