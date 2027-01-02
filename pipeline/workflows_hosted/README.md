# The kick chain as Roboflow Workflows

Measured 2026-12-24 on Roboflow's hosted service; camera row updated 2026-12-27, one-line version 2026-12-28. "Live chain" is `pipeline/live/`, which runs on the laptop and is unchanged.

| Step | Workflow today? | Stock blocks used | Custom code | What Roboflow would need |
|---|---|---|---|---|
| Read the video, cut out frames | Tested on one clip, in pieces of up to about 14 MB sent as text (`video_in/`): the block decodes the piece, finds the cuts and hands a frame to our ball detector. Not in the chain yet | our RF-DETR ball detector, behind it | decodes the piece, finds the cuts, hands on a frame | A video file as an input of a hosted Workflow |
| Find the cuts | Yes, `pipeline/cuts_cloud/cut_chunk.json` (built earlier, not saved in the workspace) | none | the cut detector | Memory between requests. Today frames go in overlapping runs of 500, joined by a script |
| Pick the kick shots | Yes, `kick3d-pick` | Google Gemini | reads the answers, builds the whole-video picture and question, applies the rule | Several pictures per question. Today the sheets are drawn on the laptop |
| Contact frame, coarse | Yes, `kick3d-contact`. Not good enough alone: within one tile on 16 of 35 known contacts, mostly late otherwise | Google Gemini | tile number to frame number | Several pictures per question |
| Contact frame, coarse, of the scoring contact only; and a judge of all contacts | Not saved there, sent whole: `kick3d-contact-goal`, `kick3d-contact-judge`. Their question is the input `prompt`, with a default from `prompts/`. Off unless asked for (`../workflows_run/README.md`) | Google Gemini | reads the answers; the sheet of the judge is drawn on the laptop | Several pictures per question. Not measured yet |
| Contact frame, exact, and the kicker's box | Yes, `kick3d-contact-exact`, a second request after `kick3d-contact` (`contact_exact/`). Within 2 frames on 29 of 35 kicks with good labels (laptop 29); on the 22 it was not tuned on 18 (laptop 19). Worse on Serie A (8 of 13, laptop 11). 4 model calls and about 41 s a shot | Google Gemini | draws the sheets of cropped frames, converts boxes and tiles to frames | A video input with a block that fetches frames by number, so that it is one request |
| Camera of each view | Half. Our solver runs hosted: same accept or refuse as the laptop on 10 Ronaldo and Pulisic frames, 5 to 8.5 s for a frame with a camera since the tries run on 16 processes (2026-12-27; 18 to 29 s on one core; `camera/`). The two networks do not yet: their code runs there (torch on CPU, about 5 to 7 s a picture), their weights were not tried | none | our solver, 17 files | A way to host weights of any architecture, and a GPU for Python blocks |
| Joints of the kicker | Yes, `kick3d-picture` | crop, resize, rotate, **our RF-DETR Pose** | places the crop, picks the person | Nothing |
| Ball in the picture | Yes, in `kick3d-picture` | crop, **our RF-DETR ball detector**, SAM 3 if it finds nothing, condition, drawing | picks the ball by size and distance to the foot | Nothing |
| 3D body from all views | Yes, `kick3d-body`; with the joints in one request, `kick3d-views-to-body`. Cameras are an input | as `kick3d-picture` | `pipeline/live/body3d.py`, whole | A stock multi-view block would remove the custom code |
| Ball in 3D, speed, the moving sequence | Yes, as five Workflows called in turn by a script (`motion/`): `kick3d-motion-joints`, `kick3d-motion`, `kick3d-ball-pictures`, `kick3d-ball`, `kick3d-ball-streaks`. With the laptop's joints given: the motion is identical to the laptop's on 7 of 7 clips, the ball within 1 cm and 0.3 m/s. All hosted with our RF-DETR Pose, no toes: a motion on 5 of the 6 clips that have one, 2.8 to 7.3 cm from the laptop's ViTPose motion; Ronaldo refused, as on the laptop with the same model. 7 to 39 s and 24 to 77 s. The camera of every picture, the contact frames, the kicker's box and the cutting of pictures are inputs | our RF-DETR Pose, our ball detector, SAM 3, crops | `pipeline/live/sequence.py`, `sides.py`, `finish.py`, `ball.py`, whole | A video or frame-list input (or a request limit well above 20 MB), a way back to the pictures after the maths, a hosted pose model with toes |

**The true one-line version (2026-12-28):** every step of the kick chain is now a Workflow definition; in a full run 12 run hosted and 9 on the same engine on the laptop (those that read the video file, the camera networks and solver with their fallbacks, following the camera and toes), and the orchestration is a script, not one Workflow. See [`../workflows_run/`](../workflows_run/README.md). `e2e/` is the earlier runner; for the local engine and a proposed three-Workflow split, see `../workflows_local/README.md`.

## The saved Workflows

In the private `3d-sports` workspace: `kick3d-pick`, `kick3d-contact`, `kick3d-picture`, `kick3d-body`, `kick3d-views-to-body`. The service sent back the same definition for the three that were compared. They were run inline, from the same JSON, not by their saved name, and nobody has opened them in the app yet.

No key is in any definition. `rf_key:account` in the Gemini steps is not a key: it says "use Roboflow's own", paid from the workspace's credits.

## Running

    python3 -B pipeline/workflows_hosted/build.py                                    # writes the five JSON files
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/run_clip.py ronaldo
    ... compare_picture.py | compare_shots.py | compare_body.py  [table]    # the measurements below; `table` only prints
    KICK3D_KEYHELPER=http://127.0.0.1:8796 python3 -B pipeline/workflows_hosted/save.py NAME      # creates one in the workspace

`run_clip.py` reads the exact contact frame, the kicker's box and the cameras from the live chain's stored run. It does not work them out.
The definitions carry copies of the live chain's code and prompts; `build.py` takes them from the live files and stops if a copied number has changed.

## Joints and ball: `kick3d-picture`

All 53 stored contact pictures, the same picture and box to both sides. Local is the live chain with `--pose ours`. "Apart" is the middle over the 12 body joints, then over the pictures.

| Clip | pictures | same person as local | same quarter turn | joints apart | ball within 15 cm of the live ball step | ball by detector, SAM 3, none | hosted s (range) | local s, joints only |
|---|---|---|---|---|---|---|---|---|
| Lamine Yamal | 10 | 10 | 10 | 1.6 px, 0.6% of height | 3 of 3 | 6, 4, 0 | 2.7 (2.1 to 5.0) | 1.0 |
| Pulisic | 4 | 4 | 3 | 5.0 px, 1.1% | 3 of 3 | 4, 0, 0 | 3.8 (2.6 to 4.9) | 2.2 |
| Ronaldo | 6 | 6 | 4 | 2.5 px, 0.4% | 5 of 5 | 6, 0, 0 | 2.4 (2.1 to 3.0) | 1.6 |
| Serie A | 13 | 13 | 12 | 0.8 px, 0.5% | 1 of 3 | 9, 2, 2 | 1.9 (1.5 to 4.2) | 0.8 |
| Bellingham | 9 | 9 | 8 | 1.1 px, 0.4% | 2 of 4 | 3, 4, 2 | 2.6 (2.3 to 5.6) | 1.3 |
| De Bruyne | 6 | 6 | 6 | 1.0 px, 0.7% | 3 of 4 | 4, 2, 0 | 2.1 (1.5 to 4.3) | 1.2 |
| Vinícius | 5 | 5 | 5 | 0.9 px, 0.6% | no live ball to compare | 4, 1, 0 | 2.7 (1.5 to 4.2) | 1.0 |

- "Same person" is not "right person". Looking at all 53, both sides follow a defender or a mix of two men in 4: Ronaldo 0, Serie A 10, Bellingham 8, De Bruyne 8. The box or the rule does that, not the hosting.
- What hosting changes: crops are resized by the stock block (a different filter from the live chain's) and clipped at the picture's edge, where the live chain pads with black. The same request sent five times gave the same joints and ball on four clips.
- The ball crop is centred between the ankles, because one picture does not say which foot kicks. The live chain uses the 3D foot.

### Where the two disagree, judged by eye

A different quarter turn won in 5 views (an earlier message said 6, which was a miscount):

| View | Who is right |
|---|---|
| Pulisic 11 | Local. The hosted arms and trunk are crossed; the kicking leg is the same |
| Ronaldo 0 | Neither: both put the trunk on the defender in front. Local names the kicking leg right, hosted wrong |
| Ronaldo 4 | Cannot tell. Same limbs, a few pixels apart |
| Serie A 10 | Neither: both are on the defender who hides him |
| Bellingham 8 | Neither: both are on a team-mate in front |

The ball was more than 15 cm from the live ball step, or not found, in 5 of 22 views:

| View | Who is right |
|---|---|
| Serie A 2 | Hosted. The live one is between ball and boot |
| Serie A 3 | Neither. Both are at the boot; the ball looks like the streak below it |
| Bellingham 3 | Live, as far as can be seen. Hosted found nothing |
| Bellingham 7 | Hosted is wrong (another player's boot). The live one is on a blur that may be the ball |
| De Bruyne 4 | Cannot tell. Ball and boot are one blur |

## Picking the shots: `kick3d-pick`

One request a clip. The same model as the live chain (Gemini 4 Argon), prompts and rule. **The same shots were picked on all seven clips**, 64 of 94, and no kick with a known contact frame was missed (four clips have those).

| Clip | shots | picked, live and hosted | seconds |
|---|---|---|---|
| Lamine Yamal | 15 | 10 | 38 |
| Pulisic | 14 | 6 | 33 |
| Ronaldo | 14 | 8 | 32 |
| Serie A | 16 | 13 | 34 |
| Bellingham | 13 | 11 | 27 |
| De Bruyne | 11 | 8 | 37 |
| Vinícius | 11 | 8 | 30 |

## The contact frame, coarse: `kick3d-contact`

36 frames of a shot on one picture; the model names the tile. A tile is 2 to 27 frames wide. Frames from the known contact:

| Clip | shots | hosted: middle, worst | within one tile | live chain: middle, worst | seconds a shot |
|---|---|---|---|---|---|
| Lamine Yamal | 10 | 8, 70 | 6 | 0, 9 | 9.8 |
| Pulisic | 6 | 7, 43 | 4 | 0, 2 (4 shots; it gave no frame on 2) | 12.3 |
| Ronaldo | 6 | 5, 18 | 4 | 0, 2 (5 shots; none on 1) | 8.7 |
| Serie A | 13 | 15, 171 | 2 | 1, 70 | 7.5 |

No independent contact frames for the other three. From the live chain's own frame (middle, worst): Bellingham 6, 37 (9 shots); De Bruyne 2, 10 (6); Vinícius 9, 35 (5).

- Over the four: within one tile on 16 of 35, too late on 18, too early on 1. It is a starting point for the exact step, not an answer.
- The seconds were measured with a second model in the same request. Without it, 4 to 8 s.
- **Roboflow's decision block** (GPT-6 Luna, one yes or no a tile) was tried beside it: within one tile in 6 of 34. It was left out. One picture a question gives it no earlier frame to compare with; the live chain sends its decision model all frames together. Whether that is the reason was not tested.

## 3D body: `kick3d-body` and `kick3d-views-to-body`

The block is `pipeline/live/body3d.py` itself. Given the same joints and cameras it returns **the same answer, digit for digit, on all seven clips**. No toes: our RF-DETR Pose has 17 joints and the live chain's toe model is not in the Workflow.

"Pictures to body" sends all contact pictures, boxes and cameras in one request. Compared with the live chain's joints and solver on the same pictures:

| Clip | views | local | hosted, pictures to body | joints apart, cm (middle, worst) | seconds |
|---|---|---|---|---|---|
| Lamine Yamal | 5 | good | good | 1.5, 8.8 | 12.1 |
| Pulisic | 3 | refused | rough | - | 11.1 |
| Ronaldo | 5 | good | good | 1.0, 2.7 | 13.4 |
| Serie A | 6 | rough | rough | 3.5, 9.7 | 10.0 |
| Bellingham | 4 | rough | rough | 2.0, 23.4 | 13.3 |
| De Bruyne | 4 | rough | rough | 2.5, 12.6 | 8.6 |
| Vinícius | 1 | refused, one view | refused, one view | - | 7.0 |

Pulisic: the local body has a 5.4 m shin. The hosted one is 9 cm (middle) from the hand-marked body, worst 45 cm (right wrist, which it marks doubtful). That is luck with small differences in one view, not a better method.
These are with our RF-DETR joints. The live chain's default is ViTPose, so its page shows other bodies.

## All of it in a row: `run_clip.py`

Cuts Workflow in front, then pick, coarse contact, and pictures to body. The exact contact frame, box and cameras come from the stored live run. The coarse frames are worked out but the body does not use them.

| Clip | shots found as live | picked, live | every stored view in a picked shot | body | seconds: cuts, sheets, pick, contact, body | total |
|---|---|---|---|---|---|---|
| Lamine Yamal | same 15 | 10, 10 | yes, 5 | good | 74, 11, 29, 15, 7 | 137 |
| Pulisic | 14, three changes 1 to 4 frames off | 6, 6 | yes, 3 | rough | 68, 8, 32, 13, 13 | 133 |
| Ronaldo | 12 of 14, last two changes not found | 8, 8 | yes, 5 | good | 40, 9, 32, 55, 14 | 149 |
| Serie A | same 16 | 13, 13 | yes, 6 | rough | 76, 23, 31, 20, 15 | 165 |
| Bellingham | same 13 | 11, 11 | yes, 4 | rough | 59, 15, 30, 22, 9 | 134 |
| De Bruyne | same 11 | 8, 8 | yes, 4 | rough | 13, 6, 30, 13, 5 | 68 |
| Vinícius | 11, two changes 1 frame off | 7, 8 | yes, 1 | refused, one view | 46, 15, 28, 12, 2 | 104 |

The totals leave out the exact contact step and the cameras. "Cuts" includes reading the video on the laptop. On Vinícius this second hosted pick left out a shot that the first one kept, so the picks can change from run to run.

## Camera: what stops it

Measured hosted on 2026-12-24 (`camera/README.md`):

- **The solver runs hosted.** On stored keypoints for ten Ronaldo and Pulisic contact frames: the same accept or refuse as the laptop on all ten (6 accepted), the camera 0.0 px away when the picture goes in as text and 0.05 to 0.36 px as a normal image input. 18 to 29 s an accepted view on one core against 6 to 9 s on the laptop; 5 to 8.5 s on many cores (2026-12-27). Only the learned solve was tried, not the classical fallback, `elsewhere.py` or `ptz_track.py`.
- **The two PnLCalib networks:** the sandbox has torch 2.14 (CPU, no GPU) and their public code ran there with random weights, 5 to 7 s a picture for both. The weights, 2 files of 265 MB, are too large for a request (19.5 MB works, 21.5 MB does not). A block could fetch them from PnLCalib's public release when it starts; not tried.
- **Uploading the weights to Roboflow:** no supported way found; the upload page lists Roboflow's own model types only.
- **A request is cut off at 125 s** (HTTP 524), not the 700 s in the engine's source. One request a view.
- **A pitch model trained on Roboflow:** we have 28 frames with an accepted camera (905 with the frames followed, mostly near copies); PnLCalib was trained on 22,816. The two public hosted ones tested earlier (`experiments/camera/autocam_rf/summary.md`) are 46 to 376 px off, against about 5 px.

## Custom blocks: things to know

- A picture that reaches custom Python hosted is re-encoded as JPEG. Only `kick3d-pick` does that (the whole-video picture).
- Two hosted requests failed inside Roboflow's Python sandbox and worked when sent again. The runner repeats those once.
- The stock rotate block turns the other way from its description (positive is counter-clockwise). `blocks/picture.py` follows what it does.
