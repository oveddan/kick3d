# Embedding the scene (`kick3d.html?embed=1`)

Works from `file://` too (messages use `postMessage` with target `"*"`; the page checks `event.source === window.parent`, not the origin).

In embed mode the page shows only the 3D view plus a small tag in the bottom-left corner ("Approximate reconstruction", or "Placeholder motion" while the data is `sample`). No panels, text, buttons or keyboard shortcuts. It starts paused at contact, ghosts on, trails on, arrow on, cameras off, labels off, free view, not interactive.

Wait for `kick3d-ready` before sending the first message; anything sent while the page is still loading is dropped.

## Page to scene: `iframe.contentWindow.postMessage({type:"kick3d", ...}, "*")`
Every field is optional; unknown fields and messages from any window other than the parent are ignored.

| field | value | effect |
|---|---|---|
| `pad` | `{left,right,top,bottom}`, shares 0 to 0.7 | part of the panel the page covers with text; he is framed in what is left. Player views always fit his whole movement and refit on resize |
| `instant` | boolean | with `offset`: jump with no easing, for a parent page that drives the clock itself |
| `offset` | number, frames relative to contact (`offsets.first` .. `offsets.last`; may be fractional) | jump there, eased (about 0.45 s). Pauses playback unless the same message has `play: true`. Outside the data range nothing but the pitch is drawn (no ball, no body); `auto` still follows the requested moment |
| `play` | boolean | play / pause. Play from the last frame restarts at the first |
| `rate` | number | playback speed, 1 = real time. Below 1 the scene eases slower around take-off and contact; at 1 or more it does not |
| `view` | `"auto"`, `"free"`, `"live"`, `"side"`, `"front"`, `"low"`, `"overview"`, `"launch"` | eased camera move. `auto` follows the moment the page shows: wide on the cross, in on him before the jump (from the first sign of it), then with the ball to the far post; any drag ends it (send `auto` again to resume). `launch` is a close view of the take-off spot (falls back to `free` without take-off data). A camera name the data lacks is ignored |
| `colour` | `"speed"` or `"legs"` | |
| `ghosts`, `cameras`, `labels`, `trails`, `arrow` | boolean | ghost skeletons (shown only while paused); camera markers; joint names; ball/foot/body trails; upward arrow at take-off |
| `highlight` | joint name or `null` | `head neck reach_sho reach_elb reach_wri other_sho other_elb other_wri kick_hip kick_knee kick_ank kick_toe trail_hip trail_knee trail_ank trail_toe ball` |
| `interactive` | boolean | `false` (default): the iframe ignores pointer input, so page scrolling passes through. `true`: drag to turn, pinch/scroll to zoom |

## Scene to page: `window.parent.postMessage(msg, "*")`
- `{type:"kick3d-ready", offsets:{first, last, contact, takeoff, commit}, sample}` once, when the scene is drawn. `takeoff` is `null` without take-off data. `commit` is the offset of the first visible sign of the jump (never "the moment he decided"), `null` when the data has none; the page then also shows a "First sign" mark on the timeline with a jump button (key `J`). `sample` is true for placeholder data.
- `{type:"kick3d-frame", offset, motion, body}` at most 10 times a second, and once more when things stop moving. `offset` is the moment shown (frames relative to contact, fractional while playing). While `sample` is true, `motion` and `body` are `null` (numbers are not shown). Otherwise:
  - `motion`: `{ joint_or_ball: {speed, speed_sd, accel, accel_sd} }`, m/s and m/s^2, any field may be `null`.
  - `body`: `{speed, speed_sd, up_speed, up_speed_sd, height, height_sd}` (hips), or `null` without body data.
- Nothing is sent and nothing is drawn while the iframe is off-screen (IntersectionObserver); drawing resumes when it scrolls back.

## Notes
- The body is drawn only over its frames (the first to the last frame with any joint) and fades out over the last 3 frames at each end; ghosts, the body dot and the take-off arrow go with it. The ball and its trail run over every frame the ball track covers. `scene/build.py` adds ball-only frames (no joints) where `ball/ball.json` is longer than the body data, and copies its events (`cross`, `strike`, `bounce`, `deflection`, `goal_line`, `net`) to `ball_events`.
- `?embed=1` combines with `?testdata` (numbers shown for sample data, with a TEST DATA tag).
- Camera views use the iframe's size; the broadcast 16:9 frame is kept in view.
