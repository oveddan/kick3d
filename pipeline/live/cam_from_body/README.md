# A camera from the player's body (test only, 2026-12-24; not part of the chain)

Question: can a shot whose pitch paint gives no camera be calibrated from the 3D body the other views give? **No, not from the body alone.**
The direction is often roughly found; the distance (and the zoom with it) is not readable. Rule fixed beforehand in `settings.json`: 0 of 26 held-out
cameras and 0 of 21 refused shots accepted.

| file | what |
|---|---|
| `settings.json` | method and limits, fixed before any camera was solved |
| `fit.py` | the solver: A one instant, B motion with the background followed, C motion with free pan, tilt, zoom |
| `check_solver.py` | the solver on made-up joints |
| `collect.py` | 2D joints, background and clock per shot (local ViTPose service) |
| `hold.py`, `table.py`, `hold.json` | Test 1: paint cameras held out |
| `refused.py`, `refused.json` | Test 2: refused shots; pictures and `sheet_refused_*.jpg` in `work/` (ignored) |
| `probe.py`, `probe.json` | written after Test 1's scores: is it the search or the evidence? Changes no result |

`fit.py` imports the chain from `work/chain` (`git archive a518e94`) if it is there, because `pipeline/live/` was being edited during the test; else from the repository.
Truth is the paint camera, which has errors of its own.
