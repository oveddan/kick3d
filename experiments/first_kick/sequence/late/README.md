# Late batch (+15 .. +93), prepared, not run

Moments (live clock): +15 to +39 every 3, then +45 to +93 every 6. Each view uses the picture whose `real_offset` (experiments/ball/ball_track/cameras.json) is nearest (`moments.json`; gap at most 0.13 frame, low up to 0.9 after +73).
Coverage by eye (`boxes_sheet2.jpg`): live and side keep him through +93 (lying from about +24, kneeling +69 to +81, standing at +93); front to +39 only (pans away, blurred and half out at the bottom from +45); low to +51 only (follows the ball off to the right; others in white take his place from +57).
Calls: 108 (56 view/frame pairs, no 90-degree variant from +87), about $2.2 at $0.02 a call, cap $3. Run: `uv run -q python experiments/first_kick/sequence/late/mark_late.py all` (after the other marking processes have ended).
Boxes are tracker output (template matching with camera motion removed), looked at on one sheet; correct any in `players_late_manual.json` and rerun `boxes_late.py`.

## What fit.py needs for this stretch
- Read `late/cameras_late.json` (check block has `n_lines`, `ok`, `flag` instead of `per_line_rms`) and `late/players_late.json`; knots at the wanted moments; each observation's time is its `real_offset` (live clock) from `moments.json`, so apply `real_offset - moment` as a per-observation time shift (on top of the per-view offset).
- Ground contact changes: on the ground his back, hips, elbows, hands and head touch it, not only the feet. The ground floor (z >= 0) must apply to back/hip/shoulder surface points too, which the joint-centre floors (hip 0.25 m, knee 0.15 m, neck/head 0.10 m) forbid when he lies down: lying, hip joint height is about 0.1 m, shoulders about 0.1 m. Floors should be relaxed to about 0.05 to 0.12 m for these joints after landing, and the planted-foot rule must not be used after contact.
- Limbs hidden under or behind him will be "cannot_place" or occluded; leave them null or `estimated` through smoothness, never inventing them from the bone priors alone.
- Left/right identity when he rolls: the kick/trail and reach/other labels can swap; `resolve_swaps` (outward from contact, per frame, 3D prediction) already works forward in time, but with 3-frame to 6-frame gaps while he rolls, the extrapolation should be damped and the swap decision should also use bone-length consistency (thigh/shin/upper arm must stay in their ranges).
- Smoothness: second-difference scale of 4-frame spacing in fit.py assumes the kick; after landing use the default. Ball is replaced by experiments/ball/ball_track/ball.json.
