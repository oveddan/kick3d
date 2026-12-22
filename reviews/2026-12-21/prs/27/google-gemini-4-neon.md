**1. Verdict**
Request changes.

**2. Bugs or wrong results**
- `track_pitch.py: read_shot`: Seeks once to `es[0]["frame"]` then calls `cap.read()` for each `e` without checking frame contiguity. Any skipped frame in `plan.json` silently misaligns video frames (and kit colours) with masks and cameras.
- `track_pitch.py: read_shot`: If a mask has no pixels in the 15%–55% vertical `band`, `lab[band].mean(0)` produces `NaN`, silently disconnecting that detection from all MILP edges.
- `track_pitch.py: match`: Kit incompatibility is only checked when `a[0] != b[0]` and `pair_gap` is non-`None` (≥4 common timestamps on `GRID`). Non-overlapping tracks of different kits—and same-shot tracks of different kits—can merge transitively. Also, `> 0.0` allows same-shot tracks sharing a boundary timestamp to merge, causing `picks_of` to silently overwrite that frame.
- `track_pitch.py: extra`: `highest_track_at_strike_is_kicker` ranks by `np.percentile(..., 90)` over the whole track, not height at `t = 0` as `summary.md` states. Next line: `ball_gap(...) or 99` maps a `0.0` distance to `99`.
- `track_pitch.py: report`: `nearest_other_player_m` is the median (not minimum) over shot `a`'s tracks only (asymmetric `a -> b`), and `each_m` overwrites if one identity has multiple tracks in a shot.
- `plan.json`, `results.json`, and `speed.json` are excluded from the diff, so frame contiguity and reported tables cannot be verified.

**3. Claims not supported by the method**
- **Strike-time robustness (`±0.12 s`)**: `robustness()` shifts `t0` while keeping `ball` fixed at the true `t = 0` contact position. Real timing error shifts the ball's 3D position by metres; keeping `ball` fixed (plus `ball_gap`'s `±0.045 s` window) overstates robustness.
- **Highest lowest-point at the strike (5/5)**: Tests track-wide 90th-percentile height, not height at the strike.
- **Cross-shot separation**: Reporting median nearest-wrong distance hides minimum (same-kit) near-collisions that drive false merges.
- **Fixed settings / generality**: `kit()` colours (`teal`/`yellow`), HSV limits from `ronaldo/auto/track.py`, and `GRID` (`[-0.48, 0.48]` s) are clip-specific.

**4. What to change before merging**
1. Evaluate `ball` at `t0` in `robustness()` (or remove/qualify the strike-time robustness claim in `summary.md`).
2. Fix `match()` to enforce kit compatibility for all `A × B` pairs (including non-overlapping and same-shot) and forbid shared boundary frames (`>= 0.0`).
3. Guard `read_shot()` against non-contiguous frames and empty `band` masks.
4. Measure height at `t = 0` (or fix `summary.md`), replace `or 99` with a `None` check, and report minimum same-kit wrong-player distances in `report()`.

cost: $0.3171
tokens: 16421 in, 17858 out