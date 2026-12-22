## 1. Verdict: Request changes

The main blockers are stale playback, misleading timing and fit statistics, and missing end-to-end validation.

## 2. Bugs or wrong results

- **`v2/overlay.js` — `show()`**: While a requested image loads, the previous image, skeleton, camera warning and hover targets remain visible. The scrubber and 3D body advance independently. The URL guard prevents late callbacks from painting the wrong frame, but displayed footage can lag arbitrarily far beyond the 50 ms tolerance.
- **`v2/overlay.js` — `picture()`**: Cache eviction does not cancel outstanding loads. Rapid seeking can accumulate obsolete requests competing with current frames. Missing images remain cached without retry until eviction.
- **`v2/app.js` — `ronaldo().describe()`**: Statistics come from the nearest fitted moment, not necessarily the interpolated pose being displayed. Moreover, an absent `miss_pct` field is reported as “No picture of it was kept,” although the importer makes that field optional.
- **`v2/make_overlay_data.py` — `cut()`**: `cv2.imwrite()` is inside an assertion. Running Python with `-O` deletes existing frames and skips writing replacements.
- **`v2/motion.js` — `project()` / `make_overlay_data.py` — `pack()`**: The principal point is assumed to be the image centre, neither exported nor validated. Off-centre calibration would produce systematic displacement.

No evident error in rotation, radial distortion, 1920-to-1280 scaling, crop translation, slow-motion rate multiplication, repeat filtering or anatomical L/R selection. Actual calibration, timestamps and footage cannot be verified from the supplied diff. `locate()`, `bodyAt()` and `flagsAt()` implementations are omitted.

## 3. Ways the overlay could mislead

- The 50 ms tolerance permits three 60 fps intervals or nearly four slow-motion intervals. The overlay uses image time; the 3D view uses scrubber time.
- “Exactly this moment” ignores timestamp snapping and rounding.
- Retained-observation median residuals are not independent accuracy measurements or necessarily errors in the displayed angle.
- Thick strokes and overlapping bodies can conceal small discrepancies.

## 4. Before merging, in priority order

1. Blank or visibly mark stale footage; bound outstanding preloads and prioritize current requests.
2. Show signed frame-time offsets; tighten tolerance by shot cadence.
3. Distinguish missing statistics from missing observations; identify the statistics’ sample time.
4. Validate principal points and JPEG dimensions; move image writes outside assertions.
5. Add browser tests covering delayed loads, rapid seeking, angle switches, zoom registration and timing boundaries. The existing projection fixture does not exercise rendering or synchronization.

cost: $0.1640
tokens: 14020 in, 594 out