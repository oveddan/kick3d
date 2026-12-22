## 1. Verdict

Request changes.

## 2. Bugs or wrong results

- **`v2/overlay.js: show()` / `paint()` — stale frame presented as current.** While the wanted frame is `loading`, the previous image, its skeleton, verdict flag and joints remain, but the scrubber and 3D view have moved on. Only the status line says “Loading…”. During playback this panel can silently lag the 3D view by an arbitrary amount.
- **`v2/overlay.js: picture()` — cache eviction breaks repaint.** Eviction deletes the LRU entry with no protection for `painted`/`want`. `ResizeObserver` then clears the canvas (by setting `canvas.width`) and calls `repaint()`, which does `cache.get(address(painted))` and may find nothing — leaving a blank canvas until the next `show()`. Preloading 24 ahead + 8 behind on every `show()` accelerates eviction of the displayed frame, especially scrubbing backwards.
- **`v2/make_overlay_data.py: pack()` / `v2/motion.js: project()` — principal point silently assumed to be the image centre.** Only focal and `k1` are packed; `project()` hard-codes `size/2`. `pack()` asserts size and absence of `k2` but never asserts the source camera’s principal point *is* (960, 540). If it isn’t, every overlay is shifted and the Python fixture (which uses the real camera) would disagree — but see below, that test usually doesn’t run.
- **`v2/app.js: ronaldo describe()` — “at this moment” stats are from a different moment.** It snaps `t` via `nearest(D.auto.t, t)`, which clamps to the ends outside the sampled range, then reports `shots`/`miss_pct` for that index as if they belonged to the frame under the pointer.
- **Left/right suppression can mislead:** `sideLabels()` in `motion.js` labels the second body only where it is >20 cm from the first, in 3D. Two joints can still project to nearly the same pixel, producing overlapping/duplicated L/R glyphs in `overlay.js`, or an unlabelled joint that looks unclassified rather than suppressed.

I could not verify JS `project()` against `baseline/sam3d/common.py: project()` — that file isn’t in the diff. The fixture test in `test.mjs` only runs `if (existsSync(overlay.json))`, and `overlay.json`/frames aren’t in the repo, so CI gives no projection coverage at all.

## 3. Ways the overlay could mislead a viewer

- Pixel-perfect-looking skeletons on the very views used for fitting (circularity is disclosed in the caption, but the overlay itself carries no per-view “used to fit / held out” marker except in the angle note text, and no reprojection-error number).
- Line width plus JPEG/zoom enlargement (zoom crops to a 3.4 m window and upscales 1280 px sources) can hide errors of several pixels — centimetres at pitch distance.
- `NEAR_MS = 50` still draws a skeleton for a frame up to 50 ms away while the status wording (“exactly this moment” only under 0.5 ms) is easy to miss; the pose shown is `bodyAt(frame time)`, interpolated linearly between fitted moments.
- Weak/failed cameras are flagged, but a passing verdict shows nothing, implying confidence; Ronaldo’s “cameras fail the player check” warning is outside the panel.

## 4. What to change before merging

1. On `loading`, blank the canvas or overlay “frame N shown, loading M” on the image itself; never leave a stale skeleton unlabelled.
2. Pin `painted` and `want` in the cache (skip them during eviction); make `repaint()` re-request the frame if evicted.
3. Assert in `pack()` that the principal point equals the centre (and that distortion is exactly the packed model), or pack the principal point and use it in `project()`.
4. Commit a small synthetic `overlay.json` + fixture (no footage needed) so `test.mjs` actually exercises `project()` against Python in CI.
5. In Ronaldo’s tooltip, state the actual sampled time used (“figures from −0.12 s”) instead of “at this moment”.
6. Draw a per-angle fitted/held-out badge in the panel, not only in prose.

cost: $0.1574
tokens: 14027 in, 5066 out