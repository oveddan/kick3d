### 1. Verdict
**Request changes.**

### 2. Bugs or wrong results
- **`baseline/sam3d/foot/analyse.py`, `main()`**: The reprojected 3D table header promises `(live, side, front; ankle/toe)`, but `px` iterates over `r["views"]` and prints `tri_to_marks_px.values()` without view labels or `-` placeholders. When a view is excluded (variant F at `-4, -2, +0, +2`), only two pairs are printed, silently shifting columns and hiding which view was dropped. Ordering also depends on `r["views"]` instead of `VIEWS`.
- **`baseline/sam3d/foot/prep.py`, `main()`**: Variant F slices `frame(e["frame"])[y0:y0 + s, x0:x0 + s]` without clamping `x0 + s` / `y0 + s` to frame bounds, yet records `"crop": [x0, y0, x0 + s, y0 + s]` and `"sent": [s, s]`. Near right/bottom borders, the written JPEG is smaller than `s x s` while metadata reports `s x s` (`compare.py` is outside the diff, so downstream impact on `K.to_frame` cannot be verified).
- **`baseline/sam3d/foot/analyse.py`, `load()`**: For F, setting `x["kp"] = ps[b]` leaves `x["hpx"]` (and any other per-person field populated by `T.load_inputs`; `triangulate_n.py` is outside the diff) belonging to the default person pick. Also, if all candidates have zero mask overlap, `argmax` passes an arbitrary wrong player into scoring/triangulation; an error entry in `x` will raise `KeyError`.
- **`baseline/sam3d/foot/prep.py`, `streak()`**: `np.sqrt(w[0])` is not clamped to `>= 0`, which will yield `NaN` and crash `int(round(2 * rr))` on collinear blobs. `np.roll` wraps opposite-border pixels into crops within `R` px of the frame edge.

### 3. Claims not supported by the method
- **Irreproducible mask-omission metrics**: `summary.md` cites exact mark-to-mask distances ("live -6 toe 14 px outside", "front -6..-2 ankle 28-37 px, toe 51-62 px") and asserts D covers the boot in all 9 bad pictures, but no script in the PR computes mark-to-mask distances or coverage.
- **Diluted oracle test**: Pooling all 9 `-6..-2` pictures (`29 vs 30 px`) mixes 4 pictures where A already succeeds (`side -6..-2`, `front -6`) and 2 where the boot was already inside A's mask (`live -4, -2`). Only 3 pictures (`live -6`, `front -4`, `front -2`) test mask-omission failure, and on `front -4` every variant covering the boot cuts error (`C 22/46`, `D 29/56`, `E 14/32` vs `A 37/67`).
- **Unexplained 2-view 3D artifact**: F's `23/42 cm` at `-4` (beating A–D on toe) comes from `live` being dropped after detecting the wrong player; "3D: read with care" omits this.
- **Side-effect masking**: `rest_median_px` ("worst +1 and +5 px" for C, D) is the worst shift in the *13-joint median*, which hides 1–2 joint failures (cf. B: `+3` median vs `+52` left foot). The bottom of `summary.md` is cut off, so C–F's remaining side-effect rows cannot be judged.

### 4. What to change before merging
1. Compute mark-to-mask distances and boot-coverage flags in `analyse.py` (or `prep.py`) and save them to `results.json` so the headline numbers are reproducible.
2. Iterate `VIEWS` in `analyse.py` (`main()`) and print `-` for excluded views; note F's 2-view triangulation at `-4..-2/+0/+2` in `summary.md`.
3. Clamp F's crop to frame bounds in `prep.py` so `crop`/`sent` match the saved JPEG; in `analyse.py` (`load()`), handle error entries, zero-overlap picks, and stale per-person fields in `x`.
4. Report the 3 mask-omission failure pictures separately from the 9-picture median in `summary.md`, and add worst single-joint (not just per-picture median) side effects.
5. Clamp `max(0.0, w[0])` in `prep.py` (`streak()`).

cost: $0.2694
tokens: 14313 in, 17426 out