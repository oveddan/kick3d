1. **Verdict: request changes.**

2. **Bugs or wrong results**

- `ronaldo/cam2/build.py:tight_entries`: tight cameras are never assigned `"fail"` — anything not `"good"` becomes `"weak"`. A frame with ~21 px held-out error near contact can therefore enter `cameras_v2.json` as usable-with-care rather than rejected.
- `ronaldo/cam2/build.py:tight_entries`: the “good” test uses `heldout_pct_of_his_height` via `m / tall`, where `tall = focal * 1.87 / 75`. That hard-coded 75 is not the frame’s actual subject depth/height in pixels, so the 2% threshold is not a real percent-of-height test.
- `ronaldo/cam2/mark_tight.py:__main__`: after the reach loop, `G = collect(...)` is stored even when the preceding solve fell back to `c1` because `len(G) < 2`; frames can thus carry propagated cameras with little/no paint support while later being scored as solved.
- `ronaldo/cam2/refit.py:one`: in the pitch-variant comparison, the second subset filters `h2` (indices into `P2`) using `P[i]["usable"]` from the earlier load. If load order/content changes after `use(variant(v))`, that mixes indices between picture lists.
- `ronaldo/cam2/contact_tight.py:errs`: contact for tight is inferred against `ronaldo/auto/fit/body.json`, i.e. the old body fit, not the new `cameras_v2` fit, and capped errors (`np.minimum(..., .3)`) flatten large misses when choosing `f0`/rate.

3. **Claims not supported by the method**

- “Lines land within about 1 px” for pitch level is largely in-sample: `paint.snap` searches near the current camera prediction, rejects non-smooth/non-grass columns, then the same snapped points are refit. The honest number in the PR is the left-out 2.25/5.26 px, and even that leaves out one marking type, not independent by-eye points.
- The 0.49 m lens offset is not validated by the body (“makes no difference to the body”) and only “helps the line fit a little”; with pivot free along the view direction this is close to a degeneracy, not evidence of a physical lens offset.
- “Tight shot solved” is overstated: around contact it is admittedly ~21 px held-out and all weak, the ball/kicking leg are out of frame, and it is not included in the five-shot body fit in `refit.py`. That is a provisional camera, not a solved shot.
- Because `cameras_v2.json` and `work/*_final.json` are generated/omitted, the stored verdict counts and numeric tables cannot be audited from the diff.

4. **What to change before merging**

1. Keep tight out of `cameras_v2.json`, or mark contact-window frames `fail` until validated against the new body fit / independent eye marks.
2. Validate pitch level against the untouched `EYE` marks, not snapped paint; report fixed vs lever on that basis and drop the lever if it does not beat fixed out-of-sample.
3. Fix the tight verdict/percent-height calculation and the `refit.py` index mix-up.
4. Include the generated JSONs or a reproducible checksum/run log sufficient to verify the claimed numbers.

cost: $0.1698
tokens: 26920 in, 3104 out