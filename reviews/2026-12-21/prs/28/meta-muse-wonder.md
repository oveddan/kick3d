## 1. Verdict
**Request changes.**

## 2. Bugs or wrong results

- **`analyse.py:main` — mislabelled 3D reprojection table.** `tri_to_marks_px` is joined via `.values()` with no view labels or missing-view placeholder, but `summary.md` heads it “(live, side, front)”. Where F lacks live (e.g. −4, −2), the two printed pairs shift left and are read as live/side instead of side/front. The F rows in that table are therefore wrong as presented.
- **`prep.py:main` (F) — crop is not as described, and can be inconsistent.** Code makes a *square* of side `1.5 × max(bbox w,h)`, not “outline’s box + 25% each side”. Worse, `x0,y0` are clamped to 0 without adjusting `s`, while the entry still records `crop=[x0,y0,x0+s,y0+s]`, `sent=[s,s]`; at an image edge the written JPEG is smaller than the recorded crop, so keypoint un-projection for F can be offset.
- **`analyse.py:load` (F) — person pick not what summary states.** It dilates the outline by only 2 px (`dil(mask_of(a), 2)`) and scores the mean of 16 joints inside; a wrong person overlapping the outline can win. It also records only the winner’s score, so `results.json` cannot support “Pulisic is not among the returned people” — no per-person distance to the hand body is saved (raw answers are excluded from the diff, so this is unverifiable here).

## 3. Claims not supported by the method

- **“Mostly no / the model fails on the blurred leg itself.”** One call per picture, A not re-sent alongside B–F, call-to-call noise explicitly unknown. D (29 px) vs A (30 px) median over 9 correlated frames of one kick cannot carry a causal verdict; C’s front median (34→23) points the other way.
- **E as a “no-joints” test.** `prep.py:hpx` derives E’s scale from `ref` — the hand-marked body’s hip depth and standing height. Not joint *positions*, but not independent of the hand fit either; and E’s rules were tuned on these same pictures with the marks drawn on the masks. Front-only gain (−4: 37/67→14/32; −2 barely moves) is three frames, one run.
- **3D numbers are against a hand body fitted to the same marks** used to score 2D, and cropped/scaled around it — circular as ground truth, beyond the fragility already noted at −6.

## 4. Change before merging, in order

1. Fix the reprojection table: emit views in fixed `VIEWS` order with explicit “–” for missing, regenerate `summary.md` tables.
2. Fix F’s crop/clamp bookkeeping or correct its description; save all returned people’s scores/distances to substantiate the F claim.
3. Either run duplicates (at least A and D on the 9 bad pictures) to bound noise, or downgrade the headline to “no effect detected in a single run per picture.”
4. State that B–E scale (`hpx`) is derived from the hand-marked reference.

cost: $0.1231
tokens: 12562 in, 3642 out