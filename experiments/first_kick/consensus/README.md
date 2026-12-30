# Multi-model joint marks and consensus (bicycle kick, USA #10)

Question: if several different vision models mark the same joints independently, does their consensus give a better
3D pose than the single-agent marks in `experiments/first_kick/marks/bicycle/joints_v3.json`? Negative results are fine. Agreement between
models does not prove anatomical correctness: models can share a bias (for example a hip placed on the shorts edge).

This file was written BEFORE any 3D was computed from the model marks. The rule below is frozen.

## Marking protocol (`mark.py`)
- Models (OpenRouter ids, exact as requested, no substitutions): `google/gemini-4-argon`, `google/gemini-4-neon`,
  `openai/gpt-6.3-astra`, `openai/gpt-6.2-sol`, `anthropic/claude-opus-5.5`.
- Views and crops (x, y, side px of the 1920x1080 frame): live (395,465,240), side (900,395,220), front (400,510,300), low (760,300,600).
  Each crop is upscaled to 1100x1100 (Lanczos). Two variants per model per view: upright (rot 0) and rotated 90 degrees clockwise (rot 90).
- One neutral prompt for every model and view (saved in `prompts/`): anatomical definitions, which leg is kicking, defender may overlap,
  13 joints, `[x, y]` on a 0-1000 grid of the image as shown, status visible / occluded / cannot_place, strict JSON.
  No other model's marks, earlier errors or expected lengths are mentioned.
- Axis convention was checked first on one synthetic image of three known dots (`axis_check.json`): all five models answered [x, y]
  exactly, so no model needs a swap. It was never inferred from the player frames.
- Mapping back: rotated answer (u, v) -> upright grid (x, y) = (v, 1000 - u); then frame px = origin + grid/1000 * side.
- Raw replies are in `raw/*.txt` (reply text and cost), parsed points in `raw/*.json`. Only unparseable replies are retried (at most twice).
  API failures (HTTP 402 in-flight budget etc., logged in `api_errors.log`) are not model failures and are retried without using those retries.
- All requests ran from ONE process that read the API key once and held it in memory only.

## Consensus rule (`combine.py`, function `consensus_point`)
Per view, per joint. Work in crop-grid units (0-1000), because "12 grid units" is the same relative size in every crop.
1. A model's point = mean of its available variants (status visible or occluded, xy present; cannot_place is no vote). One variant is enough.
2. Median M = coordinate-wise median over the models' points. d_i = Euclidean distance of model i to M (grid units).
3. MAD = median of the d_i. Drop model i if d_i > max(3 * MAD, 12 * F) with F = 1.0 for every view (so the floor is 12 grid units:
   live 2.9 px, side 2.6, front 3.6, low 7.2 px in the frame).
4. Require >= 3 remaining models, otherwise the joint is left out for that view. Consensus point = coordinate-wise median of the kept points.
5. Sigma (pixels, per axis, used like the v3 sigma): sigma = max(floor, rms_i(d_i) / sqrt(2) converted to px), floor = 10 grid units
   (live 2.4 px, side 2.2, front 3.0, low 6.0). No sqrt(n) shrinkage, because model errors are probably correlated.
6. Models are never weighted by 3D results.
- Primary consensus: the five models only. Secondary: the same rule with the v3 agent's mark (joints_v3 xy) added as one more voter
  (>= 3 voters kept in total).

## 3D comparison (`combine.py`)
- Cameras `experiments/first_kick/results/bicycle/cameras_v3.json`, views live, side, front, low, `pitchcam.camera.triangulate` through `skeleton.triangulate_all`
  (weighted by sigma, per-view sigma scale from `skeleton.sigma_scale`), no body priors. "Unforced" lengths = this result, never the prior fit.
- Sets compared: current v3 marks, primary, secondary, each model alone (mean of its two variants).
- To compare fairly all sets use the SAME joints (per view, the intersection of what v3, primary, secondary and every model offer) and the SAME sigma rule
  (uniform: the floor sigma of the view for every point). Native sigmas (v3's own, primary's spread-based) are reported separately.
- Metrics: thigh, shin, upper arm, forearm, hip width; leave-one-view-out median error in cm (fit without a view, predict its marks);
  knee angles with 5-95% ranges (pixel noise + camera alternatives, the v3 Monte Carlo without the timing part);
  reprojection residual rms per view. Expected for a 1.78 m adult: thigh 40-46 cm, shin 40-45 cm (for reference only; nothing is tuned to it).
- Shared offsets: per view and joint, offset of every model from v3; flagged if all models point the same way (mean offset > 2 x spread of
  the model offsets and > 4 px).

## Results (written after the run; the rule above was not changed)
Numbers are in `experiments/first_kick/results/bicycle/consensus_comparison.json`; run `uv run -q python experiments/first_kick/consensus/combine.py` to reproduce. Opus 5.5 is a systematic outlier
(live: every point displaced onto the defender, all 13 dropped by the rule; elsewhere shifted ~30 grid units) and is the worst single model.
All five models place the low-view trail hip/knee 36 px away from v3 in opposite directions (hip left, knee right); v3 and the models cannot both be right.
Model agreement does not establish anatomical correctness.
