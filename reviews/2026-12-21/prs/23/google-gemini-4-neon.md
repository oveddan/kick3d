### 1. Verdict
**Request changes.**

### 2. Bugs or wrong results
- **Frame-rate weight folded into `sigma` (`ronaldo/auto/tri_fit.py`, `Fit.__init__`, `Fit.system`, `Fit.innovations`)**: `s.sig` multiplies noise by `sqrt(1 / RATE)` (`1.73×` for `side_slow` and `pitch_level`; `3.46×` for weak `pitch_level`). Unlike Gaussian least squares, this widens the Cauchy breakdown scale (`c * sig`) and innovation threshold (`REJECT * sig`, plus `S = sig² I + Mi @ H`), suppressing rejections across 123/197 frames and making `side_slow` (`0%`) and `pitch_level` (`1%`) rejection rates artifacts of a looser test.
- **Unanchored clocks without `live` (`ronaldo/auto/tri_fit.py`, `Fit.__init__`, `main`)**: `s.fs` excludes `"live"` by name. When `main()` holds out `live` in `G2`, all four remaining shots are freed with no reference clock (only the `bound` prior), invalidating the `live` row's `4.0%` value.
- **Clock covariance omitted (`ronaldo/auto/tri_fit.py`, `Fit.innovations`)**: `dist()` reads only `Pc[:s.n, :s.n]`, ignoring clock uncertainty and `JV` when `free=True`.
- **Stale L/R labels (`ronaldo/auto/tri_fit.py`, `Fit.run`, `report`)**: `Fit.run()` skips `choose_lr(W)` after the final `solve()`, so `report()` mixes fresh labels from `errors()` with stale `F.U`/`F.flip`.

### 3. Claims not supported by the method
- **"`side_slow`, with nothing rejected" (`summary.md`)**: Unproven until `RATE` is decoupled from `s.sig`.
- **PR headline (`2.6 to 5.1%`, ankles/toes `5 to 14%`)**: Omits per-picture L/R swapping in `errors()`, p90 tails (`9–23%`; `12–59%` ankles/toes), and that leave-one-out only checks consistency with SAM 3D Body's 2D outputs (shared model/camera biases cancel).
- **Ball-to-boot distance (`9 cm` vs `11–18 cm`)**: `9 cm` is inside the `11 cm` ball radius (interpenetration), not clean confirmation.
- **Truncated/missing context**: `summary.md` cuts off mid-Section 5, so Sections 6–7 (20 by-eye marks, rejected joints) cannot be judged. Missing imports (`lib.py`, `speed.py`, `baseline/sam3d/*`) prevent verifying hardcoded `[960., 540.]` in `Cams.proj` and indices `0`, `[8, 9]`.

### 4. What to change before merging
1. Keep `s.sig` as true 2D noise and apply `RATE[shot]` separately to Cauchy cost, `Wt`, and `wt` (leaving `e2` and `S` uninflated); re-run and regenerate outputs.
2. Anchor a present shot (`s.shots[0]`) in `Fit.__init__` when `free=True`.
3. Include clock covariance in `Fit.innovations` for `free=True`, and run `choose_lr(W)` after the final solve in `Fit.run()`.
4. Move hardcoded `VERDICT` prose out of `tri_fit.py` so re-runs cannot emit stale conclusions.
5. State p90 errors and per-picture L/R swapping in the PR description.

cost: $0.4260
tokens: 29494 in, 22499 out