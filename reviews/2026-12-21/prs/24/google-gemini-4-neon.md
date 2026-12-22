### 1. Verdict
**Request changes.**

### 2. Bugs or wrong results
- **Odd-frame mismatch & unchecked axis cap** (`v2/app.js` `pulisic`, `v2/index.html`, `v2/test.mjs`): `dist` plots all 61 frames (`−30..+30`), linearly interpolating `D.auto` against per-frame `D.hand` on odd frames, while `#numbers` lists even frames (`D.auto.t`) only, contradicting `#chart`’s `aria-label`. `test.mjs` checks `Math.max(...d) < 20` on even frames only, so odd frames can clip above `TOP = 20` undetected.
- **Red-foot warning vs. shading** (`v2/motion.js` `footWrong`, `v2/app.js` `layout`/`draw`): `footWrong(t)` triggers on `(−6, 0)`, while `band-wrong` and chart `<rect>` shade `[−5, −1]` and the note says “−5 to −1.” Under continuous playback or `range.step = 'any'`, the foot turns red on `(−6, −5)` and `(−1, 0)` outside the shaded band.
- **Unvalidated Ronaldo `ball`/`n_shots`** (`v2/import_ronaldo.py` `convert`/`main`, `v2/viewer.js` `addBallPath`, `v2/motion.js` `pointAt`): `main()` checks only `len(ball) == len(t)`; any `null`/non-finite point or `< 2` points throws `TypeError` in `addBallPath`/`pointAt`, breaking `ronaldo()`. `convert()` omits `n_shots` shape checks; `main()` misses `IndexError`/`TypeError`.
- **Blended estimated joints** (`v2/motion.js` `flagsAt`): Nearest-neighbour lookup (`k.a >= 0.5`) hides the pale flag across half of any interval blending seen and estimated joints.
- **Step 8 contradiction** (`v2/index.html` `#how`, `v2/import_ronaldo.py`): Step 8 lists `Run on: Pulisic`, while `import_ronaldo.py` reads `ronaldo/auto/fit/body.json` with neighbour/bone-length fill-in.

### 3. Claims not supported by the method
- **Odd-frame distances** (`v2/app.js` `pulisic`): Comparing interpolated `D.auto` to per-frame `D.hand` mixes model disagreement with linear chord error.
- **Side-swap check** (`v2/build_data.py` `main`): Global mean distance across 31 frames rules out only a global naming swap, not per-frame limb flips.
- **Hardcoded foot error** (`v2/motion.js` `FOOT_WRONG`, `v2/app.js` `draw`): Claiming the foot is wrong at `−4`/`−2` and right at `−6` is hardcoded, not data-driven.
- **Unverifiable `#how` numbers** (`v2/index.html`): Pipeline code and generated JSONs are omitted from the diff, so quoted percentages, pixel errors, and 5 cm median cannot be verified.

### 4. What to change before merging
1. Plot `dist` on `D.auto.t` only—or include odd frames in `#numbers` and `test.mjs` and mark them interpolated.
2. Validate `ball` (increasing `t`, `len >= 2`, finite 3D points) and `n_shots` shape in `v2/import_ronaldo.py`; test `convert()`.
3. Align `band-wrong`, chart `<rect>`, and note text with `footWrong`’s `(−6, 0)` interval (or store flags in `pulisic.json`).
4. In `flagsAt`, OR endpoint flags for `0 < k.a < 1`.
5. Update `#how` Step 8 for Ronaldo (and Step 9 once checked).

cost: $0.3370
tokens: 20375 in, 21871 out