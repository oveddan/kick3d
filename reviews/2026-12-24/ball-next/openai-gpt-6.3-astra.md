## 1. Priorities for the next two days

I would give the ball **half a day, with a hard stop**, and spend the remaining time on camera and pose reliability. Keep segmentation as the production detector.

| Rank | Option | Reason |
|---|---|---|
| 1 | **A — Circle fitting** | Cheap, reversible experiment targeting a plausible systematic error in the actual quantity you care about. |
| 2 | **G — Leave it alone** | The fallback if A produces no convincing improvement; a missing 3D foot already costs you an entire clip. |
| 3 | **E — Geometric and temporal recovery** | Promising, but only attempt simple cross-view search guidance if existing infrastructure makes it trivial. |
| 4 | **B — More real data** | Best longer-term detector investment; collect clips now if convenient, but don't depend on retraining. |
| 5 | **C — Synthetic occlusion** | Targets the right failure mode, but realistic compositing and validation take time. |
| 6 | **D — Temporal tracker** | Potentially valuable, but a new architecture, training problem and integration risk. |
| 7 | **F — Public datasets** | Mostly the wrong image scale, viewpoint and occlusion distribution. |

**Do not implement B–F before the demo**, except the narrow E exception above.

## 2. Is circle fitting sound?

Yes, as a **conditional estimator**, not an unconditional replacement.

- Estimate projected radius from camera geometry and approximate ball depth; allow modest radius variation.
- Robustly fit the circumference, rejecting the boot-facing occlusion boundary and other outliers.
- Motion blur elongates the silhouette; leakage creates false edges; wrong depth biases the centre when only a short arc is visible.
- Require sufficient angular coverage and low residuals. Otherwise retain the centroid.

Cheap validation: replay cached masks through both methods. Compare leave-one-view-out reprojection errors, cross-view disagreement, trajectory residuals and accepted-speed counts. Inspect overlays on the worst changes. Artificially occlude clean masks and measure centre recovery against their original centres.

Agreement isn't accuracy: correlated biases can survive triangulation. Five centimetres is a plausible error scale, not yet a demonstrated bottleneck.

## 3. After the demo

**B first, C second.** Prioritise genuinely different kicks, ball designs, boots, lighting and occlusion patterns. Hand-check contact frames and mine failures.

I'd budget initially for **30–50 diverse clips and 1,000–3,000 checked near-contact crops**, then measure a clip-held-out learning curve. That's a planning estimate, not a guaranteed threshold. Adjacent frames are not independent examples. Repeat training across seeds.

## 4. What's missing?

- **Audit the four rough clips:** identify which acceptance checks actually fail before optimising detection.
- **Check replay synchronisation:** at 25 m/s, just 4 ms means 10 cm displacement.
- Never count flight-path-imputed observations as independent evidence for accepting that same flight.

cost: $0.0329
tokens: 957 in, 632 out