**Keep ViTPose as the default for now.** The strongest reason is the sustained 3D leg exchange in 3/3 RF-DETR runs. A good contact frame and zero swaps on 25 stills don’t rule it out.

### Ranked by expected gain per day

1. **E — Finish the overhead-kick label audit immediately.** Five minutes targets the most concentrated known source of errors. Don’t attribute the apparent improvement to four corrections until you measure training variability.
2. **F — Prioritize 3D leg tracking.** Score competing leg assignments across the whole window using all views, reprojection error, limb lengths and motion continuity. Anchor anatomical left/right in an unambiguous frame. Test the same fix with both models. Defer covariance; mirror agreement can flag uncertainty but can’t tell you which prediction is right.
3. **G — Start today, in parallel.** It won’t improve predictions directly, but it determines which gains to trust. Run three identical checked-label trainings overnight. Get independent leg annotations and reserve a fresh clip for final evaluation: the seventh has already influenced development.
4. **C — Audit before adding augmentation.** Inspect transformed examples, especially flip permutations and rotation-induced clipping. Fix any naming bug immediately. Then test rotation first, followed by realistic blur and scale, against the checked-label baseline.
5. **A — Request clips today; move this above C if supplied promptly.** Favor new kicks, difficult orientations and varied views. Check suspect ankle positions as well as names. Reserve test footage before labeling for training.
6. **D — Try resolution only**, if ankles occupy few input pixels. Check whether failures are missed detections or bad poses before enlarging either stage. Skip longer training and checkpoint continuation this week.
7. **H — Keep ViTPose toes if required.** Don’t wait for service support. Measure the cost of running both models.
8. **B — Drop.** Adjacent frames add little diversity and repeat teacher errors. Evaluate the pending 159-image run before adding more.

### Missing controls and replacement gate

Cache predictions to isolate tracking failures from inference variation. Then repeat end-to-end with matched crop perturbations. Score **full kicks**, not jitter trials as independent examples; review failures blind to model identity.

I’d switch only if, on fresh ordinary and overhead kicks, RF-DETR with the same tracker as ViTPose shows **no sustained 3D leg exchanges**, matches or beats ViTPose on usable full motions and contact frames, and has no higher rate of ankle errors over 10% of body height. Require results to hold across retrains and include any toe fallback in the comparison. If only one fresh kick arrives, treat a pass as grounds for a shadow trial, not replacement.

cost: $0.0347
tokens: 1182 in, 572 out