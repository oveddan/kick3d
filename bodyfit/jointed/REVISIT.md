# Left out of the simple jointed body, to revisit (Pulisic)

**Left out on purpose**
- A second 2D detector.
- Any per-angle offset, camera correction or time shift.
- A ball-contact term.
- Body outlines.
- Gravity.
- The model's 3D pose as a prior.
- The model's own joint-limit file.

**Known problems**
- Timing between angles in the run-up.
- Learned weights possibly turning down one angle.
- Foot speed near contact is limited by 33 ms sampling.
- Two hand-marked pictures with suspect left/right (live -12, side -14).
- Toes disagree across angles more than ankles.

**Met while building this**
- Rejections are the control's and are not judged again with the jointed body. At -4 the kicking ankle and toe rest on the side angle alone; at -2 the side ankle is rejected and live and front are kept. An earlier project note says side was the right one at -2.
- The smoothness penalty is on each joint's position, as in the control. It resists a fast swing: in the made-up kick with hidden feet, peak toe speed drops from 17.2 to 12.5 m/s. Smoothing joint turning instead was not tried.
- With one knot per sampled moment the spline adds nothing at the samples; the penalty does all the smoothing.
- 67 ms knots keep more of the hidden peak on the made-up kick, but do worse on the real clip's hidden ankles and cut its peak ankle speed from 13.1 to 9.8 m/s.
- An elbow bending backwards cannot be detected from joint positions. The knee is checked against the hip line, which assumes the knee roughly faces where the hips face.
- The front -4 foot points back toward the body in both fits.
- The solver starts only from the control's fit, so it may settle near it. Other starts were not tried.
- One 67 ms solve of 103 stopped at its step limit.
- To try next, in this order: (1) re-judge rejected observations and relearn noise scales with the jointed body in place; (2) smooth joint turning, or weaken smoothing for the foot, instead of smoothing joint position; (3) try other starting points.
- The foot's direction around the shin is not constrained, so a foot pointing backwards satisfies every limit. Constrain it.
- The main bars ask for a 25% improvement on the control. The gate is not an equivalence test: missing it does not show the two are the same.
