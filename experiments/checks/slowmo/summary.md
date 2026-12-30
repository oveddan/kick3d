# Are the slow replays lined up in time with the real-time shots?

Ronaldo's overhead kick. Slow shots: side slow (contact 2704) and pitch level (3160). Speed 1 = real time.

**Answer.** Yes: one third fits both slow shots. The body and ball fits over the whole kick put the speed between 0.329 and 0.336, within 1.5 % of 1/3, but those fits share cameras. The checks that use pictures only are looser: about 1 % for side slow (one long interval) and about 4 % for pitch level. 0.30 and 0.36 are clearly worse. No ramp was seen, but only a speed change of more than about 10 % over half a second is ruled out.

| how the speed was measured | side slow | pitch level | uses |
|---|---|---|---|
| events read by eye, cross struck to ball in net (2.4 s) | 0.334 ± 0.004 | not visible | pictures only |
| events, Ronaldo's strike to ball in net (0.8 s) | 0.333 ± 0.012 | 0.336 ± 0.013 | pictures only |
| advert boards fading | board leaves the picture | 0.319 and 0.341 (good to about 0.02) | pictures, camera turn and zoom |
| body fit, speed freed, bad joints rejected | 0.332 ± 0.002 | 0.334 ± 0.003 | cameras, body |
| the same body fit, no joint rejected | 0.330 ± 0.002 | 0.333 ± 0.002 | cameras, body |
| ball flight, speed freed | 0.329 ± 0.001 | 0.334 ± 0.001 | cameras, ball |

What the ± mean (all one sigma):
- **Body**: scatter when each eighth of the slow pictures is left out in turn (8-block jackknife). **Ball**: scatter when a random fifth of the positions is left out, 60 times, scaled to the full set. Neither includes camera errors, which are shared.
- **Events**: my guess at the reading error (about half a picture at each end), carried through. Not a measured repeatability.
- **Boards**: the 7 % error of the method, see below.

The two body rows are two optimisations of the same pictures, about 0.5 % apart. The second is the one behind the misfit curves. Changing the fit (shots left out, smoothness, noise) moves the first row over 0.330-0.334 and 0.332-0.336. Side slow by the ball is 1.3 % below 1/3, more than its own scatter; the pictures-only events do not support a real difference.

*(Picture not included in this copy: figure.)*

*Left: extra misfit, best of 4 to 11 starts at each speed. Right: fall of his centre of mass.*

## A correction to the issue

The 1/3 and the time zeros were not set by eye. They came from a fit of the ball's flight (`pipeline/ronaldo/auto/speed.py`), then the speed was rounded to 1/3. So the ball is not an independent check of the clock. The body, the events and the boards are.

## Pictures first (no fit)

- **No repeated pictures** in either slow shot: the smallest change between neighbours is 0.9 of the local normal.
- **No sign of blending.** I replayed the same pictures as if a 3x camera had been shown at other speeds. 0.25, 0.30 and 0.40 leave a clear regular beat, by repeating, skipping or blending. The real shots show none. 0.36 made by skipping would be hard to see.
- This fits a camera running at three times normal speed with every picture shown once. It does not prove it: a faster camera with pictures skipped evenly looks the same.
- **Lamp flicker** could have given the camera rate directly. None was found, so that is inconclusive.
- **Boards.** The windows, the choice of patches and the start of the fit use the ball's contact frame and an assumed 1/3; the speed itself is free. Trying 0.30, 0.36 or a contact 3 pictures off moves the result by at most 0.001. The fade gives 7 % disagreement between live and high wide, which are both real time. That is the method's own error.

## The six tests

1. **Wrong starts** (one start each; this tests the solver, not the speed). From 0.2, 0.25, 0.4, 0.5 and a mixed 0.2/0.5, all end at 0.332-0.333 (side slow) and 0.334-0.335 (pitch level). The two starts using 0.5 end in a slightly worse fit with the same speeds. Seven variants per shot (shots left out, smoothness, noise) give 0.330-0.334 and 0.332-0.336.
2. **Cost profile, time zero free at each speed.** One start is not enough: different starts at the same speed end up to 81 apart between 0.32 and 0.345, and 181 apart at 0.30. So each speed now has 2 independent starts (5 from 0.30 to 0.36), then two rounds started from the best answers next door, and the best is kept. The second round still gained up to 15 between 0.30 and 0.36, so smaller differences mean nothing.

   | extra misfit at | 0.30 | 0.32 | 1/3 | 0.345 | 0.36 | best speed |
   |---|---|---|---|---|---|---|
   | side slow | 250 | 28 | 5 | 64 | 247 | 0.329 |
   | pitch level | 582 | 95 | 0 | 72 | 362 | 0.334 |
   | side slow, within 24 pictures of contact | 136 | 18 | 2 | 29 | 144 | 0.330 |
   | pitch level, within 24 pictures | 126 | 9 | 0 | 27 | 138 | 0.333 |

   0.30 and 0.36 are clearly worse. 0.32 and 0.345 are worse too, but near contact 0.32 is not safely told from 1/3. An earlier version with one start had side slow near contact best at 0.3255 (2.3 % low) and pitch level at 0.321; both came from poor minima. Separately, a body built from real-time shots alone fits the slow shots best at 0.335 and 0.330.
3. **Gravity.** Real-time shots only (no slow picture, contact frames by eye, clocks freed): **10.1 ± 1.4 m/s²**. Slow shots only, one speed assumed for both, at 1/3: **9.8 ± 0.5**; at 0.30: 12.1; at 0.36: 8.4. The slow shots reach 9.81 at 0.333 (± about 0.009). That is one joint figure for the two shots; it says nothing about each alone. Matching them to the real-time figure instead gives 0.328 (0.308-0.354), which is weak. Note the direction: the measured fall goes as 1 / assumed speed squared.
4. **Ramp.** Freed, the speed half a second from contact differs from the speed at contact by 0.7 ± 4.3 % (side slow) and 1.1 ± 4.9 % (pitch level), leaving out an eighth at a time. The fit's own error (1.9 and 1.5 %) is far too small. So nothing is seen, and at two sigma only a steady ramp above about 10 % is ruled out. A 30 % ramp put in on purpose came back as -31 % and -28 %; the minus is right, because the fit has to undo it. It also moved the fitted speed by 2 %. The ball agrees: -1.6 ± 2.6 % and -0.6 ± 2.5 %. Halves: pitch level 0.335 ± 0.008 before and 0.336 ± 0.006 after; side slow 0.330 ± 0.013 before and 0.317 ± 0.010 after. That last one looked odd, but with an honest error it is 1.6 sigma from 1/3.
5. **Contact frame wrong by 1 or 2.** All 20 cases recovered to within 1.3 ms when the clock may move far enough. With the original 60 ms limit, two pictures in a real-time shot (80 ms) cannot be recovered: the clock stops at 60 ms, 20 ms short, and misfit rises by 240-400. In the slow shots two pictures is only 27 ms, so the limit does not matter.
6. **Ball.** 62 saved positions. After contact only: 0.329 ± 0.003 and 0.335 ± 0.002. Same answer from every start. Whether a picture is before or after the kick is decided by a fixed contact frame, not the fitted one; no picture falls between the two in these fits. Gravity from the ball in real-time shots alone is useless (10.5 ± 4.1, the fit's own error), because it trades off with swerve. Leaving positions out gives only ± 0.4 there and hides that trade-off.

## What it means for the feet

How far his feet move in the real-time pictures if the slow replay is drawn in with the wrong clock. He is 150-180 px tall. Range over live, high wide and behind.

| clock error | within 0.1 s of contact: typical, worst | 0.25-0.45 s away: typical |
|---|---|---|
| speed 0.30 | 1-3 px, 9 px | 13-20 px |
| speed 0.36 | 1-2 px, 6 px | 7-11 px |
| speed 0.345 | under 1 px, 3 px | 3-6 px |
| time zero 5 ms off | 1-2 px, 7 px | 2-3 px |
| time zero one slow picture off (13 ms) | 4-6 px, 17 px | 4-7 px |

Near the strike, time zero matters more than speed. Pitch level's freed clock still sits 5.5 ms from the ball's clock, which is worth a few pixels on the kicking foot.

## Research

- Replay cameras run at 2 to 16 times the normal rate, and a 3x camera delivers three pictures per normal one ([EVS application note](https://evs.com/sites/default/files/2021-11/Application%20Note%20-%20Camera%20format%20and%20frame%20rates.pdf)). At 25 a second that is 75, or one third speed if each is shown once. The operator can replay at "variable speeds", so constant speed is not guaranteed.
- Sony's HDC-3300 is sold as a 3x camera for one-third-speed replay ([Sony](https://pro.sony/en_NO/pdf/hdc-3300r); search summary only, the page refused to open). Which camera filmed this match is unknown.
- Without a fast camera, slow motion needs repeated pictures or made-up ones ([EVS on XtraMotion](https://evs.com/expertise/whitepapers/enhancing-live-replays-ai-powered-special-effects); search summary only).
- Detecting slow motion: older work looks for repeated pictures and ripple in picture-to-picture change ([Springer, 2014](https://link.springer.com/doi/10.1007/s11042-014-2137-5); search summary only), later work compares motion ([Microsoft Research](https://www.microsoft.com/en-us/research/?p=421860)). I found no published method that measures the speed factor itself.
- Lining up without sound: SoccerNet's replay grounding finds when a replayed action happened, not to the exact picture ([paper](https://arxiv.org/abs/2011.13367)). Body-pose methods find a time shift between cameras but not a speed ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8038137)). Solving time and 3D motion together is closest to ours ([paper](https://arxiv.org/abs/2007.12806); search summary only).

## What this cannot show

The fits share the same cameras and poses, so they check timing, not cameras or poses. The body fit also starts from the ball's contact frames, though test 5 shows it recovers when they are wrong. Only the events are free of cameras and poses, and their strike frames were read by eye.

## Not tested

- Live, high wide and behind are assumed to run at real speed.
- Events were read once, by one reader (a model), knowing the expected answer. No second reading.
- Contact events were timed from the ball's strike and the net; his hand touching the ground was not used.
- Speed outside about ±0.5 s of contact in pitch level, beyond the ball reaching the net.
- The other slow shot (low, 2924) and the tight shot.
- Tests 1, 3, 4 and 5 use one start per fit, so their misfits can be off by about as much as in test 2. Their speeds move much less: starts in test 2 change the best speed by at most 0.005.

## Rerun

`fits.py CACHE_DIR` (485 fits, over an hour on an idle 18-core machine), `ball.py`, `boards.py`, `pictures.py`, then `report.py CACHE_DIR`, each with `uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python experiments/checks/slowmo/<name>`. The misfit curves all use one time span (±0.8 s). Of the other fits, the first 17 used that span and the rest a shorter one; the overlap reproduces the stored fit (9.9 m/s², clocks 1.3, -2.6, 0.4, 5.5 ms).
