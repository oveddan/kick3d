# Pick up here (updated 2026-12-18, late evening)

Nothing paid for needs rerunning. No 1Password or OpenRouter is needed for anything below.

**Working:** demo/index.html (article with synced replays) and scene/kick3d.html (full 3D scene). Body from the cross (-117) to +93 (kneeling after the goal), ball from the cross to the net (+95); playback in both pages starts at the cross. Journal sections 12 and 13 say what changed on 2026-12-18. Backups of the previous data: scene/kick.backup-before-cross.json, sequence/kick_report.backup-before-cross.json.

**Cameras (journal 2026-12-18, section 8):** every view frame in ball/cameras.json now has its own paint check (`verdict`, `paint_rms_px`, `n_features`; ball/perframe_cameras.py). Draw or label only good (dataset) / good+weak (demo). The in-goal camera was re-solved (spot 20 px -> 2 px) but his labels there are still 6.4% of his height off, probably his 3D sideways position, so the in-goal angle stays out of the dataset (dataset now 193 pictures: main 37, side 43, far end 68, low 45). Rebuilt dataset/pulisic must replace the Roboflow upload.

**Two views versus three, and hips (journal 2026-12-18, section 10):** with only live and side, depth is about 7 cm off at a typical joint (90th 17-19 cm), across only 2 cm; the reported sd (with its 1.5 safety factor) is honest. Bone, hip and ground priors barely help. A hip prior (17.5 +- 1 cm) is in fit.py behind `--hip-prior` (off by default); its refit is in sequence/out/kick.hips.json (hips 16.3 cm, everything else unchanged). It is NOT in the demo, scene or dataset: v1 is frozen. To adopt it later: copy it to scene/kick.json and run scene/build.py, demo/make_frames.py and dataset/build_pulisic.py (counts stay 37/43/68/45).

**Next, in order**
-1. **In-goal camera re-solved from paint + ball (journal 2026-12-18, section 9):** the in-goal misfit was the camera, not his depth. That camera looks back along the main camera's line (11°), so it cannot pin depth. Player error is now 4.5% (limit 4%), so in-goal stays out of the dataset. All in-goal frames are now 'weak' (paint 2.5 px). Backup: ball/cameras.before-goalball.json. Open questions: hips (check marks are on the outline; the fit's hip joints are 15 cm apart and may be turned too far at -60..-40), and depth before about -90, where no crossing view sees him (far end is out of the picture, low is 9° from side).
0. **Left/right fixed (journal 2026-12-18, section 5):** kick_* = his right leg, trail_* = left, reach_* = his LEFT arm, other_* = right, in every frame. The Roboflow upload `pulisic-kick-tight` has left and right exchanged: replace it with the rebuilt dataset/pulisic (241 images, 185 train / 39 valid) before training. Backups: scene/kick.before-lr.json, sequence/kick_report.before-lr.json, marks/bicycle/*_dense.before-lr.json. Still unsure: arms at -39..-34, hips at -60..-40 (right foot crossed over), kneeling at +75..+93 (sides not settled).
1. Small display fixes: crowded ghosts at First sign, Goal button cut off on phones. The quick step is his RIGHT (kicking) boot stepping back and across behind the left, about -75 to -58 (fastest at -71), 0.5 m; not a named sign.
2. journal/img/21-before-the-jump.jpg predates the leg fixes of 2026-12-18 (the thighs were crossed before -41). Redraw it from scene/kick.json if section 11 is kept as is.
3. Weak stretches, if more accuracy is wanted (each needs marks placed by eye, live and side):
   - +12 to +33: both hands and the far leg while he falls; the low replay is smeared and front is blurred after +30.
   - +51 to +93: only live and side (30 degrees apart), so depth is weak; the arms at +72 to +80 are unsure.
   - -66 to -56: which way the shoulders face during the quick step.
   - -60 to -50: the trailing toe in side (hidden).
   - -117 to -88: only live and side, by-eye marks every 3 frames; the hips are about 9 cm off in held-out checks (hard to place from behind).
4. Then Roboflow Workflows (see PLAN.md).

**Refit command** (what made scene/kick.json): `uv run -q python sequence/fit.py --models argon,sol --early sequence/early/raw --late sequence/late/raw --draws 60 --out X.json --report Xr.json`, then copy "commit" and "takeoff" from the previous kick.json if they move less than their sd, run scene/build.py and demo/make_frames.py.

**Remember:** ball/cameras.json "real_offset" is the clock for every replay frame, because some replays repeat frames.
