# Triage of the outside reviews, pull requests #19 to #28

125 distinct claims after merging duplicates: 60 confirmed bug, 20 confirmed overclaim, 24 not a problem, 20 judgement call, 1 cannot tell. Two of the confirmed bugs are my own finds, marked "this triage".

- **Neon made no claims.** All ten of its answers are empty, cut off at the token limit.
- **PR texts were not available offline.** Claims quoted only from them are judged from the reviewers' quotes.
- **Key helper:** I found no way past the address list, header stripping, Host check or call cap. Tests ran on a second copy with fake keys and fake services. The live helper got one `GET /status`. I did not test the block on attaching a debugger.

## #19 test set

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 19.1 | `strip` with a range holding no decoded frames: `grid([])` raises IndexError | Astra, Muse | confirmed bug | correctness in an edge case | no | `make_sheets.py` `main()`: skip and name empty ranges before `grid()` |
| 19.2 | `timeline` on an unreadable video crashes at `np.hstack([])` | Muse | confirmed bug | correctness in an edge case | no | `frames()`: raise a clear error if nothing decodes |
| 19.3 | A failed read counts as end of file; `imwrite` result ignored; `info` divides by zero fps | Astra | confirmed bug | correctness in an edge case | no: all 8 videos decode to the labelled frame count | `frames()`: compare decoded with reported count; `save()`: assert `imwrite`; guard fps |
| 19.4 | The labels, totals and exact frame coverage cannot be checked from the diff | Astra, Muse | not a problem | - | no: I checked all 8 files. 40,546 frames, 128 shots, 122 transitions, 6 unsure, every frame covered once, as the README says | optional: add the validator to the repo |
| 19.5 | "An audit of every detector disagreement found no wrong label" (PR text) does not show the labels are right | Astra, Muse | confirmed overclaim | cosmetic | no | PR text: add "33 of 122 labels were looked at; misses shared by labeller and detectors would not show" |
| 19.6 | Labelling is called blind, but one contact frame was changed after comparison | Astra, Muse | not a problem | - | no | none; the README discloses it |
| 19.7 | Contact frames "±6" is optimistic (differences up to 6, one first 7 off) | Muse | judgement call | - | no | view: fine as a working tolerance; the README already warns about unsure ones |
| 19.8 | "No flashes or non-logo wipes seen" is stronger than the sheets allow; short shots can be missed between samples | Astra, Muse | judgement call | - | no | view: say "none seen on the sheets"; the timeline does cover every frame |
| 19.9 | One labeller, 6 unsure transitions, 20 of 29 dissolves from one video | Astra, Muse | judgement call | - | no | view: disclosed; a second labeller on the dissolves would help most |

## #20 benchmark and audit

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 20.1 | "No label is wrong about whether a transition exists" | Astra, Muse | confirmed overclaim | cosmetic | no | `step1/audit/audit.md` line 7: "None of the 33 labels examined (of 122) is wrong ..." |
| 20.2 | "The ranking holds" although the F1-gap interval is -0.005 to +0.105 | Astra, Muse | confirmed overclaim | cosmetic | no | `audit.md` line 9: "TransNetV2 is ahead on these eight videos; the 95% range just includes zero" |
| 20.3 | "All detectors run with their default settings", but TransNetV2 gets a custom rule for transitions of 2 frames or fewer | Astra | confirmed overclaim | cosmetic | no | `run_detectors.py` docstring and `results.md`: name the rule |
| 20.4 | The sting convention forgives every false alarm starting in the sting, and leaves per-video precision and F1 stale | Astra, Muse | confirmed bug | correctness in an edge case | no: only one false alarm there; pooled totals are recomputed | `step1/audit/rescore.py` `rows()`: subtract at most 1 and recompute that video's scores |
| 20.5 | Required labels are matched before optional ones, which can create a false alarm | Astra | confirmed bug | correctness in an edge case | no: reproduced on the reviewer's example, but no labels are that close | `step1/bench/score.py` `score_video()`: match both sets together, required first in weight |
| 20.6 | `make_strips.py` silently skips frames it did not get | Muse | confirmed bug | correctness in an edge case | no | `make_strips.py`: raise, or draw a blank tile |
| 20.7 | `run_detectors.py` treats a failed read as end of file | Astra | confirmed bug | correctness in an edge case | no: counts verified equal for all 8 | `read_frames()`: compare with the label file's frame count |
| 20.8 | `--skip-done` can reuse old predictions | Astra | judgement call | - | no | view: documented as keeping existing files, and predictions are newer than the code. A fingerprint would be better |
| 20.9 | `rescore.py` passes "optional" for the original and audited variants too | Muse | not a problem | - | no | none; those files have no optional labels |
| 20.10 | A prediction at either edge of a long dissolve or sting counts as exact | Muse | judgement call | - | no | view: reasonable for shot lists; say "overlap" where found/missed is defined |
| 20.11 | The audit cannot find transitions missed by everyone; the 15 agreed samples hold no dissolves; threshold sweep fitted on the test set | Muse | not a problem | - | no | none; each is stated in `audit.md` |
| 20.12 | "Every disagreement" covers two of the four detectors | Astra | not a problem | - | no | none; the audit names the two |
| 20.13 | "Cut error 0.00" covers only matched hard cuts | Muse | not a problem | - | no | none; labelled as cuts |

## #21 picking shots

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 21.1 | "81 of 81, 0 false, on eight videos" does not state the shot source, and is not held out | Astra, Muse | confirmed overclaim | affects a reported number | yes: 6 of 8 videos were given hand-labelled cuts (67 shots). End to end it is 14 of 14 on 2 videos | `journal/2026-12-21.md` line 67 and PR text: "67/67 given true cuts, 14/14 end to end; no held-out videos" |
| 21.2 | `evaluate()`/`matches()` allow one candidate to hit several shots and fragments to escape the false count | Astra, Muse | confirmed bug | correctness in an edge case | no: strict one-to-one matching at IoU > 0.5 still gives 81/81, 0 false | `step1/pick/rank.py` `evaluate()`: one-to-one matching |
| 21.3 | Contact errors only cover shots with a guess, and duplicates count twice | Muse | confirmed bug | correctness in an edge case | no in current data | `rank.py` `evaluate()`: print found, with guess, and missing |
| 21.4 | `inclusive_ranges()` guesses the format from one touching pair, then shifts every shot | Muse | confirmed bug | correctness in an edge case | no | `step1/pick/common.py`: explicit flag per source |
| 21.5 | A video with no main-action shots is never scored | Astra | confirmed bug | correctness in an edge case | no: none in the set | `rank.py` `truth_for()`: return an empty list, not None |
| 21.6 | `check_consolidation()` accepts repeated or contradictory clusters; refining uses a narrower rule than ranking | Astra, Muse | confirmed bug | correctness in an edge case | no: no contradictions in the stored answers | `label_shots.py`: reject both; share one `is_main()` |
| 21.7 | Old labels are used after a failed relabel; ranking does not check image or prompt | Astra | confirmed bug | correctness in an edge case | no | `rank.py` `for_shot()`: compare the stored fingerprint |
| 21.8 | The spending cap uses estimates, so it is not hard | Astra | confirmed bug | correctness in an edge case | no | `Client.chat()`: reserve the max-token cost, or call the cap approximate |
| 21.9 | Contact frame is only the nearest of the spread tiles; no error rate is shown | Muse | not a problem | - | no | none; the journal gives 11 to 27 frames and says so |
| 21.10 | The grouping assumes one main action per video | Muse | judgement call | - | no | view: known limit; the journal says grouping by goal is unscored |
| 21.11 | Rehearsal 23/23 uses canned answers | Astra, Muse | judgement call | - | no | view: fine as a plumbing test; call it that |

## #22 key helper

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 22.1 | The rehearsal deletes whatever folder is given as `--work` | Astra | confirmed bug | correctness in an edge case (data loss) | no | `tools/keyhelper/rehearse.py` line 240: refuse a folder that exists, or make a fresh temp folder inside it |
| 22.2 | A cut-off upstream answer is passed on as a success | Astra | confirmed bug | correctness in an edge case | no; reproduced: 11 of 1000 bytes came back as status 200 | `keyhelper.py` `forward()` line 247: if Content-Length is set and differs, answer 502 |
| 22.3 | "It cannot read the keys" is stronger than shown | Astra, Muse | confirmed overclaim | security | no; in my copy a key echoed as hex, reversed, shifted base64, JSON escapes or an HTML entity was not scrubbed. Needs an allowed service to echo the key | `tools/keyhelper/README.md` line 8: "The helper never hands out the keys, and removes them from answers in the usual encodings" |
| 22.4 | "47 of 47" is against fake services only | Astra, Muse | confirmed overclaim | affects a reported number | yes: it is 44 of 47 today, because of 22.5; the README does say the services are fake | PR text: "rehearsed against fake services", and rerun after the WIRING fix |
| 22.5 | `WIRING.md` is stale: the patch is already in `label_shots.py`. Re-applying it removes the wiring, and the rehearsal's "patch applies" check still passes | this triage | confirmed bug | affects a reported number | yes: 47/47 becomes 44/47 | Delete `WIRING.md`, fix README line 42, and rehearse `label_shots.py` as it is (`rehearse.py` lines 468-491) |
| 22.6 | The client gives up at timeout + 30 s while the upstream is still sending | Astra | confirmed bug | correctness in an edge case | no; reproduced. A paid answer can be lost | `keyhelper.py` `forward()`: overall deadline equal to the timeout |
| 22.7 | `available()` is not per service, so a missing key fails instead of falling back to `op` | Muse | confirmed bug | correctness in an edge case | no | `client.py` `available(service)`: read `status()["services"]` |
| 22.8 | `KeyHelperError` escapes `Fal._req`; callers expect `(status, dict)` | Muse | confirmed bug | correctness in an edge case | no; after an accepted submit the cost entry would be lost | `run_sam3d.py` `_req()` line 222: catch it and return 599, as `seg_mask.py` does |
| 22.9 | `a/b-c` and `a-b/c` write the same output file | Astra | confirmed bug | correctness in an edge case | no | `ask_openrouter.py` line 92: stop on duplicate names before sending |
| 22.10 | The rehearsal needs a script outside the repo | Astra | confirmed bug | correctness in an edge case | no | skip that check with a message if the file is missing |
| 22.11 | "One line per forwarded call" is not tested; it only checks for more than 15 lines | Astra | confirmed bug | cosmetic | no | `rehearse.py`: compare log lines with the fake upstream's request count |
| 22.12 | Failed calls use up the cap | Muse | judgement call | - | no | view: keep; it is the safe side and is documented |
| 22.13 | Wiring for `run_body.py` and `seg_all.py` is missing | Muse | not a problem | - | no | none; both go through `run_sam3d.py` and `seg_mask.py`, and the rehearsal passes both |

## #23 Ronaldo fit

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 23.1 | "210 pictures": only 197 were used in the fit | Astra | confirmed overclaim | affects a reported number | yes: 210 becomes 197 used of 210 answered | `fit/summary.md` line 5 and `v2/import_ronaldo.py`: read the used count |
| 23.2 | Leave-one-out picks left/right after seeing the answer; the gain is not given | Astra, Muse | confirmed overclaim | affects a reported number | yes, if fixed labels are reported. Medians: live 3.8 to 4.0, high_wide 3.6 to 4.1, behind 4.3 to 4.4, side_slow 2.6 to 2.7, pitch_level 5.1 to 5.2. Ankles and toes: high_wide 8.7 to 20.1, live 10.6 to 12.3, others under 1 point | `tri_fit.py` `errors()`: also return the unswapped error, print both; "flatters the number a little" is not true for high_wide feet |
| 23.3 | The verdict says the timing idea is "not supported for live", but live is the fixed reference | Astra | confirmed overclaim | cosmetic | no | `tri_fit.py` `VERDICT`: drop live from that list |
| 23.4 | "No hand-marked joints": one hip point per shot chooses the player | Muse | confirmed overclaim | cosmetic | no; the summary itself discloses it | PR title and journal: "no hand-marked joints in the fit; one hip point per shot picks the player" |
| 23.5 | `table()` counts kept joints but takes errors over all, relabelled | Muse | confirmed bug | affects a reported number | slightly: `body.json` error cells, median 2.6 to 2.5; 4% of cells move by more than 1 point | `table()`: use the fit's own labels and kept set (`own()`) |
| 23.6 | Free-clock fits leave the clock terms out of the rejection covariance | Astra | confirmed bug | affects a reported number | possibly, only the freed-clock tables; not measured. The main fit has fixed clocks | `Fit.innovations()`: include the clock columns, then rerun section 3 |
| 23.7 | Clipped times keep a non-zero clock derivative | Astra | confirmed bug | correctness in an edge case | not measured; only at the ends in free-clock runs | `Fit.system()`: zero it where `basis()` clips |
| 23.8 | "Best picture shift" is a median, not the optimum | Astra | confirmed bug | cosmetic | no: optimising changes it by at most 0.01 point | `held_out()`: call it "median picture shift" |
| 23.9 | Missing or unreadable answer files are skipped before counting | Muse | confirmed bug | correctness in an edge case | no: 210 entries, 210 answered | `load()`: count and print them |
| 23.10 | The verdict text is fixed and would survive a changed rerun | Astra | confirmed bug | correctness in an edge case | no | `report()`: print the verdict only if the key numbers match |
| 23.11 | The freed-clock column ignores the fitted clocks (`G2.dt`) | Muse | not a problem | - | no | none; the left-out shot has no fitted clock, so nominal time is right |
| 23.12 | After round 6 a rejected joint can never return | Muse | not a problem | - | no: refitted without the rule, the body differs by 0.0 cm | none |
| 23.13 | Leave-one-out error is not 3D accuracy; free fall and distances are consistency checks | Astra, Muse | not a problem | - | no | none; the summary says so. Keep that wording in the journal |
| 23.14 | Hip width 12.7 cm and short shanks weaken absolute distances | Muse | judgement call | - | no | view: right to flag; the summary lists both. Do not quote metres as measurements |
| 23.15 | pitch_level still wants a shift of about 16 ms | Muse | judgement call | - | no | view: disclosed; more likely that shot's camera (see 26) |

## #24 v2 page

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 24.1 | The red band, chart and note say -5 to -1, but the foot turns red over all of (-6, 0) | Astra, Muse | confirmed bug | cosmetic | no | `v2/app.js` `layout()` and `draw()`: use the limits of `footWrong` |
| 24.2 | Step 8 says only Pulisic was fitted; Ronaldo was too | Muse | confirmed bug | cosmetic | no | `v2/index.html` step 8: "Pulisic, Ronaldo" |
| 24.3 | The 5 cm under Triangulate comes from the fitted body | Astra | confirmed bug | cosmetic | barely: fitted 5.1 cm, triangulated 5.4 cm, both "about 5" | `v2/index.html`: move the sentence to step 8 |
| 24.4 | Step 2 still says "1 of 5 on Pulisic. Being fixed." | this triage | confirmed bug | affects a reported number | yes: the journal now has the redesign's result | `v2/index.html` line 56: update, using the wording of 21.1 |
| 24.5 | `flagsAt()` uses only the nearest moment's flags | Astra | confirmed bug | cosmetic | no | `v2/motion.js` `flagsAt()`: flag if either end is estimated |
| 24.6 | "Whole clip" leaves out ball-only frames +94 and +95 | Astra | confirmed bug | cosmetic | no | `v2/app.js` `pulisic()`: include the ball's times |
| 24.7 | The ball path is checked only for length; `n_shots` shape is not checked | Astra, Muse | confirmed bug | correctness in an edge case | no: current files agree | `v2/import_ronaldo.py`: check finite 3-vectors, time range and shape |
| 24.8 | "seconds" in the time field does not prove that zero is contact | Astra | judgement call | - | no | view: true but low risk; both files come from the same scripts |
| 24.9 | The test fixes the pitch at 105 x 68 | Muse | confirmed bug | correctness in an edge case | no | `v2/test.mjs`: compare with `pitch.json` |
| 24.10 | Interpolation does not keep bone lengths; chart points between moments are blended | Astra, Muse | not a problem | - | no | none; the page says it blends, and its table shows only real moments |
| 24.11 | The left/right check is global and rounds first | Astra | judgement call | - | no | view: enough to catch a full swap; compare unrounded values |
| 24.12 | The page's benchmark numbers have no source in this diff | Astra, Muse | judgement call | - | no | view: add a link per number |

## #25 outline check

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 25.1 | "Within 0.011 px in the worst picture" is the largest median, not the largest error | Astra | confirmed overclaim | affects a reported number | yes: the worst single joint is 0.022 px; harmless | `outline_check.py` `score_picture()`: use `max`, or say "median joint" |
| 25.2 | Ground interval is one block, upright two, yet both are printed as 95% | Astra, Muse | confirmed bug | affects a reported number | yes: intervals such as [+0.071, +0.071] should not be shown | `block_boot()`: return None under 5 blocks and print "too few" |
| 25.3 | "cm outside the outline" is measured from the outline grown by 2 px | Astra, Muse | confirmed overclaim | affects a reported number | yes: 2 px is about 2.5 cm (1.4 to 2.7), larger than most of the bracketed values; paired signs unaffected by the wording | `write_md()`: "cm outside the outline grown by 2 px (about 2.5 cm)" |
| 25.4 | `coverage` allows another 3 px, not disclosed | Astra | confirmed overclaim | cosmetic | no | `write_md()`: say so |
| 25.5 | Forearm overlap is called a lower bound on self-occlusion, but depth order is unknown | Astra | confirmed overclaim | cosmetic | no | `write_md()`: "overlap in the picture"; drop "lower bound" |
| 25.6 | Distance for joints outside the crop is an upper bound | Astra | confirmed bug | correctness in an edge case | no: no joint of any 3D body lies outside its crop | pad the mask before the distance transform |
| 25.7 | The foot verdict is fixed text and could contradict a rerun | Astra | confirmed bug | correctness in an edge case | no | `main()`: assert the quoted values |
| 25.8 | The text says the hip chose the player, the code uses the joint centroid | Muse | not a problem | - | no | none; the hip chose the outline (`seg_mask.py`), the centroid only picks the model's person |
| 25.9 | One pixels-per-metre scale for every joint | Muse | not a problem | - | no: joint depth differs from hip depth by at most 1.3% | none |
| 25.10 | The 0.25 px mesh check is weak for limbs | Muse | judgement call | - | no | view: a projection check only; the 3D-to-2D check is the strong one |
| 25.11 | The arm gain is biased by the mask and mostly from upright frames | Astra, Muse | judgement call | - | no | view: agree; lead with "inconclusive". Clean-mask and airborne rows are already printed |

## #26 camera flow

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 26.1 | "With grass only (painted lines masked out)": tracking windows and the fallback still see paint | Astra | confirmed overclaim | affects a reported number | no real change: I blanked everything but grass and reran. Blended 50-frame medians: Pulisic 0.10 to 0.11, Ronaldo live 0.31 to 0.28, high wide 0.41 to 0.41 px | `flow_camera.py` `Links._pic()`: fill non-grass pixels before tracking, or reword |
| 26.2 | The link cache ignores the lens value used to filter points | Astra | confirmed bug | correctness in an edge case | possibly in the lever and clean tests; not measured | `Links.get()`: put `kd` in the key |
| 26.3 | `reanchor()` gets the forward-only covariance for a blended camera, and can raise KeyError | Astra | confirmed bug | affects a reported number | possibly the row "blended + visible lines"; not measured. No frames were lost, so no KeyError | `test_pitch_level.py` `pitch_level()`: combine both covariances |
| 26.4 | `carry_lever()` can divide by zero when no ground points survive | Astra | confirmed bug | correctness in an edge case | no | check `len(X)` after the filter |
| 26.5 | Lost frames are missing from the table; an all-lost method crashes | Astra, Muse | confirmed bug | correctness in an edge case | no: 0 frames lost in every row | `summary.md`: add "no frames lost"; guard empty lists |
| 26.6 | `Links.H()` does not check for a failed homography | Muse | confirmed bug | correctness in an edge case | no | `H()`: return None |
| 26.7 | Pitch-level cameras are "uncertain by about 5-20 px" | Astra, Muse | confirmed overclaim | cosmetic | no; it is the difference between two solves | `summary.md`: "the two solves differ by 5 px (median) and up to 20 px" |
| 26.8 | Background points are taken above the median grass row | Muse | not a problem | - | no | none; `np.percentile(y, 0.5)` is the 0.5th percentile, i.e. the top of the grass |
| 26.9 | "Longest links first" is not what `carry()` does | Muse | not a problem | - | no | none; for gaps 1 to 100 it uses as many links as `path()`. `path()` is unused and can go |
| 26.10 | `spread_corners()` crashes on an empty frame | Muse | not a problem | - | no | none; it returns an empty array |
| 26.11 | 0.1-0.4 px is agreement with other solves, and gap positions overlap | Astra, Muse | not a problem | - | no | none; both are stated. Say "agreement" in the headline |
| 26.12 | The 0.7 m lever is an inference | Astra, Muse | not a problem | - | no | none; the summary says so |
| 26.13 | Test 3 anchors nothing: no lines were marked | Muse | judgement call | - | no | view: "probably" is fair; the text says no lines were marked |

## #27 pitch tracking

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 27.1 | "Highest at the strike: 5 of 5" uses height over the whole track | Astra | confirmed bug | affects a reported number | no: with height at the strike itself it is still 5 of 5 | `track_pitch.py` `extra()`: interpolate height at t = 0 |
| 27.2 | `ball_gap(...) or 99` treats 0.0 as missing | Astra, Muse | confirmed bug | correctness in an edge case | no: no exact zero | `extra()`: test for None |
| 27.3 | Two tracks sharing one end frame can get the same identity | Astra | confirmed bug | correctness in an edge case | no: none do | `match()`: `>= 0` |
| 27.4 | Frames are read in order without checking the plan has no gaps | Astra, Muse | confirmed bug | correctness in an edge case | no: all five shots are consecutive | `read_shot()`: assert it |
| 27.5 | A ball outside the picture is clipped to the border | Muse | confirmed bug | correctness in an edge case | no: the ball is well inside in all shots | `ball_gap()`: return None |
| 27.6 | `choose()` rounds distances, `robustness()` does not | Astra | confirmed bug | correctness in an edge case | no: the gap is 0.8 m | rank on unrounded values |
| 27.7 | `each_m` keeps one value per identity | Astra | confirmed bug | cosmetic | no: medians use all pairs | key by track pair |
| 27.8 | Old ablations are carried over on a rerun | Astra | confirmed bug | correctness in an edge case | no | store the settings with them, drop on mismatch |
| 27.9 | A timed-out or capped solve is recorded but not refused | Muse | confirmed bug | correctness in an edge case | no: all runs optimal, no cap reached | `track_shot()`: assert, and say it in the summary |
| 27.10 | "The cameras and clocks are much better than this" | Astra, Muse | confirmed overclaim | cosmetic | no; ray miss cannot see depth or some clock errors | `summary.md` line 50: "agree to 0.02-0.15 m across the rays" |
| 27.11 | 203/210 is agreement with a tracker, and its uncertain frames are not separated | Astra, Muse | judgement call | - | would add: 170 of 173 on certain frames; 4 of the 7 misses are on uncertain ones | view: the text says agreement; add the 170/173 |
| 27.12 | The ray does not go through the lowest row at the middle column | Muse | not a problem | - | no | none; the code uses the median column and lowest row, as the header says |
| 27.13 | Outlines at the region edge are not down-weighted | Muse | judgement call | - | no | view: disclosed; an ablation would settle it |
| 27.14 | Cross-shot distances are measured on joins chosen by distance; "wrong player" means another identity | Astra, Muse | judgement call | - | no | view: fair; one sentence in the summary |
| 27.15 | Settings were fixed before the first scoring | Muse | cannot tell | - | no | nothing on disk shows the order |
| 27.16 | Hand-placed inputs remain (regions, ball, strike time) | Muse | not a problem | - | no | none; listed in the summary |

## #28 kicking foot

| # | claim | raised by | class | severity | changes a reported number? | smallest fix |
|---|---|---|---|---|---|---|
| 28.1 | F's medians include four live pictures where Pulisic was not returned | Astra | confirmed bug | affects a reported number | yes: without them, bad frames 36 to 15 px (A on the same pictures 14) and controls 15 to 10 (A 10) | `baseline/sam3d/foot/analyse.py` `main()`: leave out wrong-person pictures and report them as a count |
| 28.2 | The "live, side, front" table shifts when a view is missing | Astra, Muse | confirmed bug | affects a reported number | the numbers are right but in the wrong column: F at -4, -2, 0 and +2 | `analyse.py` `main()`: loop over VIEWS and print "-" |
| 28.3 | "The model fails on the blurred leg itself" | Astra, Muse | confirmed overclaim | cosmetic | no; also in the journal | `foot/summary.md` verdict: "Adding the boot to the mask did not bring the foot onto it, one run per picture; the cause is not isolated" |
| 28.4 | D's pooled median includes boots A already covered | Astra | confirmed overclaim | affects a reported number | no change to the conclusion: on the 4 omitted boots A is 40 px, D 40, C 34, E 28, B 53 | `summary.md`: give the omitted-boot row, not only 29 against 30 |
| 28.5 | F's crop is described as box + 25% each side but is a square of 1.5 x the longer side | Muse | confirmed bug | cosmetic | no | `summary.md`: correct the description |
| 28.6 | F's crop record is wrong at picture edges | Astra, Muse | confirmed bug | correctness in an edge case | no: all 18 crops match their record | `prep.py` `main()`: clamp all four sides |
| 28.7 | A missing or old mask silently changes the variant | Astra | confirmed bug | correctness in an edge case | no sign of it | `send.py` `one()`: require a mask for B-E, forbid it for F |
| 28.8 | The spending cap is only held in memory | Astra | confirmed bug | correctness in an edge case | no | `send.py` `one()`: write the reservation before sending |
| 28.9 | F picks people by overlap and stores too little to back the claim | Muse | not a problem | - | no | none; `results.json` stores every person's share, and the four live pictures are at most 0.19 |
| 28.10 | E's scale comes from the hand-marked body | Muse | not a problem | - | no | none; the summary says his height comes from our body |
| 28.11 | E was tuned on the pictures it is judged on; 3D is compared with a body fitted to the same marks | Astra, Muse | not a problem | - | no | none; both are in the caveats |
| 28.12 | F changes crop and mask together | Astra | judgement call | - | no | view: true; F says little about the mask alone |

## Fix before merging

Most important first. Confirmed items not listed here are edge cases or wording and can follow later.

1. **#22** (22.1) Stop `rehearse.py` deleting an existing `--work` folder.
2. **#22** (22.2) Reject cut-off upstream answers.
3. **#22** (22.3) Weaken "It cannot read the keys".
4. **#22** (22.5) Remove the stale `WIRING.md` and rehearse again; now 44 of 47.
5. **#21** (21.1) Restate 81/81 as 67/67 given true cuts and 14/14 end to end.
6. **#28** (28.1) Take wrong-person pictures out of F's medians.
7. **#28** (28.2) Label the views in the reprojection table.
8. **#28** (28.3) Drop the causal claim about the blurred leg, here and in the journal.
9. **#23** (23.2) Report leave-one-out error with fixed left/right; high_wide feet go from 8.7 to 20.1%.
10. **#23** (23.1) Say 197 pictures used, not 210.
11. **#23** (23.6) Fix the free-clock covariance and rerun section 3.
12. **#25** (25.2) Remove intervals built on one or two blocks.
13. **#25** (25.3) Say that distances start 2 px outside the outline.
14. **#26** (26.3) Use a proper covariance for the blended camera and rerun that row.
15. **#26** (26.2) Put the lens value in the link cache key and rerun the lever and clean tests.
16. **#26** (26.1) Reword "grass only", or fill non-grass pixels; the numbers hold.
17. **#26** (26.7) Call 5-20 px a difference between solves.
18. **#20** (20.1) Limit "No label is wrong" to the 33 examined.
19. **#20** (20.2) Qualify "The ranking holds".
20. **#22** (22.8) Catch `KeyHelperError` in `Fal._req`.
21. **#22** (22.6) Give the helper an overall deadline.
22. **#22** (22.7) Check availability per service.
23. **#24** (24.4) Update the stale "1 of 5" text.
24. **#24** (24.2) Correct step 8 of the pipeline table.
25. **#23** (23.5) Take `body.json` errors from the kept joints.
26. **#23** (23.3) Drop live from the timing verdict.

## Reviewer quality

| model | claims | confirmed | not a problem | judgement | cannot tell | confirmed, raised alone | not a problem, raised alone |
|---|---|---|---|---|---|---|---|
| Astra | 82 | 63 | 8 | 11 | 0 | 40 | 1 |
| Muse | 78 | 38 | 23 | 16 | 1 | 15 | 16 |
| Neon | 0 | - | - | - | - | - | - |

- **Astra** was the more reliable. It found the most serious bugs: the folder deletion, the cut-off answers and the wrong-person medians. Its misses were mostly points the summaries already disclose.
- **Muse** found real problems too, such as `KeyHelperError` and the stale step 8. It also misread code: the percentile, the link order and the empty-corner case in #26, and the clocks in #23.
- "Not a problem" includes true remarks that the text already discloses, so it is not a count of errors.
- Counts are per merged claim. A claim raised by both counts for both.
