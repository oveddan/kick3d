# Triage of the outside reviews: #30 Ronaldo cameras, #31 accuracy evidence

2026-12-21. Reviewers: Muse = meta-muse-wonder, Astra = openai-gpt-6.3-astra. Every claim was checked against the code and the stored results, not against the reviews. Numbers are median / 90th percentile unless said otherwise.

## #30 Ronaldo cameras (`ronaldo/cam2/`)

| # | claim | raised by | class | changes a reported number? | what was done |
|---|---|---|---|---|---|
| 1 | Tight cameras can never be rated "fail" (`build.py tight_entries`) | both | CONFIRMED BUG | no: 0 frames fail under the new rule (worst 4.9 % of his height) | "fail" added: no paint, nothing to test with, or left-out error above 6 % of his height (the 1 sd that `tri_fit.py` gives a weak picture) |
| 2 | Goal line searched across the goal: removing the middle joined its two halves (`paint.py visible_path`) | Astra | CONFIRMED BUG | yes, slightly: 128 snapped pixels in frames 3206-3211 lay between the posts | masked instead of removed; whole chain re-run |
| 3 | Solver leans the goal frame by 1.1 degrees, paint search and drawings do not | Astra | CONFIRMED BUG | yes, slightly: the search line was up to 9-15 px off at the far end of a post or bar | one `goal_frame()` used by all three; whole chain re-run |
| 4 | An empty left-out set would give NaN and escape the limits (`build.py pitch_entries`) | Astra | CONFIRMED BUG (latent; no NaN was ever written) | no | rated "fail", stored as null; the JSON writer now refuses NaN |
| 5 | The left-out marking had been found with a camera fitted to all markings | both | CONFIRMED OVERCLAIM | new column | `validate.py`: marking removed before any fit or search. Pitch level 2.02 / 6.41 px (old-style test 2.03 / 5.18), tight 8.3 / 24.7 (7.3 / 23.1). Old numbers hold at the median, the tail was too good |
| 6 | "About 1 px" is agreement with the paint used, not accuracy; the stored-camera row favours the new ones | both | CONFIRMED OVERCLAIM | no | said in the summary next to the table |
| 7 | "Makes no difference to the body" was shown only by projecting one body into both cameras, never by fitting with each | Astra (`refit.py`) | CONFIRMED OVERCLAIM | new number | body refitted with and without the offset: joints differ by 0.16 cm (90 % 0.3, largest 1.4), peak foot speeds agree to 0.01 m/s. The claim holds |
| 8 | "Tight shot solved" | Muse | CONFIRMED OVERCLAIM | no | now "provisional", with the error at contact in the headline |
| 9 | The +-1 frame of contact is not derived | Astra | CONFIRMED OVERCLAIM | best frame 1735.9 -> 1735.7 | leave-one-frame-out (1735.6-1735.8), no-cap and free-speed (1735.2) tests added; +-1 is called a judgement |
| 10 | `refit.py` no longer runs with the current `tri_fit.py` | caller | CONFIRMED BUG | table of section 3 | rewritten on `--cams stored|v2 --dest`; reproduces the stored-camera run of `ronaldo/auto/fit_stored_cams` exactly |
| 11 | Contact is fitted against the "old" body | Muse | NOT A PROBLEM | - | `contact_tight.py` reads `ronaldo/auto/fit/body.json`, now fitted with the new pitch-level cameras and without the tight shot, so it is not circular |
| 12 | Capping errors at 30 % flattens the choice of contact frame | Muse | NOT A PROBLEM | no | without the cap: 1735.7 as well |
| 13 | The 75 m in the percent-of-height test is not his real distance | Muse | NOT A PROBLEM | - | his depth in the tight cameras is 75.4-75.9 m in every frame; the error is at most 1.2 % of the percentage. Comment added |
| 14 | `refit.py` mixes indices of two picture lists | Muse | NOT A PROBLEM | - | both lists come from the same `index.json` in the same order, cameras only change verdicts; that code is gone anyway |
| 15 | Frames with fewer than two markings keep a carried camera and are "scored as solved" | Muse | NOT A PROBLEM | - | `final_tight.py` solves them again from tracked background; they are rated weak and the summary lists 1746-1755 as one-marking frames |
| 16 | The lens offset is close to a degeneracy, not a measured lens position | Muse | JUDGEMENT CALL | - | kept: it wins the clean test (2.02 / 6.41 against 2.80 / 8.37), but the 15 by-eye marks do not separate the two (1.5 against 1.7) and the body does not care. The summary calls it a fitted number |
| 17 | Keep the tight shot out of `cameras_v2.json`, or fail the contact frames | Muse | JUDGEMENT CALL | - | kept as weak: the adopted body does not use it, and at 4.6 % it is inside what "weak" allows |
| 18 | Validate on the by-eye marks instead of the snapped paint | both | JUDGEMENT CALL | new number | done as an addition: 1.5 / 4.4 px on 15 marks. Too few and too rough to replace the paint test |
| 19 | Generated files are missing, so the numbers cannot be audited | both | JUDGEMENT CALL | - | the reviewers saw a truncated diff. `cameras_v2.json`, `marks_v2.json` and `validation.json` are not ignored by git; `work/` is, and has to be rebuilt |

## #31 accuracy evidence (`checks/accuracy/`)

| # | claim | raised by | class | changes a reported number? | what was done |
|---|---|---|---|---|---|
| 1 | "Lower bound" is not a bound | both | CONFIRMED OVERCLAIM | renamed | "synthetic recovery error", with the reason why it bounds nothing in either direction |
| 2 | "Best estimate" is an assumed scaling, and "one time in ten" does not follow from it | both | CONFIRMED OVERCLAIM | renamed | "scaled error (rule of thumb)"; frequencies and "honest claim" removed; tail called a pessimistic scenario |
| 3 | Pulisic's extra disagreement does not show a steady camera or 2D offset | Astra | CONFIRMED OVERCLAIM | no | now "something is missing, these tests do not say what" |
| 4 | Boot-to-ball and standing-toe "failures" are not established failures | Muse | CONFIRMED OVERCLAIM | no | called plausibility checks; assumptions listed; effect of a wrong contact time given (-5 / +5 ms: 10.0 / 5.7 cm instead of 6.1). Boot shape and ball error are still not modelled |
| 5 | `[:40]` takes -480..+300 ms, not -460..+320 (`disjoint.py`) | both | CONFIRMED BUG | yes, see below | one shared window `WIN` for every comparison |
| 6 | "The legs lean on the slow side shot" rests on that window | Muse | CONFIRMED OVERCLAIM (for another reason) | yes | the two groups also mixed different numbers of shots; now compared at equal size. It holds: three shots with it 5.7 (23.1) cm at the toes, without it 8.8 (69.3) |
| 7 | "Standard deviation" is an rms about the baseline (`sensitivity.py sds`) | Astra | CONFIRMED BUG | below 0.05 cm | mean over the draws subtracted |
| 8 | Pulisic's clock is shifted the wrong way (`sensitivity.py refit`) | Astra | CONFIRMED BUG | no: +d and -d are always pooled | sign fixed |
| 9 | `first_run` is made by no script; Pulisic's numbers are silently reused from the cache | Muse | CONFIRMED BUG | no: Pulisic recomputed in full, identical | `first_run.json` is now a small file outside the ignored cache; every script computes both clips; reuse only on request (`keep-pulisic`) |
| 10 | Failed splits are loaded from disk anyway (`disjoint.py`) | Astra | CONFIRMED BUG (latent: 0 of 10 failed) | no | kept in memory, failures left out and reported |
| 11 | Failed synthetic fits disappear; "60 runs" is typed in | Astra | CONFIRMED BUG (latent: 0 of 300 failed) | no | failures counted by scenario and printed; the run count is read from the results |
| 12 | The ball-distance "time series" moves the foot but not the ball (`physical.py`) | Astra | CONFIRMED BUG (name) | no | renamed `ronaldo_gap_if_contact_time_is_off_by_ms` and explained |
| 13 | Real and synthetic disagreement use different windows and visibility rules | Muse | NOT A PROBLEM | no | all ten real splits covered exactly -460..+320 ms, as the synthetic ones do, and neither masks by visibility (`groups`, not `both_see_twice`). Both now use `WIN` |
| 14 | Two-against-two splits start at different times | Astra | NOT A PROBLEM | no | each uses four of the five shots, so always live or high wide, which both start at -460 ms |
| 15 | The synthetic truth is itself the fit, so this is not absolute accuracy | both | JUDGEMENT CALL | - | already said in the summary; now also in the one-sentence conclusions |
| 16 | Model the boot and carry the ball's uncertainty through | Muse | JUDGEMENT CALL | - | not done: no boot model exists; the wording no longer needs it |

## Numbers that changed

Pitch level, body frames 3123-3195, px:

| | before | after |
|---|---|---|
| lens offset | 0.494 m (0.35-0.71) | 0.501 m (0.38-0.69) |
| paint used | 0.99 / 1.47 | 0.99 / 1.50 |
| left out, with offset | 2.25 / 5.26 | 2.03 / 5.18 |
| left out, without | 2.63 / 7.61 | 2.63 / 8.14 |
| ratings good / weak / fail | 78 / 19 / 4 | 76 / 20 / 5 |

Tight shot:

| | before | after |
|---|---|---|
| left out, all frames, px | 7.5 / 21.4 | 7.3 / 23.1 |
| left out at contact, % of his height | 3.9 / 5.3 | 4.6 / 5.2 |
| ratings good / weak / fail | 29 / 61 / 0 | 30 / 60 / 0 |
| best contact frame | 1735.9 | 1735.7 |

Body fit, pitch level left out: 5.1 (9.4) -> 2.7 (6.8) became 5.2 (10.2) -> 2.7 (7.5) %. The larger tail comes from `tri_fit.py`, which now fixes left and right beforehand. Free clock +5.5 -> +5.6 ms.

Accuracy, cm:

| | before | after |
|---|---|---|
| Ronaldo synthetic, trunk / toes / all | 3.2 (5.8) / 7.0 (14.3) / 4.2 (9.0) | 3.1 (5.7) / 6.9 (14.1) / 4.1 (8.9) |
| Ronaldo scaled, trunk / toes / all | 3.2 (5.8) / 9.7 (30.1) / 4.2 (15.2) | 3.1 (5.7) / 9.6 (29.6) / 4.1 (15.0) |
| subsets with the slow side shot to the five-shot body, all / toes | 3.3 (13.3) / 7.2 (24.3) | 3.4 (13.6) / 7.5 (27.0) |
| subsets without it, all / toes | 4.3 (31.7) / 12.2 (88.8) | 4.3 (33.7) / 12.8 (88.8) |
| pitch-level camera error fed to the simulation | 2.54 px | 2.23 px |
| Pulisic | - | unchanged |

Most of the small Ronaldo changes come from the rebuilt camera file, not from the fixes in `checks/accuracy/`.

## Open

- `cameras_v2.json` changed. `ronaldo/auto/fit/` (and `fit_six/`, `v2/ronaldo.json`) were made with the earlier file. The body moves by 0.02 cm (median), at most 0.6 cm, so nothing said about it changes, but a re-run of `tri_fit.py` withholds its hand-written verdict, because side_slow's free clock moves from 0.8 to 0.6 ms (limit 0.15).
- The tight cameras miss a left-out marking by 24 px at contact. They stay provisional.
- The clean test is still made with a detector and a lean settled on the same marks.
