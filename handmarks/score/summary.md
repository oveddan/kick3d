# The first human marks: how good are the feet?

**Verdict: in a typical picture the automatic body's feet are close to where this one person put them (ankle about 3 cm, toe about 7 cm across the picture), but one foot point in six (22 of 129) is more than 10% of his height away, or one in nine (15 of 129) after a naming correction made afterwards; and the two moments we already distrust most, the kicking foot 4 and 2 frames before contact, are not tested by these marks.**

36 pictures of Pulisic's kick, 129 foot points placed blind, 15 "can't tell". Rules and hashes of the marks and predictions were written first (`frozen.json`); they were not changed afterwards. The scoring code itself was not hashed. The naming correction is in the next section.

## Main table (frozen rules)

Median / 90th percentile. % = of his height in the picture, which here means head centre to ankles (128 cm), as in the rest of the project, not his standing height. cm = across the picture only; an error in depth cannot be seen. The toe is the version pushed 15% to the boot tip, because the person marked the boot tip.

| method | ankle median / p90, % | cm | over 10% | toe median / p90, % | cm | over 10% |
|---|---|---|---|---|---|---|
| a. automatic 3D body | 2.6 / 12.5 | 3.3 / 16.0 | 10 of 69 | 5.6 / 15.6 | 7.2 / 20.0 | 12 of 60 |
| b. older v1 body | 2.4 / 8.3 | 3.0 / 10.7 | 6 of 69 | 5.1 / 10.4 | 6.5 / 13.4 | 8 of 60 |
| c. SAM 3D Body, own 2D | 2.4 / 17.6 | 3.1 / 22.5 | 14 of 69 | 4.7 / 17.8 | 6.0 / 22.8 | 15 of 60 |
| d. RF-DETR, better-scored of two | 5.2 / 66.3 | 6.7 / 85.0 | 30 of 69 | no toes |  |  |

## Two pictures where the marker seems to have exchanged left and right

The two worst pictures, **live -12 and side -14**, do not look like errors of the body. The person put "right" on the raised leg and "left" on the planted one. In the same person's marks at -20 (all three angles), -16 (live, front) and -10 (side, front) the planted foot is the right one, and the frames show the same leg staying planted (`figs/side_naming_check.jpg`). The automatic body, v1 and SAM 3D Body lie on the boots, with the names the other way round.

This was found **after** looking, so the table above keeps those pictures as they are. The mark files were not touched. With the names exchanged in those two pictures (`posthoc.py`):

| method | ankle median / p90, % | cm | over 10% | toe median / p90, % | cm | over 10% |
|---|---|---|---|---|---|---|
| a. automatic 3D body | 2.4 / 7.2 | 3.1 / 9.3 | 6 of 69 | 5.0 / 13.7 | 6.4 / 17.5 | 9 of 60 |
| b. older v1 body | 2.3 / 4.8 | 3.0 / 6.2 | 2 of 69 | 4.7 / 8.4 | 6.0 / 10.8 | 5 of 60 |
| c. SAM 3D Body, own 2D | 2.2 / 13.2 | 2.8 / 17.0 | 10 of 69 | 4.5 / 16.7 | 5.8 / 21.4 | 12 of 60 |
| d. RF-DETR, better-scored of two | 9.8 / 66.3 | 12.6 / 85.0 | 34 of 69 | no toes |  |  |

**Side +26** may be a third case: the legs cross and are blurred, and we could not decide. It is left as marked; exchanging it too would leave 4 ankle and 7 toe gross errors for the automatic body. The marker should look at all three again.

## What the numbers say

- **Automatic body against the older v1 body:** no clear difference in the typical error (paired median difference: ankle -0.4% of height, 90% interval -1.1 to 0.2; toe -0.5, -1.9 to 0.4). v1 has fewer large misses: by the frozen rules 6 ankles and 8 toes against 10 and 12, after the correction 2 and 5 against 6 and 9. These are counts from one marker; no interval was computed for the difference.
- **Fitting three cameras together against the model's own 2D:** no clear difference in a typical picture; fewer large misses (counts, no interval on the difference; corrected: ankles 6 against 10, toes 9 against 12). Near contact (6 frames or less) it is 2 of 15 ankles against 4 of 15.
- **RF-DETR as it comes** finds a skeleton on him in all 36 pictures, but only 16 upright and 16 turned score 0.5 or more. Further than 6 frames from contact its median is 2.2%, but 17 of 54 are still more than 10% off. Within 6 frames of contact, 13 of 15 are more than 10% off. In 9 of 36 pictures, exchanging its two ankle names cuts its summed error by more than 30%. On live -12 and side -14 its names happen to match the marker's.
- **Pushing the toe 15%** hardly matters: median 5.6% pushed, 5.8% raw. For v1 and SAM's 2D the raw toe is as good or better. These marks neither support nor refute 15%.
- **Worst misses of the automatic body outside those two pictures:** side +2 (left toe 29%, left ankle 15%, right ankle 12%); front +8 (left toe 18%, right toe 14%, right ankle 12%); front +14 (left ankle and toe 14%). v1 is about 5% off or less on all of these.

Figures: `figs/feet.jpg` (4 worst pictures, 4 typical), `figs/error_by_time.jpg`.

## Against the earlier model-made tests

| earlier claim | these marks |
|---|---|
| Automatic body to v1: ankles 5.1 cm (90th 11.3), toes 9.5 (20.1), in 3D (`fit_kick/summary.md`) | **Agree in size.** To the person: ankles 3.3 (16.0), toes 7.2 (20.0); corrected 3.1 (9.3) and 6.4 (17.5). Ours is across the picture only, so it should be somewhat smaller |
| Simulation: ankles 3.7 cm (8.8), toes 4.7 (10.0); scaled up 6.4 (15.1) and 6.8 (14.5), in 3D (`checks/accuracy`) | **Ankle medians agree**; the ankle 90th percentile is higher by the frozen rules (16.0) and near only after the correction (9.3). **Toes are worse** than the plain simulation, and the 90th percentile is above even the scaled one. 2D against 3D, so a rough comparison |
| At +2 the automatic foot is wrong and v1 is right: right ankle 15 cm, toe 29 cm apart (`feetconf`) | **Agree** for the ankle: automatic 15 cm off, v1 2 cm. The left foot is wrong too (20 and 37 cm). The right toe was "can't tell" |
| At +8 the automatic kicking foot is 14-15 cm from v1 | **Agree:** 15 and 18 cm off in the front picture, v1 3-4 cm |
| At contact the automatic foot is fine (6 cm ankle, 10 cm toe) | **Agree:** right ankle 6 cm in live and front, right toe 6 cm in live ("can't tell" in front) |
| At -4 and -2 the kicking foot is badly wrong (ankle 16-25 cm, toe 38-43) | **Not tested.** No picture at -4 was drawn; at -2 there is only the side picture, and both points of the kicking foot are "can't tell" |
| The older by-eye marks, made by an AI model, carry 3-5% of his height of noise (`feetconf`) | **Consistent:** on the 41 points both have, they differ from the person by a median 1.9% (ankle) and 3.4% (toe); corrected 1.7 and 2.9. That difference includes the person's own noise |

So v1's advantage in the +2 and +8 pictures now has support from one person's marks. v1 was fitted to those older AI marks, not to human marks.

## Coverage

- **v1 covers all 36 pictures.** Only 57 of the 129 points are feet it had by-eye marks for around that moment; the other 72 rest on models and smoothing. Both parts have the same typical error (ankle 2.4 and 2.3%).
- **RF-DETR** ran offline from the cached weights on the same crops, enlarged 3 times. Ankles only.
- Nothing asked for was skipped.

## The other joints: ANCHORED, not a test

In 8 pictures the person also checked the other joints **with the automatic body's guess on the screen**. Of 87 placed, **80 (92%) were accepted unchanged and 7 moved**, by 1.2 to 4.9% of his height (1.5 to 6.2 cm): 3 left wrists, 2 left elbows, 2 knees; 4 of the 7 in live at contact. One left wrist was "can't tell". A person tends to accept a guess that looks plausible, so this only says that nothing looked badly wrong. It is not an accuracy.

## The 15 "can't tell" points

No error can be given. Where each method puts them (frame pixels; toes pushed):

| picture | foot point | automatic body | v1 | SAM 2D | RF-DETR |
|---|---|---|---|---|---|
| live -012 | right toe | 502, 639 | 501, 640 | 500, 639 | - |
| live +008 | left ankle | 518, 581 | 518, 578 | 522, 568 | 528, 521 |
| live +008 | left toe | 528, 577 | 512, 583 | 528, 559 | - |
| live +012 | left ankle | 527, 564 | 527, 561 | 522, 563 | 524, 610 |
| live +012 | left toe | 535, 552 | 536, 546 | 533, 553 | - |
| live +018 | left toe | 535, 546 | 534, 536 | 536, 548 | - |
| live +024 | right toe | 498, 555 | 499, 552 | 498, 556 | - |
| live +024 | left toe | 527, 564 | 532, 560 | 524, 568 | - |
| side -020 | left toe | 1016, 555 | 1005, 556 | 1019, 553 | - |
| side -002 | right ankle | 1042, 473 | 1032, 458 | 1033, 459 | 1019, 458 |
| side -002 | right toe | 1049, 458 | 1038, 451 | 1048, 451 | - |
| side +002 | right toe | 1010, 433 | 1027, 414 | 1074, 466 | - |
| front +000 | right toe | 531, 541 | 523, 538 | 527, 557 | - |
| front +004 | right toe | 550, 539 | 547, 528 | 553, 536 | - |
| front +026 | right toe | 376, 616 | 363, 617 | 375, 616 | - |

10 of the 15 lie between 2 frames before contact and 18 after, so the scored points lean towards the easy ones.

## Limits

- **One person, once.** How far the same person would land from their own first marks is unknown. An ankle error of 2-3 px may be mostly marking noise. Needed: the same 36 pictures again, a few days later, in another order, without seeing the first marks; and ideally a second person. The two naming slips show why.
- **One kick, one player, 36 pictures.** The intervals resample these pictures. They say nothing about other kicks. Neighbouring moments are alike, so the intervals are probably too narrow.
- **The order was fixed and known** (`order.json`): angles in turn, moments mixed. The page showed the angle, not the time. The mixed order also removes the neighbouring frames, which may be how left and right got exchanged.
- **Toe definition:** the person marks the boot tip; the models give the big toe. v1's toe was fitted to boot-tip marks, so pushing it goes too far.
- **Only what is visible across the picture.** A foot at the wrong depth can still score well.
- The bodies are not independent of the pictures: SAM 3D Body saw all of them. RF-DETR's settings were fixed before scoring.
- These marks are now used as a test. Do not tune on them.

## Full tables (frozen rules)

Brackets: 90% interval, whole pictures resampled inside each angle.

### Ankles

| method | angle | n | median px | p90 px | median % | p90 % | median cm | p90 cm | over 10% |
|---|---|---|---|---|---|---|---|---|---|
| a. automatic 3D body | all | 69 | 3.1 (2.7-4.0) | 13.6 (7.7-43.2) | 2.6 (2.0-3.3) | 12.5 (5.5-43.9) | 3.3 (2.6-4.3) | 16.0 (7.1-56.3) | 10 (14%, 6-24) |
|  | live | 22 | 3.1 (3.0-4.0) | 5.8 (4.7-53.5) | 3.0 (2.9-4.0) | 5.7 (4.6-53.1) | 3.9 (3.8-5.1) | 7.3 (5.9-68.0) | 2 (9%, 0-26) |
|  | side | 23 | 1.9 (1.7-7.6) | 14.9 (3.6-44.8) | 1.9 (1.8-7.5) | 14.8 (3.6-45.5) | 2.4 (2.3-9.7) | 19.0 (4.7-58.4) | 6 (26%, 8-50) |
|  | front | 24 | 3.9 (2.9-6.4) | 13.2 (7.7-22.1) | 2.2 (1.7-3.5) | 7.2 (4.2-12.2) | 2.8 (2.1-4.5) | 9.3 (5.4-15.6) | 2 (8%, 0-17) |
| b. older v1 body | all | 69 | 2.8 (2.6-3.6) | 9.8 (5.3-42.3) | 2.4 (2.0-2.7) | 8.3 (4.7-42.9) | 3.0 (2.6-3.5) | 10.7 (6.0-55.0) | 6 (9%, 3-17) |
|  | live | 22 | 2.8 (2.0-4.2) | 8.3 (4.2-55.6) | 2.8 (2.0-4.2) | 8.1 (4.1-55.1) | 3.6 (2.6-5.3) | 10.4 (5.3-70.7) | 2 (9%, 0-26) |
|  | side | 23 | 2.5 (1.9-4.1) | 16.7 (4.4-44.2) | 2.5 (1.9-4.1) | 16.4 (4.5-44.9) | 3.2 (2.4-5.3) | 21.1 (5.7-57.6) | 4 (17%, 0-35) |
|  | front | 24 | 3.4 (2.9-4.3) | 8.4 (5.3-10.5) | 1.9 (1.7-2.4) | 4.7 (2.9-5.8) | 2.5 (2.2-3.0) | 6.0 (3.7-7.4) | 0 (0%, 0-0) |
| c. SAM 3D Body, own 2D | all | 69 | 2.5 (2.2-3.9) | 31.9 (15.0-50.4) | 2.4 (2.1-3.1) | 17.6 (10.1-49.9) | 3.1 (2.7-3.9) | 22.5 (13.0-64.0) | 14 (20%, 10-32) |
|  | live | 22 | 2.5 (2.1-3.1) | 17.6 (3.1-53.8) | 2.4 (2.1-3.1) | 17.4 (3.1-53.3) | 3.1 (2.7-3.9) | 22.2 (3.9-68.3) | 4 (18%, 4-36) |
|  | side | 23 | 2.1 (1.7-8.5) | 45.0 (4.5-75.4) | 2.1 (1.7-8.4) | 45.8 (4.5-75.3) | 2.7 (2.2-10.8) | 58.7 (5.8-96.6) | 6 (26%, 8-50) |
|  | front | 24 | 4.1 (2.4-5.9) | 22.0 (9.2-31.7) | 2.3 (1.4-3.2) | 12.1 (5.1-17.4) | 2.9 (1.8-4.2) | 15.6 (6.5-22.4) | 4 (17%, 4-33) |
| d. RF-DETR, better-scored of two | all | 69 | 6.3 (2.6-25.6) | 73.8 (56.6-92.6) | 5.2 (2.1-21.1) | 66.3 (41.2-91.5) | 6.7 (2.7-27.0) | 85.0 (52.8-117.4) | 30 (44%, 31-57) |
|  | live | 22 | 6.4 (1.6-29.9) | 68.2 (29.9-97.6) | 6.3 (1.6-29.2) | 67.1 (29.2-96.1) | 8.1 (2.0-37.5) | 86.0 (37.5-123.2) | 10 (46%, 20-70) |
|  | side | 23 | 4.4 (1.9-34.0) | 58.2 (30.6-94.0) | 4.3 (2.0-34.3) | 58.8 (30.1-93.8) | 5.5 (2.5-43.9) | 75.5 (38.6-120.3) | 9 (39%, 17-62) |
|  | front | 24 | 12.9 (2.9-37.9) | 76.1 (40.7-160.4) | 7.1 (1.6-20.9) | 41.9 (22.3-88.4) | 9.1 (2.1-26.8) | 53.8 (28.6-113.4) | 11 (46%, 25-67) |
| d. RF-DETR, upright | all | 69 | 26.3 (5.0-41.9) | 80.4 (68.3-97.0) | 21.1 (3.4-36.3) | 73.3 (64.7-91.9) | 27.0 (4.3-46.5) | 94.0 (82.9-117.9) | 39 (56%, 44-69) |
|  | live | 22 | 14.0 (1.6-39.1) | 76.6 (57.9-97.6) | 13.8 (1.6-38.2) | 75.0 (56.6-96.1) | 17.7 (2.0-49.0) | 96.2 (72.6-123.2) | 11 (50%, 26-74) |
|  | side | 23 | 44.8 (14.3-59.2) | 71.9 (58.8-94.0) | 44.9 (14.4-58.8) | 71.3 (57.8-93.8) | 57.6 (18.5-75.3) | 91.5 (74.1-120.3) | 17 (74%, 50-92) |
|  | front | 24 | 17.3 (2.9-44.8) | 113.8 (62.1-165.6) | 9.5 (1.6-24.5) | 62.5 (34.2-91.2) | 12.2 (2.1-31.5) | 80.2 (43.9-116.9) | 11 (46%, 25-67) |
| d. RF-DETR, turned 90° | all | 69 | 20.1 (8.5-32.9) | 83.4 (61.8-101.1) | 16.1 (8.1-26.6) | 55.9 (45.2-60.7) | 20.6 (10.4-34.1) | 71.7 (58.0-77.9) | 39 (56%, 47-67) |
|  | live | 22 | 10.0 (5.0-27.5) | 43.9 (26.2-64.8) | 10.0 (4.9-26.9) | 42.9 (26.0-63.8) | 12.8 (6.3-34.4) | 55.0 (33.4-81.8) | 11 (50%, 29-70) |
|  | side | 23 | 3.8 (2.0-25.6) | 48.8 (20.1-57.9) | 3.9 (2.1-25.4) | 48.6 (20.1-58.6) | 5.0 (2.6-32.6) | 62.3 (25.7-75.1) | 8 (35%, 17-57) |
|  | front | 24 | 61.2 (35.4-82.2) | 107.5 (86.3-169.6) | 34.2 (19.8-45.2) | 59.2 (47.0-93.5) | 43.9 (25.4-58.0) | 76.0 (60.3-119.9) | 20 (83%, 71-96) |

### Toes

| method | angle | n | median px | p90 px | median % | p90 % | median cm | p90 cm | over 10% |
|---|---|---|---|---|---|---|---|---|---|
| a. automatic 3D body, pushed toe | all | 60 | 6.7 (5.9-7.4) | 24.8 (12.4-48.9) | 5.6 (4.4-6.6) | 15.6 (9.4-49.6) | 7.2 (5.7-8.4) | 20.0 (12.0-63.6) | 12 (20%, 11-31) |
|  | live | 18 | 7.2 (6.7-8.0) | 13.2 (8.2-63.9) | 7.1 (6.6-7.8) | 13.1 (8.0-63.4) | 9.1 (8.4-10.1) | 16.8 (10.3-81.2) | 4 (22%, 10-39) |
|  | side | 21 | 3.5 (2.8-7.0) | 29.0 (6.9-50.7) | 3.6 (2.9-7.0) | 28.9 (6.8-51.5) | 4.7 (3.6-9.0) | 37.1 (8.7-66.1) | 5 (24%, 5-45) |
|  | front | 21 | 7.3 (6.1-9.4) | 24.8 (10.3-32.5) | 4.0 (3.5-5.6) | 13.7 (5.8-17.9) | 5.1 (4.4-7.2) | 17.5 (7.4-23.0) | 3 (14%, 0-32) |
| a. automatic 3D body, raw toe | all | 60 | 6.7 (6.1-8.2) | 24.9 (12.2-49.0) | 5.8 (4.8-6.5) | 15.5 (9.7-49.8) | 7.4 (6.2-8.4) | 19.9 (12.5-63.8) | 12 (20%, 11-31) |
|  | live | 18 | 6.7 (5.9-8.4) | 11.9 (8.9-63.1) | 6.6 (5.8-8.2) | 11.8 (8.8-62.5) | 8.5 (7.5-10.6) | 15.1 (11.3-80.2) | 4 (22%, 10-39) |
|  | side | 21 | 4.8 (3.3-7.9) | 27.6 (7.9-49.8) | 4.9 (3.3-8.0) | 27.6 (8.0-50.6) | 6.2 (4.2-10.2) | 35.4 (10.2-64.8) | 5 (24%, 5-45) |
|  | front | 21 | 8.4 (6.6-11.9) | 24.6 (12.1-33.5) | 4.9 (3.6-6.5) | 13.5 (6.7-18.4) | 6.3 (4.7-8.4) | 17.4 (8.5-23.6) | 3 (14%, 0-32) |
| b. older v1 body, pushed toe | all | 60 | 5.3 (4.9-6.0) | 15.7 (10.0-49.1) | 5.1 (4.1-5.5) | 10.4 (7.3-49.9) | 6.5 (5.3-7.0) | 13.4 (9.3-64.0) | 8 (13%, 5-23) |
|  | live | 18 | 5.4 (4.7-5.9) | 9.0 (6.5-69.7) | 5.4 (4.6-5.9) | 8.9 (6.4-69.0) | 6.9 (5.9-7.5) | 11.4 (8.2-88.5) | 2 (11%, 0-25) |
|  | side | 21 | 4.8 (3.1-6.0) | 19.8 (6.0-50.8) | 4.7 (3.1-6.2) | 19.4 (6.2-51.6) | 6.0 (3.9-7.9) | 24.9 (7.9-66.2) | 4 (19%, 0-40) |
|  | front | 21 | 7.4 (4.9-10.0) | 15.4 (10.5-28.0) | 4.1 (2.7-5.5) | 8.5 (6.0-15.4) | 5.3 (3.4-7.0) | 10.9 (7.7-19.8) | 2 (10%, 0-20) |
| b. older v1 body, raw toe | all | 60 | 5.9 (4.9-6.4) | 14.2 (8.2-48.7) | 4.4 (4.0-5.0) | 10.3 (7.1-49.5) | 5.6 (5.1-6.4) | 13.2 (9.1-63.4) | 6 (10%, 3-18) |
|  | live | 18 | 5.1 (4.0-6.4) | 8.3 (6.5-68.6) | 5.0 (4.0-6.3) | 8.2 (6.5-68.0) | 6.5 (5.1-8.1) | 10.5 (8.3-87.2) | 1 (6%, 0-18) |
|  | side | 21 | 4.8 (3.2-6.2) | 20.1 (6.2-50.1) | 4.8 (3.2-6.4) | 19.8 (6.4-51.0) | 6.2 (4.1-8.2) | 25.3 (8.2-65.3) | 4 (19%, 0-40) |
|  | front | 21 | 7.1 (6.4-8.0) | 13.1 (8.3-25.9) | 4.1 (3.7-4.4) | 7.2 (5.0-14.3) | 5.3 (4.7-5.6) | 9.3 (6.4-18.3) | 1 (5%, 0-14) |
| c. SAM 3D Body, own 2D, pushed toe | all | 60 | 5.3 (4.9-6.0) | 30.8 (15.3-48.8) | 4.7 (3.9-5.5) | 17.8 (13.7-49.6) | 6.0 (5.0-7.0) | 22.8 (17.6-63.6) | 15 (25%, 15-36) |
|  | live | 18 | 5.5 (5.0-11.5) | 24.0 (13.4-63.9) | 5.5 (5.0-11.2) | 23.6 (13.4-63.3) | 7.0 (6.4-14.4) | 30.3 (17.2-81.2) | 7 (39%, 22-56) |
|  | side | 21 | 4.1 (3.6-6.5) | 48.4 (6.0-109.5) | 4.0 (3.6-6.6) | 49.2 (6.0-109.3) | 5.2 (4.7-8.5) | 63.1 (7.7-140.2) | 5 (24%, 5-45) |
|  | front | 21 | 5.4 (4.2-9.0) | 27.6 (9.0-31.9) | 3.1 (2.4-4.9) | 15.2 (4.9-17.6) | 4.0 (3.0-6.2) | 19.5 (6.2-22.6) | 3 (14%, 0-32) |
| c. SAM 3D Body, own 2D, raw toe | all | 60 | 5.5 (4.7-6.9) | 31.5 (15.8-48.8) | 4.6 (4.1-5.5) | 18.5 (12.7-49.6) | 5.9 (5.2-7.0) | 23.7 (16.3-63.6) | 14 (23%, 14-34) |
|  | live | 18 | 6.3 (4.0-11.1) | 24.0 (12.2-62.6) | 6.2 (4.0-10.8) | 23.6 (12.2-62.0) | 8.0 (5.2-13.9) | 30.3 (15.7-79.5) | 6 (33%, 17-53) |
|  | side | 21 | 4.6 (4.2-5.9) | 48.5 (5.8-107.2) | 4.6 (4.3-5.8) | 49.3 (5.8-107.1) | 5.9 (5.5-7.5) | 63.2 (7.4-137.3) | 5 (24%, 5-45) |
|  | front | 21 | 6.1 (5.3-9.9) | 29.8 (9.4-33.1) | 3.4 (3.1-5.5) | 16.4 (5.3-18.2) | 4.3 (4.0-7.0) | 21.0 (6.8-23.4) | 3 (14%, 0-32) |

## Run again

`rf_run.py` (needs the weights), `predict.py`, `freeze.py` (refuses to overwrite), `score.py`, `posthoc.py`. Each file's first lines give its command. Every point is in `points.csv`.
