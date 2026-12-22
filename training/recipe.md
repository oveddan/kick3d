# Labelling recipe for the footballer keypoint fine-tune (issue #40)

Draft, 2026-12-22. Nothing has been uploaded or trained. Counts come from `inventory.py` (-> `counts.json`,
`exclusions.csv`). Findings and links: `research.md`. Platform gaps: `roboflow_feedback.md`.

**PENDING #39** (are the slow replays timed right?) and **PENDING #37** (independent foot marks) are marked where they bear.

## 1. Joints

16, in this order: head, neck, left/right shoulder, elbow, wrist, hip, knee, ankle, toe. Same list as both fits and the
Ronaldo hand test set. Sides are the player's own. **No heels**: SAM 3D Body returns them, the fit does not include them;
adding them means changing the fit, so not in the first round.

| joint | what the label means |
|---|---|
| head | centre of the head (not the nose) |
| neck | base of the neck between the shoulders |
| shoulder to ankle | joint centre |
| toe | **tip of the boot**, as in the hand marks. The fit's point is the big toe inside the boot, so push it 15 % of the foot further along ankle -> toe, in 3D, before drawing (`inventory.py`, `TOE_PUSH`; the fit is unchanged). 15 % was chosen on the marks of both clips, **including material proposed for testing** (section 7), so it is a choice, not a check |

## 2. How a label is made

1. Take the fitted body (never SAM 3D Body's raw 2D) at the picture's own time: `ronaldo/auto/fit/body.json` and
   `baseline/sam3d/fit_kick/body.json`. Use the default Ronaldo fit, not `ronaldo/feet/`, until #37 says which is better.
2. Draw it through that picture's solved camera (per-picture lens position for pitch_level).
3. Flag: **2** by default; **1** if the point is off his outline and on another player's (Ronaldo only; Pulisic has no other
   outlines saved, and a joint hidden by his own body cannot be told apart); **0 with x=y=0** if left out (section 4).
4. Box: his SAM 3 outline and the labelled joints, padded 15 %. Picture: a tight, detector-like crop around him (pad 25 %,
   small seeded shift and scale, native size), as in `dataset/pulisic/tight`. Wider windows would show other players with no
   label, which teaches the detector they are not people.

Labels inherit the fit's errors: leaving a whole shot out, the body misses that shot by a typical 2-4 % of his height, and
legs by much more. No label here has been checked against truth.

## 3. Blurred and fast feet

A wrong label is worse than a missing one, with the limit in section 5.

- **"The foot" in a streak** = where it was at the middle of the exposure: the centre of the smear, not its leading end.
  We assume a frame's time is its mid-exposure. Unverified; the #37 marks could check it, with the leakage limit in section 7.
- **Correct from a sharper view.** This happens by itself: the label is the 3D body drawn back. It is trusted in a blurred
  real-time picture only if a slow shot keeps that joint within 20 ms. **PENDING #39**; until then these are left out.
- **Leave unlabelled** by the rules in section 4.
- **Fix by eye:** a small queue, used mainly as test labels, marked blind (without seeing the fitted point), mid-streak, twice.
  A foot that cannot be placed stays unlabelled.
- **Synthetic blur (later, PENDING #39):** average 3 neighbouring side_slow or pitch_level frames (at 1/3 speed they cover one
  real frame) and use the middle frame's labels. Only from training clips. It ghosts if the foot moves far between frames,
  and camera shutter is unknown.

## 4. What is left out today, and why

Rules, per picture and joint (thresholds are choices, not validated). Every rule is checked and every one that applies is
recorded, joined by `;` in `exclusions.csv`, so a joint can have several reasons. Feet = ankles and toes.

| reason in `exclusions.csv` | rule |
|---|---|
| `outside_picture` | label falls outside the frame |
| `depth_unobserved` | fewer than 2 other shots/views keep the joint at that moment and this one does not either |
| `fit_overrides_this_view` | foot: the fit rejected the model's point in this picture, so the label rests on other views alone |
| `foot_no_second_shot` | foot: no **other** shot/view keeps the joint at that moment (stricter than the body rule: one view is not enough) |
| `no_outline` | foot: the picture has no outline, so the next rule cannot be checked (none today) |
| `off_outline` | foot: more than 3 % of his height outside his outline and not on another player's |
| `blurred_pending_39` | foot, real-time shot, label crossing more than 3 of his heights per second (about 5.5 m/s), slow-shot support exists |
| `blurred_no_sharp_view` | the same, no slow support (all fast Pulisic feet) |
| `known_wrong_or_no_depth` | added to any other reasons: Pulisic right ankle and toe, 4 and 2 frames before contact, all views: no weighting recovers them (#40, #33). Views agree on a wrong place at -2, so no automatic rule can catch it |
| `test_set_frame` (whole picture) | the 25 Ronaldo frames that are also in `dataset/ronaldo_test` |
| `camera_fail` (whole picture) | 1 Ronaldo picture |

Body joints where the fit overrides the model are **kept** (that correction is the point of the labels): 72 Ronaldo, 31
Pulisic. They are the first thing to spot-check.

The 25 test frames: live 424, 427, 430; high_wide 1172, 1176, 1180; side_slow 2667, 2670, 2673, 2676, 2680, 2684, 2687,
2690, 2694, 2698, 2701, 2704, 2708, 2712, 2716, 2720, 2724; pitch_level 3150, 3160.

**The 25 test frames are inside the label fit.** The Ronaldo fit that makes the training labels is run on every usable
picture, these 25 included; they are dropped only afterwards. The hand test marks are not read by the fit, but SAM 3D
Body's answers on the test frames shape the body drawn into the neighbouring training pictures. So a model trained on these
Ronaldo labels has, indirectly, seen the test frames: its score on them is **not held out** and is likely optimistic. A
held-out score needs another clip, or a refit without those moments and a gap around them (not done).

Trust signals from #33 and their limits: the model's track jerk and "joint outside own outline" rank errors only moderately
(rank correlation about 0.3-0.55), jerk was picked after seeing both clips, and neither catches a mistake the model repeats
over several pictures. So jerk is **not** used to exclude; it can order the eye-check queue.
The two thresholds were also set with both clips in view.

### Counts

| | Pulisic | Ronaldo |
|---|---|---|
| pictures | 93 (31 moments x live, side, front) | 210 (25 live, 25 high_wide, 25 behind, 62 side_slow, 73 pitch_level) |
| dropped whole | 0 | 26 (25 test, 1 camera) |
| usable | 93 | 184 |
| joints labelled / left out | 1226 / 262 | 2714 / 230 |
| feet labelled | 110 of 372 | 508 of 736 |
| by joint: L ankle, R ankle, L toe, R toe | 41, 37, 15, 17 of 93 | 138, 144, 110, 116 of 184 |
| pictures with nothing left out / at most 2 | 1 / 35 | 73 / 156 |

Joints carrying each reason, with in brackets those for which it is the only one. A joint can have several, so the columns
add to more than "left out".

| reason | Pulisic | Ronaldo |
|---|---|---|
| blurred, no sharp view | 210 (129) | 4 (3) |
| blurred, pending #39 | 0 | 96 (57) |
| off outline | 120 (41) | 98 (68) |
| fit overrides this view | 33 (4) | 85 (46) |
| depth unobserved | 8 (0) | 4 (2), of which 2 are not feet |
| foot, no second shot | 4 (0) | 2 (1) |
| no outline | 0 | 0 |
| named known-wrong | 12 (0) | 0 |

| shot | usable pictures | feet labelled |
|---|---|---|
| Pulisic live / side / front | 31 / 31 / 31 | 36 / 49 / 25 of 124 |
| Ronaldo live / high_wide / behind | 22 / 22 / 24 | 21 of 88 / 31 of 88 / 60 of 96 |
| Ronaldo side_slow / pitch_level | 45 / 71 | 163 of 180 / 233 of 284 |

The blur threshold matters most for Pulisic, where no replay is slow. The other Pulisic set (`dataset/pulisic`, 193
pictures from the hand-marked body, five views) is **not** counted or used: different label source.

## 5. The catch with "leave it unlabelled" in RF-DETR

In the open-source rf-detr code, v=0 removes the position penalty but trains the "findable" output toward **no**
(`research.md` section 1). That Roboflow's hosted training does the same is **assumed, not confirmed**; options C and D rest
on that assumption. If it holds, on Pulisic, leaving out most fast feet would teach that fast feet cannot be found. Options:

| option | works where | cost |
|---|---|---|
| A. Patch: a fourth "ignore" value that masks all four losses for that joint | open-source rf-detr, own GPU | a small code change and a test; not available on the platform |
| B. Set `keypoint_findable_loss_coef` and `..visible..` to 0 | open source | no confidence learned for any joint |
| C. Platform as is: use v=0, but keep only pictures with at most 2 joints left out | Roboflow | Pulisic 93 -> 35, Ronaldo 184 -> 156 |
| D. Platform as is: keep every picture | Roboflow | accept low confidence on blurred feet |

**Recommended:** C for the platform run (it is a project output, so it should be on Roboflow), and A as a second run if
credits and time allow. Report how often the fine-tune calls a foot not findable.

## 6. Export for Roboflow (script not written yet)

- COCO keypoints, one category `player`, 16 names as in section 1, the skeleton edges from `dataset/ronaldo_test`.
- `train/`, `valid/`, `test/`, each with `_annotations.coco.json`; `keypoints` = 16 x (x, y, v); `num_keypoints` = count of v>0;
  unlabelled = `0,0,0`. JPEG 92. Per image: clip, shot, video_frame, player height, crop box.
- Keep the left_/right_ names (flip pairs 2-3 ... 14-15). Upload by the server-side zip import (per-image upload lost names
  and skeleton on 2026-12-18), then **set the pairs in the Symmetries tab and export once to check** names, pairs, v values
  and that v=0 points come back as 0,0,0.
- Private project in the 3d Sports workspace only. Upload and training each need Dan's go-ahead; training spends credits.
- No platform augmentation that has not been checked on a sample for moving the keypoints correctly. Wanted if it passes:
  flips (with pairs), large rotation, brightness, mild motion blur.

## 7. Train and test split, by clip

**Two clips are not enough.** Whichever way they are split, the test is one other kick by one other player, and the pictures
inside each clip are near-copies. It can show the pipeline works and give a first number, not that the model is better on
footballers in unusual poses.

| | train | test | state |
|---|---|---|---|
| A | Pulisic (93; 110 feet) | Ronaldo, the 61 hand-marked pictures | test set exists today; very little training data, few feet |
| B (recommended) | Ronaldo (184; 508 feet) | Pulisic, a new set of about 40 pictures marked blind, by other models than SAM 3D Body, twice | needs the marks first (the old `marks/bicycle` marks shaped the crops and the reference body, so they are not independent) |

- `valid/` (checkpoint choice only, never reported) = a contiguous time block of the training clip, all shots of those moments
  together, with a gap on both sides.
- Under B the 25 frames stay out as agreed; the other test pictures sit between training frames, so the Ronaldo set becomes a
  same-clip check, not a held-out one. The label fit also saw the 25 frames (section 4).
- **Leakage from choices already made:** the 15 % toe push was chosen on clips that include test material, and the
  thresholds were set with both clips in view. Neither split is free of this. Freeze them now; only a clip that played no
  part in any choice gives a clean score.
- **#37 marks:** they are on the Ronaldo clip and include test frames (live 424, 430). Using them to set thresholds, the toe
  push or which fit to label from, then scoring on Ronaldo, would leak the test into the labels. If they are used that way,
  call the Ronaldo set a development set and test elsewhere.
- **Minimum to claim anything (a judgement, not from the literature):** at least 3 test clips from matches never trained on,
  hand-marked, and at least 10 training clips from other matches, giving a few thousand varied pictures, mixed with COCO
  people so ordinary poses are not lost.

## 8. Comparison with the stock model

- Stock = RF-DETR Keypoint Preview with COCO weights, same size as the fine-tune, on **exactly the same crops**.
- Test labels are hand marks only, never the fit.
- Shared joints: the 12 from shoulders to ankles. Stock has no neck or toes and its nose is not our head centre.

| group | stock | fine-tune |
|---|---|---|
| body (shoulders to knees) | yes | yes |
| **ankles**, separately | yes | yes |
| **toes**, separately | has none | yes; compare with SAM 3D Body's toe (the teacher) |

- Per joint: median and 90th-percentile error in % of his height; share within 5 % and 10 %; players not detected; left/right
  swaps; share of joints the model calls not findable. Grade every predicted point, whatever its confidence.
- Split by: upright / horizontal or upside down; sharp / blurred foot; seen / hidden.
- Intervals by resampling time blocks, not pictures. State the hand marks' own noise (mark twice; #37 does this).
- For OKS, say which sigmas; toes have no COCO value, so report pixel-based numbers first.

## 9. Open decisions

1. Split A or B (B needs a marking run that costs model calls).
2. Platform only (option C), or also a patched open-source run (option A).
3. Whether to spend the first credits at all on two clips, or label more clips first. Suggested: one small run as a pipeline
   test, then more clips before any accuracy claim.
4. After #39: restore up to 57 Ronaldo feet (those left out for that reason alone), and allow synthetic blur.
5. Whether #37 may inform the thresholds, the 15 % toe push and the choice of Ronaldo foot fit. If it does, Ronaldo stops
   being a test clip (section 7).
