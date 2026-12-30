# Pulisic keypoint dataset (COCO keypoints)

One player (Pulisic, dark kit, number 10) in one bicycle kick, cut from the broadcast video at the five camera angles
(live, side, front, low, goal), with 16 body keypoints per image. The same kept frames, labels, names and splits are written
in two crop variants, so the two can be compared when training:

- `tight/`: crop imitating a player detector. Box = joint box padded 25% each side, shifted randomly by up to 8% of its size and scaled 0.9 to 1.2, clamped to the frame (seeded, reruns match). Native resolution; images are small and vary in size, so the platform will upscale them.
- `window/`: a square window at native resolution, no resizing: side = max(576, 1.5 x his joint-box height) (at most 1080), centred on him with a random shift of up to 15% of the side (seeded), moved rather than shrunk at the frame edge. The platform resizes to 576x576, which means no scaling at all in most views and gives him realistic context (other players, pitch). 

Each variant has `train/` and `valid/` with `_annotations.coco.json`, plus its own `check.jpg`. Images are JPEG quality 92.
Rebuild with `uv run python training/dataset/build_pulisic.py`. The images are broadcast footage: keep them private (they are
gitignored; only the two `check.jpg` sheets are tracked). Nothing here has been uploaded.

## Counts

Counts are identical in both variants. Kept images after thinning (of all distinct, un-repeated video frames where he is in picture and a camera exists), and split:

| view  | kept / candidates | train | valid | offsets covered (train) |
|-------|-------------------|-------|-------|-------------------------|
| live  | 43 / 175 | 35 | 7 | -117 to +93 |
| side  | 47 / 185 | 39 | 8 | -116 to +94 |
| front | 77 / 96  | 54 | 14 | -43 to +42 |
| low   | 61 / 104 | 50 | 6 | -118 to +55 |
| goal  | 13 / 55  | 7 | 4 | -55 to +10 |
| total | 241 / 590 | 185 | 39 | |

17 kept images fall in the 3-frame gaps beside the validation blocks and are in neither split. Offsets are frames from
the moment of contact (0), at 60 fps. Thinning keeps a frame only when the mean joint movement since the last kept frame is at least 6%
of his projected body size; contact (0), take-off (-16) and each view's first and last frame are always kept. So the kick and fall are dense and standing is sparse.
Candidates are limited to frames with at least 12 of 16 joints inside the picture and a joint box of at least 90 px (wide shots where he is tiny are out).

## Keypoints and left/right

Order (index from 0): head, neck, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist,
left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, left_toe, right_toe.

Flip map for horizontal-flip augmentation (swap these index pairs; head and neck stay):
(2,3) (4,5) (6,7) (8,9) (10,11) (12,13) (14,15).

Visibility: 2 = "seen" in the 3D fit, 1 = "estimated" (hidden or inferred, but placed), 0 with x=y=0 = joint outside the crop.
bbox = joint box padded 15%, clamped to the crop. Skeleton is in the category entry of each annotation file.

### Mapping of the 3D names to his left and right

**The earlier upload (Roboflow project `pulisic-kick-tight`, 2026-12-18) had left and right exchanged: every left_* label there is his right and every right_* his left. Rebuilt on 2026-12-18 (evening) with the mapping below; nothing new has been uploaded.**

| 3D name | anatomical |
|---------|-----------|
| kick_* (hip, knee, ankle, toe) | right |
| trail_* | left |
| reach_* (shoulder, elbow, wrist) | left |
| other_* | right |

Evidence (2026-12-18, evening): he scores with his right foot, so the leg that meets the ball (kick_*) is his right. The 3D data had the
names exchanged before about -70 (legs) and -36 (arms); this was fixed in the marks and the fit, and scene/kick.json now
keeps these names on the same limbs throughout. Checks: (1) from the cross to about -60 his back is to the live and side cameras (number 10), and the
kick_ leg, kick_ hip and the other_ arm are on the image-right, his right; (2) the round patch on his right sleeve stays on the other_ arm from -60 to
-27, while he turns to face the cameras; (3) the anatomical test (his left = up x forward, forward from the feet) puts kick_ on his right in every frame from
-117 to -12 and other_ on his right from -117 to -40 and -33 to -12 (-39 to -34, mid-turn, unclear). Unsure: the kneeling at +75 to +93 (the test
flips there and the pictures do not settle it).

The section below is the earlier reasoning that led to the exchanged labels; kept for the record. It went wrong because the early stretch of the 3D data had kick_ on his left, and at -26 he faces the cameras, not away from them.

Superseded evidence (wrong, see above): (1) geometry. His back is to the live, side, low and front cameras for the whole run-up and jump (the number 10 is visible in all of them),
so facing is away from those cameras; with up = +z, his left is up cross forward, and the kick-side hip and the "other" shoulder both land on that side
(e.g. at -117 and at -26; hips and shoulders agree). (2) Two enlarged frames: low at -110, back to camera with "10" visible, the kick/other joints
are on the image-left, which is his left when seen from behind; and goal at -70, where he faces the camera and the same joints are on the image-right, which is his left when seen from the front.
Confidence: high for the run-up (about -117 to -20) because two views agree, and good after take-off. After take-off the names are carried over from the 3D data, which is continuous there, and confirmed on enlarged side-view frames during the landing: at +88 and +94 his back (number) is to the camera, kneeling, and the left-labelled shoulder and ankle are on the image-left, which is his left from behind; at +56 to +64, sitting up, the right-labelled shoulder carries the arm he plants forward and the right-labelled ankle is the foot out in front. No change was needed.

## How the labels were made

Not hand-labelled per image (left/right mapping corrected 2026-12-18, evening; see above). Each label is the 16 joints of a 3D fit (scene/kick.json, built from AI-placed marks and
marks placed by eye) projected through the solved camera of that video frame (experiments/ball/ball_track/cameras.json), interpolated to the frame's true time.
Fast feet may lag the picture because of smoothing in the fit. Where a joint is hidden, its position is still placed (visibility 1).

## Split

By time, never random, and all views of an instant are on the same side. Validation is two blocks of offsets:
-73 to -47 (before the jump) and +29 to +35 (kick/fall, after contact). A gap of 3 offsets on each side of each block is dropped.
`views.json` lists the image names per view and split, so a held-out-view test (for example train on live/side/low/front, test on goal) can be built later.
The pre-jump validation block has no low-view images (that view was standing still there, so thinning kept none).

## Filters, 2026-12-18 (late): what was applied and what is left

Applied by `build_pulisic.py` after thinning (before this the set was 241 kept, 185 train / 39 valid, 17 in gaps):

1. Uncertainty. Each joint's 3D sd (metres) is converted to native pixels with the camera's local scale at that joint (focal / depth). A joint is **unsure** if its sd is over 0.10 m or its pixel uncertainty is over 5% of his projected body height (height = local scale at the hips x his 3D head-to-ankle chain length, so it does not shrink when he lies flat). Unsure joints are written as not labelled (x=y=0, v=0), not as occluded. A picture with more than 3 unsure joints is dropped.
2. Minimum size: projected body height under 100 px dropped (both variants).
3. Left/right doubt: offsets >= +75 dropped (kneeling); for offsets -39..-34 the six arm joints (shoulders, elbows, wrists) are not labelled.
4. Validation blocks recomputed on the filtered set (two contiguous blocks, 3-frame gaps, all views of an instant on the same side).

Per image the COCO entry also carries: view, offset, real_offset, player_height_px, max_joint_uncertainty_px, n_unsure.

Counts per view (pictures; each filter applied in this order, numbers are pictures removed):

| view  | thinned | kneeling (>= +75) | under 100 px | too many unsure | kept | train | valid |
|-------|---------|-----|----|-----|----|----|----|
| live  | 43 | 5 | 0 | 31 | 7  | 3 | 2 (+2 in gaps) |
| side  | 47 | 4 | 0 | 34 | 9  | 5 | 2 (+2 in gaps) |
| front | 77 | 0 | 0 | 66 | 11 | 6 | 2 (+3 in gaps) |
| low   | 61 | 0 | 0 | 49 | 12 | 7 | 3 (+2 in gaps) |
| goal  | 13 | 0 | 1 | 7  | 5  | 3 | 1 (+1 in gaps) |
| total | 241 | 9 | 1 | 187 | 44 | 24 | 10 |

Before filtering (train/valid): live 35/7, side 39/8, front 54/14, low 50/6, goal 7/4 = 185/39. Validation blocks are now offsets -110 to -10 and +7 to +57 (the rule widens them until each holds 7.5% of the pictures; with so few pictures the blocks come out wide, 10 of 44 = 23% instead of 15%). Unsure joints written as not labelled: 40 in total (live 6, side 9, front 11, low 11, goal 3), all within the 44 kept pictures.

**Warning: with the thresholds as specified the kept set is only 44 pictures, all between offsets -12 and +13.** The median sd of the 3D fit is 0.127 m, above the 0.10 m limit, so most joints count as unsure and 187 of 241 pictures have more than 3. The run-up, crossover (-80..-56), arm-doubt window and most of the fall are gone. The thresholds are constants at the top of `build_pulisic.py` (SD_MAX_M, SD_MAX_FRAC, MAX_UNSURE) if the set should be wider.

## Automatic checks (training/dataset/pulisic/checks.json)

Alarms on the 3D data in scene/kick.json, per frame (-117..+95); they filter nothing.

- (a) anatomical side (both ankles under 0.35 m, 153 frames tested): 12 failures, all at offsets +76 to +86 and +93 (kneeling, as expected).
- (b) wrong-way bending (hinge about the hip / shoulder axis, more than 10 degrees): knee kick_ 22 frames from +72, trail_ 15 frames from +79 (kneeling); elbow reach_ 24 frames from -61, other_ 16 frames (-41..-35, +76..). The elbow test is crude when the arm is raised, treat as a pointer to look at.
- (c) feet within 0.25 m while fast: none. Wrists within 0.25 m while fast: offsets -36, -35, +29, +30.
- (d) foot uncertainty more than doubling within 10 frames: kick ankle -85, -43, -42, -40, +15, +16, +17, +21, +74..+76; trail ankle and toe -86..-83; kick toe -86, -85, -41..-39, +15, +21, +27, +75, +76.

## Review sample

`review_sample.json` and `review_sample.jpg` (tight variant, left joints red, right blue, unsure joints not drawn, label = view, offset, t/v split, u = unsure count). Only 26 pictures could be chosen, not 40, because the filtered set has 44 and none lie in the crossover, arm-doubt or late-fall windows: 8 jump/contact, 4 fall, 6 highest uncertainty, 8 random.

## Left out

- goal view, offsets -117 to -76: the camera registration does not match the picture (labels land on the crowd).
- goal view, offsets -36 to -12: the goalkeeper fills the picture in front of him, so he is hidden.
- goal view, offsets +10 to +95: a white-kit defender stands in front of him; from +12 the projected legs land on the defender and the crowd, not on him (checked enlarged at +0 to +18; +0 to +9 are fine and kept).
- Everything where he is tiny (joint box under 90 px) or fewer than 12 joints are in the picture, e.g. the wide front shots before about -43.

## Weak spots

- Small: 239 images, 185 train. Many neighbouring images are still close; treat validation as a rough guide.
- Goal view is thin (13 images) and partly blocked by other players.
- Motion blur in the fall (e.g. front +40) puts labels a little off the body; fast feet lag.
- Only one player, one kit, one play; expect poor generalisation beyond it.
- Some "estimated" joints are guesses (about 90 joints in train, 48 in valid) and some labels near the end of the fall are rough.
