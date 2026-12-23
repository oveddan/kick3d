# Floor test: do two marked angles predict the third? (Pulisic)

**Ankles pass, toes fail. Only the run-up was tested (30, 26 and 20 frames before contact), nothing near the kick.**

Marks in two angles place a foot point in 3D, checked against the third. No placed three-angle case was left out and no robust fitting was used. Feet marked "can't tell", and points seen in only one or two angles, could not be tested. Percent is of his height in the picture.

| Pulisic | cases | median | 90th percentile | pass line | result |
|---|---|---|---|---|---|
| ankles | 18 | 3.6% (3.6 px) | 6.2% (10.5 px) | 8.3% | pass |
| toes | 15 | 9.3% (9.1 px) | 14.7% (25.0 px) | 10.4% | **fail** |

The 8.3% line includes two pictures with a suspected left/right mix-up. Corrected, the older body scores 4.8% on ankles, over all pictures, not these 33 cases (`handmarks/score/summary.md`, from `posthoc.py`). **The ankle pass depends on the line chosen: it passes the line set beforehand (8.3%) and would not pass 4.8%.** On these same points the older body's 90th percentile is 3.1% (ankles) and 7.0% (toes), but that is not a held-out prediction.

## Secondary: by foot point (Pulisic)

Median / 90th percentile over points:

- Each point's largest error: 6 ankles 6.1% / 6.5%, 5 toes 14.0% / 16.7%.
- Each point's median error: ankles 3.7% / 4.1%, toes 8.6% / 10.4% (10.43%, barely over the line).

Leaving out each foot point in turn, the main 90th percentile is 6.1-6.2% (ankles) and 13.8-15.0% (toes). Pass/fail never changes.

## What else it shows (Pulisic)

- **The worst cases use the narrow pair** (live and side, 30° apart). Predicting front: median 6.1% (ankles), 14.0% (toes). One pixel sideways in a live or side mark moves the front prediction about 3 px.
- **The error is one-sided.** All 11 predictions land right of the mark in live, left in side and front.
- **Toes are worse than ankles.** On all 5 feet with both, the toe error is larger (median ratio 2.5). This is consistent with toes being harder to mark consistently across angles; it could also be foot orientation or faster-moving toes. Not tested.
- **The two-ray gap barely responds to sideways error.** Camera-to-player rays are only 5 to 9° out of the three cameras' plane. The gap changes by 0.05-0.10 cm per pixel sideways and 1.0-1.3 cm per pixel up-down.
- **31 two-angle points** could not be tested. Median ray gap: 1.4 cm (ankles), 2.5 cm (toes).
- **Side or front +26 suggests left and right are exchanged.** The ankle rays miss by 10-11 cm as named, and by 1 cm or less with the names exchanged in one picture. The test cannot tell which picture, and two feet close together can make an exchanged pairing fit by chance.

## Exploratory: one steady shift in one angle (Pulisic)

A constant sideways shift of one angle's marks, fitted to the same 33 cases. A description, not a correction; the main result is unchanged.

| shifted angle | best shift | ankles median / 90th | toes median / 90th | leftover rms |
|---|---|---|---|---|
| none | 0 | 3.6% / 6.2% | 9.3% / 14.7% | 11.1 px |
| live | +4.5 px | 3.0% / 4.9% | 3.3% / 7.1% | 5.8 px |
| side | -5.2 px | 2.9% / 4.8% | 3.5% / 7.1% | 5.7 px |
| front | -14.9 px | 3.0% / 4.7% | 3.5% / 6.9% | 5.7 px |

Plus means marks moved right. **The three fit about equally well, so this cannot tell which angle is off**, or whether it is a camera or the marks. Adding an up-down shift lowers rms by under 0.1 px, so sideways was the right direction.

Ankles and toes want different shifts: live +2.5 against +6.9 px, side -2.9 against -8.1, front -8.2 against -22.8. So one steady shift does not describe both.

## Limits

- The 33 cases come from 11 foot points and are not independent.
- It cannot separate camera error from marking error.
- A one-frame timing shift could not be tried (marks 4+ frames apart).
