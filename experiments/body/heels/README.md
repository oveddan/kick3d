# Are SAM 3D Body's heel and toe points good enough to be labels?

**Cannot tell yet for the heel itself: nobody has marked a heel, and the stand-in test turned out to be a poor judge of real error.**
**Not ready to use unfiltered: against hand marks on Pulisic, 14% of its ankles (n = 69) and 18% of its toes (n = 60) are more than 10% of his height off, and its heel hangs 5.5 cm from its ankle.**
**Sharp pictures are not shown to be safe either.**

Words used here. *Miss*: distance between two points in the picture, as % of the player's height there. Pulisic's height is 1.28 m (head centre to ankles), Ronaldo's 1.87 m (standing), so do not compare their percentages directly.
*90th percentile* (p90): nine misses in ten are smaller. Points used, of the 70: ankle (13 left, 14 right), big toe tip (15, 18), small toe tip (16, 19), heel (17, 20).

## What the heel point is

- **It is inside the heel, not on the back of the boot.** On the model's own body surface (Pulisic, 186 feet) it lies 2.1 cm under the skin, 2.6 cm in front of the rearmost part and 2.6 cm above the lowest part (medians).
- **It is close to the ankle:** 5.5 cm (90% of feet between 4.9 and 5.8), and 21.0 cm from the big toe tip. Ronaldo, 418 feet: 5.4 and 21.0 cm.
- The angle heel-ankle-toe is 107 degrees (94 to 117) for Pulisic, 104 (96 to 115) for Ronaldo. For one moment, Pulisic's three angles differ by 8 degrees (median, 62 foot moments); the heel-ankle distance by 0.2 cm. The model's foot is nearly rigid by design, so steady lengths say nothing about accuracy.
- This fits a real foot: I would expect the ankle centre about 7-8 cm above the sole and 5-6 cm in front of the back of the heel (my estimates, not measured). The model has 7.0 and 5.2 cm.

## Do the angles agree?

Take the point from all angles but one, place it in 3D, predict the angle left out. Three separate guesses should then meet. If all share the same mistake, this test does not see it.
Pulisic: three angles, 31 moments, 186 cases. The ankle is the yardstick.

| Pulisic, median / p90 | both feet, % | px | kicking foot, % (93) | standing foot, % (93) | over 10% |
|---|---|---|---|---|---|
| ankle | 7.4 / 29 | 9 / 38 | 6.9 / 33 | 7.8 / 26 | 34% |
| big toe | 7.7 / 34 | 10 / 43 | 8.0 / 40 | 7.5 / 33 | 37% |
| small toe | 7.6 / 35 | 10 / 43 | 8.8 / 40 | 6.8 / 32 | 38% |
| **heel** | **7.7 / 32** | **10 / 39** | 7.4 / 35 | 7.9 / 25 | 39% |

- **The heel does as well as the ankle:** ratio of medians 1.04 (90% interval 0.98 to 1.17). That is nearly forced, because the two points are so close.
- Without the ankle's share, the heel's own miss is 1.1% (p90 3.7%). Small, but the heel is only 3.9% from the ankle in the picture.
- **By the rule fixed beforehand (`plan.md`) the heel is "not good enough"**: p90 above 15% in all four clip and blur groups. **The ankle fails the same line**, so this is not about heels. The rule had not foreseen that.
- The set-up makes misses look bigger, most of all in front (about 2 times). With that taken out, the heel's p90 is still 18%.

## What that means in real error

- **Measured** (Pulisic, one person's marks, 36 pictures): ankle 2.2% / p90 13% (n = 69), toe 4.4% / 17% (n = 60). Left and right are exchanged in two pictures where the marker seems to have mixed them; as marked it is 2.4 / 17 and 4.6 / 18.
- **The angle test hardly predicts those errors:** rank correlation 0.19 (1 = same order, 0 = no link; 90% interval -0.01 to 0.33, n = 129).
- **Inferred, not measured:** if heels behave like ankles, the typical heel error is about 2.5% (3 cm); if like toes, 4.6% (6 cm). With so weak a link this is a rough guess, not an error range. For scale, the whole heel-to-ankle distance is 5.5 cm.

## Sharp against blurred

Heel miss, median / p90, % (cases). Halves are split by a sharpness score of the foot region, per angle.

| | sharper | blurrier | sharper and slow foot | blurrier and fast foot |
|---|---|---|---|---|
| Pulisic heel | 7.1 / 25 (93) | 7.9 / 39 (93) | 5.8 / 29 (63) | 7.8 / 33 (45) |
| Pulisic ankle | 7.4 / 25 | 7.4 / 36 | 6.0 / 27 | 7.0 / 32 |
| Ronaldo heel | 9.5 / 24 (118) | 7.9 / 27 (110) | 8.9 / 22 (43) | 7.5 / 25 (90) |

- **No consistent effect of blur.** Split by foot speed alone, Pulisic's slow feet even have the larger p90 (35 against 25). The score is weak: shirts and crowd in the background count as detail.
- Hand marks, Pulisic: ankle 2.1% sharper, 2.4% blurrier (34 and 35 marks); toe 3.8% and 4.9% (30 and 30). Same direction, small samples.
- **Nearness to the kick matters more in Pulisic:** within 6 frames of contact the heel's median miss is 15.2% (42 cases, 7 moments) against 6.6% (144). Ronaldo shows no such rise: 8.3% (50 cases, 5 moments) against 9.0% (178).

## Ronaldo

Up to five angles, at 24 moments; 228 cases. Slow replays and one shot were interpolated in time, so clock errors add to the miss. All feet, median / p90:
ankle 8.5 / 25%, big toe 11.1 / 30%, small toe 10.6 / 31%, **heel 8.8 / 26%** (ratio to ankle 1.04, 1.01 to 1.09).
No human marked these feet. Marks by an AI model exist in the two slow replays; there SAM 3D Body is 1.3% off at the ankle (n = 72) and 3.2% at the toe (n = 61). That is agreement between two models, not truth.

## What this does not show

- Whether the heel point is right in any picture. A mistake shared by all angles stays hidden.
- What a trained model would do with these labels. No training was done.
- Anything beyond two kicks. Cases overlap (same foot, neighbouring frames), so the real sample is far smaller than the counts.
- The player outlines on disk were given to SAM 3D Body as input, so they are no independent check. 63% of Pulisic's heels and 76% of his ankles fall inside (n = 186); outlines often lose the boot.

## What would settle it

A person marks the heel in these pictures. First decide what "heel" means: the visible back of the boot, or the point inside it. The two are about 2.6 cm apart in the model.

| by eye | Pulisic: angle, video frame | Ronaldo: angle, video frame |
|---|---|---|
| sharp | live 251, side 3186, front 2644 | side slow 2684, pitch level 3170, high wide 1172 (one foot hidden) |
| blurred | live 285, side 3196, front 2636 | live 430, pitch level 3143, behind 1455 |

That gives at most 23 heels: enough to tell a typical error of 5% from 10% about 9 times in 10, if every mark were independent. For 95%: about 35 marks; separately, about 43 sharp and 21 blurred. Two feet in one picture are not independent, so plan for more.

## Review

One outside model read the design and tables.

| point | checked | done |
|---|---|---|
| The angle test is not shown to stand for real error; biggest flaw | right: correlation 0.19 | now the first line of the answer |
| Failing the rule is failing an agreement test, not a label test | right | verdict worded so; "cannot tell" for the heel |
| The 2.5-4.6% heel error is speculative | right | called a rough guess, not a range |
| Define the heel, mark it blind, best with two people | right | definition added; a second marker is advised |

Run: `pipeline/workflow/.venv/bin/python experiments/body/heels/measure.py` (about 20 s). Pictures: `agreement.jpg`, `sharp_vs_blurred.jpg`.
