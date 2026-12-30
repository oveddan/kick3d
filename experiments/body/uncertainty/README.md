# Does RF-DETR's covariance help us?

## 1. The answer in three lines
- **Not proven.** Used in our method as it is today, it gives no reliable gain in 3D: the typical ankle miss goes from 10.4% to 9.8% of his height, and the large misses may get worse.
- **There is a promising sign.** When left and right feet are named correctly first, the typical miss drops from 7.4% to 3.0%. We found this after looking at the results, so it is a lead, not proof.
- **How sure:** one clip (Pulisic), 69 hand-marked ankles in 36 pictures. All our tests, with rules written beforehand, ended in "cannot tell".

All misses are in % of his height in the picture. 1% is about 1.3 cm. "Bad" means a miss over 10%.

## 2. What the API gives today
For each joint: a position, and a **confidence** (a score for how sure the model is that it found the joint).

*(Picture not included in this copy: Positions and confidences only.)*

Left: a sharp picture. Right: the moment of contact, same camera. All four ankle confidences are 97% or higher.
In the right picture both ankles are wrong. The confidence does not warn us.

## 3. What the patch adds
The **covariance**: the model's own estimate of how far off the joint may be, and in which direction. Drawn, it is an ellipse. If it is honest, the true spot falls inside the ellipse shown here about 86 times in 100.

*(Picture not included in this copy: The same pictures with ellipses and hand marks.)*

At contact, the left ankle's ellipse is huge. That is a useful warning, and the confidence (97.5%) did not give it.
But the right ankle sits on the *defender's* foot, with a tiny ellipse and 99.9% confidence. **The covariance does not catch that kind of mistake.**

## 4. Does the ellipse tell the truth?

*(Picture not included in this copy: Real miss against confidence, and against ellipse size.)*

| 69 ankles, Pulisic | confidence (today) | ellipse size (new) |
|---|---|---|
| Sorting score: 0.5 is a coin toss, 1 is perfect | 0.78 | 0.82 |
| Drop the 18 least sure ankles: bad ones removed (of 32) | 15 | 17 |
| ...and good ones lost (of 37) | 3 | 1 |

- **Sorting:** slightly better, but the difference (0.04) could be anything from -0.02 to 0.10. Random ellipses score 0.50.
- **Size, over the whole clip:** the marks fall inside the ellipse 65% of the time. It should be 86%. The typical size is about right (needs 1.1 times larger), but with the two suspect pictures' names exchanged it is 1.3 times, over our limit for "honest". So this too is "cannot tell".
- **Size, within 6 frames of contact:** only 33% (5 of 15). The ellipses would need to be about 3.4 times larger. It is most over-confident where we need it most.
- **Why:** 13 of 31 bad ankles were on his *other foot*: a well-placed dot with the wrong name. Their middle confidence was 99%. (Counted where both ankles are marked.)

## 5. Does it make the 3D better?
We combined the three angles into one 3D point per ankle, then compared that point with the hand marks.

| 69 ankles, Pulisic: typical miss / miss in the worst tenth | names from our current rule | names fixed (found afterwards) |
|---|---|---|
| All angles count the same | 10.4 / 55.6 | 7.4 / 44.5 |
| Trust by confidence | 10.4 / 56.7 | 7.4 / 43.5 |
| **Trust by covariance** | **9.8 / 81.4** | **3.0 / 40.9** |
| Covariances shuffled at random | 16.9 / 70.7 | 7.1 / 45.7 |
| Drop the least sure quarter, by confidence | 10.4 / 83.1 | 7.2 / 40.7 |
| Drop the least sure quarter, by covariance | 9.0 / 77.2 | 3.6 / 45.5 |

"Typical" is the median. "Worst tenth" is the value that one miss in ten exceeds.

- **Current rule, covariance against equal:** typical miss -0.6 points (95% range -10.9 to +7.6). Worst tenth +25.7 (-1.0 to +26.9). No verdict.
- **Names fixed:** typical miss -4.5 points (-7.8 to -0.1). The range only just stays below zero. Worst tenth: no clear change (-24.2 to +5.8).
- **"Names fixed"** means we took left and right from our older v1 body, not from the hand marks. That body is itself a model.
- **Room to gain:** with only three angles, even the best choice of angles with the answer known gives 6.8 (current rule) or 3.1 (names fixed).
- **For scale:** SAM 3D Body's joints, all angles equal, no uncertainty at all: 3.0 / 15.9. That already beats stock RF-DETR with covariance under our current rule.

## 6. What this does not show
- One clip, one kick. Neighbouring moments look alike, so the real ranges are probably wider.
- The hand marks cover ankles and toes only, and RF-DETR has no toes. Everything here is about ankles.
- One person marked, once. Two pictures (live -12, side -14) may have left and right exchanged. Tables show them as marked. With the names exchanged, equal against covariance is 25.0 against 22.7 (current rule) and 5.5 against 2.9 (names fixed), typical miss. No sorting, 3D or filtering verdict changes.
- The stock model was not trained on soccer or on blurred feet.
- We measure misses across the pictures, not true 3D distance.
- We used the local package, not the hosted API with our patch.
- In 7 live pictures the usual rule picked the defender, so we tightened it. In four (+14, +16, +20, +22) some limbs still land on him. None is hand-marked.

**One thing the patch must say:** the library stores the covariance *per unit of box area*. Users must multiply it by box area / image area to get pixels. Without that, our ellipses came out about 2.4 times too wide.

## 7. What to test next, most useful first
1. **Fix left/right naming, then repeat this test on the second clip**, with the rules frozen now. Cost: new hand marks (about 36 pictures) and cameras for that clip. This would settle the question.
2. **Use the covariance on SAM 3D Body's joints:** RF-DETR's ellipse as a warning, SAM's position. Cost: code only, no new marks.
3. **A fine-tuned model with blurred feet labelled as best guess.** Cost: labelling and a training run.
4. **The same model through the patched server**, to confirm the same numbers come out. Cost: a server run on these 93 pictures.

## Review
By an outside model (Astra).

| finding | right? | action |
|---|---|---|
| "Once naming is right" is too strong: the fix came after the results and is not proven correct | right | Called a lead, not proof, here and in section 5 |
| Wrong-foot mistakes and position error are mixed together; the biggest flaw | right | Section 4 counts them; first item in section 7 |
| Neighbouring moments are alike, so ranges may be too narrow | right | Redrawn in 12-frame blocks: with names fixed, -7.2 to -0.2. Only 5 blocks, so still weak |
| Confidence could be used better than 1/confidence | right | Tried one stronger form: names fixed, 6.9 / 29.9. Covariance has the better typical miss, not the better worst tenth |
| Misses in the picture are not true 3D error | right | Said in section 6 |
| Repeat on new footage with checked names | right | First item in section 7 |

## Run it again
From the project folder. All numbers: `results.json`.

    HF_HUB_OFFLINE=1 uv run -q --offline --with rfdetr --with numpy --with opencv-python-headless python experiments/body/uncertainty/run_rfdetr.py
    pipeline/workflow/.venv/bin/python experiments/body/uncertainty/analyse.py
