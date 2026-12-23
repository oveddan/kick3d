You are reviewing a small measurement study. Be critical.

**Question.** RF-DETR's keypoint model gives each joint a confidence and a 2x2 covariance (its own error estimate). Many services return only the confidence. Does the covariance add anything when rebuilding a soccer player's 3D ankles from three video angles of one overhead kick?

**Design.** Rules and thresholds written first. Stock model. Truth: 69 blind hand marks of ankles, 36 pictures, 21 moments, one marker. Error in % of player height; "bad" is over 10%. 3D: least squares on reprojection error from three angles, scored against the marks. Weights: equal; variance = 1/confidence; full covariance. 95% intervals: bootstrap over moments. Left/right names set beforehand by a rule using agreement between angles. Covariance scaled by box area, as the library documents.

**Results, registered**

| | confidence | covariance |
|---|---|---|
| AUC for bad joints | 0.78 | 0.82 (gain 0.04, -0.02 to 0.10) |
| worst quarter dropped: bad / good removed | 15 / 3 | 17 / 1 |

Marks inside 1 and 2 sigma: 38% and 65% overall (ideal 39, 86); within 6 frames of contact 7% and 33% (n=15).

3D miss, median / 90th percentile: equal 10.4 / 55.6; confidence 10.4 / 56.7; covariance 9.8 / 81.4. Covariance minus equal: median -0.6 (-10.9 to 7.6), 90th +25.7 (-1.0 to 26.9). Shuffled covariances: 16.9 / 70.7. Dropping the worst quarter by covariance: 9.0 / 77.2. Registered verdict on every question: cannot tell.

**Seen afterwards.** 13 of 31 bad ankles lay on the player's other foot, with median confidence 99%.

**Exploratory, after seeing results.** Names taken per picture from an older 3D body model (not from the marks): AUC 0.80 vs 0.87 (gain 0.07, 0.00 to 0.14). 3D: equal 7.4 / 44.5; confidence 7.4 / 43.5; covariance 3.0 / 40.9. Covariance minus equal: median -4.5 (-7.8 to -0.1). Shuffled 7.1 / 45.7; none of 200 shuffles matched the median.

**Limits.** One clip, one marker, two pictures with possibly exchanged marks (scored both ways), no toes, model not trained on soccer.

**Draft conclusion.** Not shown to help as the pipeline stands. Promising once left/right naming is right; needs a second clip.

Please answer, briefly:
1. Is the method sound?
2. Is any conclusion stronger than the numbers allow?
3. What is the biggest flaw?
4. What single extra test would most change the answer?
