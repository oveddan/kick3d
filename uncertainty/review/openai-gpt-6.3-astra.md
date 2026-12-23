**Overall verdict:** A thoughtful small pilot study, with unusually good separation of registered and exploratory results. The evidence is interesting, but not yet strong enough to establish the practical value of covariance.

### 1. Is the method sound?

Broadly, yes. Strengths include preregistration, blind annotation, paired comparisons, bootstrapping over moments rather than individual joints, and shuffled-covariance controls.

Three reservations:
- Adjacent moments from one kick are temporally correlated; even the moment-level bootstrap may understate uncertainty.
- Reprojection error against 2D marks is a proxy for 3D accuracy, not independent 3D ground truth.
- Inverse-confidence variance is a reasonable baseline, but not necessarily the best use of confidence alone.

### 2. Is any conclusion stronger than the numbers allow?

**“Once left/right naming is right” is too strong.** The alternative naming method is not independently established as correct, and it was introduced after seeing the results. Its apparent benefit is exploratory.

Also, the covariance's poor coverage near contact is a substantive warning. It may rank errors usefully while seriously underestimating their magnitude.

I would write:

> Covariance showed no established reconstruction benefit in the registered pipeline. Exploratory results suggest that its usefulness may depend on resolving left/right identity errors. Independent confirmation is needed.

### 3. What is the biggest flaw?

**The study cannot cleanly separate localization uncertainty from joint identity errors.**

A prediction can be extremely precise about the location of the wrong ankle. Its covariance might accurately describe local positional uncertainty while being useless for detecting that mistake. Inverse-covariance weighting can then amplify the error.

The 13/31 observation makes this a substantial concern, and the reversal under alternative naming suggests it may dominate the reconstruction results.

### 4. What single extra test would most change the answer?

**Run a preregistered, paired replication on independent footage with independently verified left/right identities.** Freeze the weighting methods and compare confidence directly against covariance, using both median and 90th-percentile reconstruction error.

That would test whether the exploratory improvement survives outside the clip that motivated it, without identity errors obscuring the comparison.

If restricted to the existing footage, I would instead run an independently adjudicated, identity-corrected comparison—but treat it as diagnostic, not confirmatory.

cost: $0.0266
tokens: 696 in, 525 out