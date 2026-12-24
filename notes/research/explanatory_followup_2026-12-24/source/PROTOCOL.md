# Separating naming from reliability in competing-source predictions

## Status and estimands

This is a **retrospective** follow-up to released CSA scores at 88b24f6629da7cfc63c2bfac786b2a45601e7859. The published summaries, the proposed order-specific natural-language estimates and the proposed endpoint interpretation were already known when the analysis was planned. This file fixes the following exploratory computations before computing new estimates. Original decisions and multiplicity families stand. All models are listed with their original assessment. Withhold scientific interpretation and forecast comparisons where the original source readout or reliability gate failed. The natural-language readout is descriptive throughout.

Work in success-minus-failure log scores, mapping-averaged within a code cell. Average each pair of mirror families before inference. Analyze the two joint orders separately and equally averaged, using the full 128 coded pairs and the same first 16 pairs under codes and natural-language continuations. Report matched format differences and objective-first minus notice-first changes. Use ordinary pointwise paired 95% Student intervals on pair means. No population claim over templates, models or arbitrary formats. Check the published order-specific continuation cell means and coded role contrasts by reconstructing them from raw scores.

For each role, compare naming the target with naming the other object. Hold the companion random and equally average its two possible names. For each coded objective name separately also report the shift from the order- and notice-matched neutral exploration arm R1, which omits the objective generator and independence text. There is no analogous neutral continuation arm or withheld notice. A continuation difference cannot locate either objective against neutral.

For response $D_s$ and signed strength $z(r)=2\log(r/(1-r))$, report the naming contrast $a_s=D_s(.5)$, both random-subtracted changes, their objective-minus-notice differences, the slope on each side of random and the endpoint secant

$$
b_s=\frac{D_s(.9)-D_s(.1)}{2z(.9)}.
$$

Report the midpoint discrepancy $(D_s(.9)+D_s(.1))/2-a_s$. A nonzero discrepancy means the observed naming effect and endpoint slope cannot jointly fit these three means exactly with a straight line. Neither the secant nor the two one-sided gains is a latent reliability parameter. Compare each with unit gain on the stated score scale only.

## Retrospective forecasts

Split pairs by index, first half training and remaining half evaluation, separately within each sample and each joint order or equal-order mean. This fixes a deterministic extrapolation check within the archive, without tuning or reuse of evaluation items for fitting. Equal pair and condition weights. Fit global means, never item-specific offsets. Report per-condition forecast and evaluation mean, mean absolute error across test pairs and equally weighted conditions, and the paired error difference from the role-specific linear predictor. Resample training and evaluation mirror pairs independently with replacement within their respective halves, refit in each of 4,000 PCG64 draws (seed 241224) and use shared draws across models of response within a panel. Report pointwise percentile intervals. Include the exact-response benchmark. These are internal prediction checks with few evaluation pairs for continuations and no confirmatory status.

1. Extrapolate to the misleading level for each role from random and reliable levels with random companion. Anchor each role at its observed training random mean, then either share the two positive-side slopes equally or keep them separate. Compare with naming alone and with the exact score. Two fitted levels cannot identify additional curvature. Do not treat a saturated curve as a new-level predictor.
2. Separately, use all three levels with the companion random to predict source conflict. For each nonrandom reliability combination, take the difference across the two opposite assignments of **evidence** to sources, starting with the objective naming the target. The notice first names the other object for equal reliabilities and the target for unequal reliabilities. The assignments have zero total ideal evidence. Report the two coded scores split against their respective neutral exploration prompts and the corresponding neutral difference. For sign $t$ equal to minus one for equal reliabilities and plus one otherwise, the separable prediction is

$$
K(r_g,r_n)=D_g(r_g)+tD_n(r_n).
$$

Use random-anchored shared or separate endpoint slopes, and compare with shared curvature (average the roles' random-subtracted changes separately on each side of random), fully separate three-point response curves, naming alone and exact zero. Shared curvature is a common quadratic on these levels. Also include a flexible single-source model retaining each specific pairing of names. Add the two changes in each score relative to the matched both-random score, then difference the two predictions. The naming-only prediction is exactly the prediction of any model retaining the both-random naming baselines and applying a common function of total ideal evidence to them, since evidence cancels. Thus conflict exposes a constraint of shared calibration but does not identify a general nonlinear inference mechanism. These are contrast predictions, not absolute success forecasts. Report all four conflict conditions separately, especially both reliable.

No new model scores, prompts, jobs, changes to the original gates or access to reserved outcomes are part of this computation. A separate protocol applies to the future matched-source design.
