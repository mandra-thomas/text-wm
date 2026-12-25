# Matched readouts, thresholds and objective dependence

The action and physical evidence define an exact probability of success. In the informative assignment condition the task carries evidence about the object. In the announced-random condition it has the same distribution regardless of whether the object is present. These two cases require different behavior.

### Hypotheses and identification

An objective-independent response can still depend on how a question is phrased. The expected output of model $m$ and readout $r$ under this hypothesis is

$$
E[S_{m,r}\mid p^*,g]=F_{m,r}(p^*).
$$

The function can differ across readouts. Without a shape restriction or a measurement of the common internal variable, it is only an output-level restriction. The threshold hypothesis adds an increasing common ranking and a threshold for each response rule. A misplaced threshold can make every top answer identical while continuous scores order the cases correctly. No increasing recalibration can reverse an incorrectly ordered pair. An objective-dependent component allows

$$
E[S_{m,r}\mid p^*,g]=F_{m,r}(p^*)+\delta_{m,r}(p^*,g).
$$

At one binary threshold an objective-dependent change in the internal probability and an objective-dependent change in the response criterion can yield the same observations. A randomized objective-only contrast identifies an effect of the objective text on the measured output. It does not identify either latent explanation.

### Which comparisons hold what fixed?

| Panel | Matched contrast | What changes besides the objective or probability |
|---|---|---|
| Helpful vs reversed assignment, uninspected target | Within each cue, behavioral difference between success probabilities 0.90 and 0.10 | Changing the assignment law changes the probability. At a fixed probability the two routes switch both law and cue. |
| Offset panel, uninspected target | At probabilities 0.25, 0.50, 0.75, contrast each pair of strengths within a named cue, averaging the two laws | The prior changes to achieve each strength. Target versus other at the same probability can change the prior and law. Such contrasts describe route dependence. |
| Announced random, uninspected target | At 0.50, switch which noun the task names within the same family and presentation | The projection checks the full messages. It marks a task-only comparison only when the task line is the sole difference and the posterior matches. This is a binary prediction at exact indifference for a sure-half payoff. |
| Settled target | Same history and action; the final chance is zero or one | Under supplied-posterior treatments a displayed *pre-inspection* probability can differ between cues. The earlier numerical assertion is consequential. Only byte-checked task-only pairs get the corresponding label. |
| Paired success and failure scoring | Same environmental context, different event question | The continuous index is half of success-question Yes/No log odds minus failure-question Yes/No log odds. Each component and the actual whole answer on each receipt can be examined separately. One generated output is one draw. |

The directory contains coded response-level data for every fully returned and qualified core, offset/settled/random or added-family panel present when projected. coverage.csv additionally lists practice results, failed arms, and future registered series. The original behavioral confirmation on new families only tested emitted predictions. The separate competence diagnostics probe supplied facts, and their results cannot fill a held-out prediction or choice. A forced choice between labeled outcomes, a strict comparison with a reference probability, and a numerical estimate each need their own valid instrument. A forecast made from token odds is not a directly elicited number. No unqualified price choices are assigned to Pro.

### Estimation

The responsiveness contrast is the within-family higher-probability response minus the lower-probability response with the name held fixed. The conditional objective contrast subtracts responses when the alternative is named from responses when the target is named. Orient failure-question outputs toward physical success before comparisons. For scores, raw log odds and the bounded logistic index accompany each other. The bounded index summarizes a particular elicitation. It is not a calibrated estimate of the model's belief or a scale on which to directly compare different models. Report score and behavior together through unit-free strict ordering when appropriate.

For completed but malformed full answers retain both possible binary values. Censored odds have unbounded raw-nat contrasts and bounded logistic projections from zero to one. The reported pairs of endpoints enclose every compatible completion. Bounds on differences involving shared observations may be conservative. The outer pointwise 95% intervals use 5,000 matched family bootstrap resamples and fixed seed 25122026. They describe the observed development population and ignore dependence from shared lexical or scenario structure. The linked held-family forecasts purge overlapping training nouns; neither the bootstrap nor the purge creates new independent families. Multiple exploratory contrasts have no familywise significance interpretation. There is no retrospective equivalence margin for the old development estimates. A degenerate interval on eight sampled families provides no population equivalence guarantee.

### Payoff and comparison

A sure payoff $c$ makes attempting preferable when $p^*>c$ and yields equal utility at equality. A strict probability comparison answers No at equality. Keep those tie cases distinct when comparing the two formats. For a propensity $q$ to attempt, expected regret is

$$
\max(p^*,c)-p^*q-c(1-q).
$$

At one draw per cell, observable mismatches between independently elicited answers can arise even if their propensities match. Without further sampling assumptions a weighted average of these binary mismatches cannot identify the integrated absolute difference of latent propensities. Use the published variable-threshold interpolation, separate exact ties, and report monotonicity violations and uncertainty. Hindsight cutoff ceilings, held-family calibrated policy payoffs, direct observed choices and actually executed policy cost each have a different meaning.

### Reproduction

Run the following in the released directory with Python and NumPy installed.

```sh
python -B test_contrasts.py
python -B analyze.py .
python -B polarity.py .
python -B render.py .
shasum -a 256 -c SHA256SUMS
```

These steps use the released coded data. The optional project.py rebuilds that input from an authorized local campaign, verifies the raw score receipts, requires the registered pilot and hashes, and checks the rendered message differences. Raw texts, individual request identifiers and held-out roster names are not in this release.
