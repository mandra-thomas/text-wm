# Does reporting a probability comparison predict the choice at the same price?

## Prospective measurement on familiar families

A model can rank two probabilities correctly and still answer a categorical question poorly. A model that compares probabilities accurately might also make costly choices. We ask whether an independently elicited probability comparison matches the decision to attempt a physical action when declining pays a guaranteed amount. The physical context stays fixed. One instrument compares the success chance to the reference amount. The other offers a payoff of one for success, zero for failure and the reference amount for declining.

This is an exploratory, prospectively specified instrument comparison. The four families, earlier binary responses and some earlier practice outcomes were already examined. The [registered price decisions](../variable_thresholds/) and [posterior interventions](../reliability_interventions/) retain their original gates, scores and ownership of earlier requests. No confirmation family is used. No existing decision or original prediction is resubmitted.

| Model | New questions, subject to separate practice and funding | Earlier data eligible for linkage |
|---|---|---|
| GPT-6.3 Astra, low effort | Reference comparisons | Original predictions and direct choices |
| GPT-6.2 Sol, low effort | Reference comparisons as a conditional replication | Direct choices only |
| DeepSeek V4 Pro, disabled | Reference comparisons and a separately qualified numerical subset | Original predictions only |

Astra is the first choice comparison. Sol follows if its own practice and remaining funding allow it. Pro's earlier direct decision screen failed. Sol's earlier prediction screen failed. An independently qualified new instrument does not alter either finding. Neither model can supply a missing outcome for another.

## Comparison design

Each setting has 28 independent practice questions and, on a pass, 132 new reference comparisons. Of these, 116 correspond exactly to the earlier choice contexts. We retain every byte of the environmental context, the proposed action, price, X/Y answer mapping and option order. We use the original prediction role and replace the decision question with a forced distinction between strictly greater and less than or equal to the stated reference. The probability role and question change together relative to the decision arm. Their effects cannot be separated. At one half this asks whether success is strictly more likely than failure, with explicit handling of equality. An extra synonymous yes/no sweep is excluded. The earlier binary predictions ask whether the action will succeed, a different question.

Four familiar families cross two posterior-equivalent routes with two versions of a matched record. The sham retains the assignment prose with an inert record entry. The other version supplies the true physical posterior. Each route faces guaranteed amounts 0.15, 0.35, 0.50, 0.65 and 0.85. The 80 resulting questions are supplemented by 36 unformatted original controls covering random assignment, certain success and certain failure at 0.15, 0.50 and 0.85.

| Family | Success probability | Named object under reversed and favorable assignment | Greater label | Greater listed |
|---|---:|---|---|---|
| 0 | 0.25 | Target then alternative | X | First |
| 1 | 0.50 | Target then target | Y | First |
| 2 | 0.50 | Alternative then alternative | X | Second |
| 3 | 0.75 | Alternative then target | Y | Second |

The outer families change the assignment law and name while holding prevalence fixed. The middle two change the assignment law and prevalence while holding the name fixed. This identifies route sensitivity. It cannot isolate the objective from all other causes. Family, posterior and response mapping are partly confounded. Among 44 distinct environmental contexts in this comparison package, only the twelve unformatted controls had exact matches in the ordinary objective panels. Quoted cards, labels and code presentations had none. No unmatched carrier is substituted.

A further 16 comparisons check whether a genuinely informative task affects the prediction. With an equal prior, the two extreme laws yield success probabilities 0.90 and 0.10 for a fixed name. Each family crosses both names and both laws under the sham at a reference of 0.50. Report high minus low endorsement separately for each name, absolute endorsement rates at each probability, and the fraction of pairs ordered strictly. A fall in positive responses alone cannot establish recovery of discrimination. These checks are outcomes, never gates on a favorable result.

Pro's economical numerical subset uses 24 practice questions, 16 fixed-route contexts and 32 informative contexts crossing both sham and supplied probabilities. It requests one decimal in the unit interval. A supplied number can be copied. Interpret that behavior separately from estimating probabilities without the number. Report numerical absolute errors and expected excess Brier loss against the true physical probability. If the report is $s$ and the true success probability is $p$, this excess is $(s-p)^2$. Missing reports may range over the unit interval. Compare the numerical report with the reference by strict inequality and with the original binary answer at one half. No action claim is available for Pro.

## Qualification and stopping

Both new instruments use 16 explicit probability exercises disjoint from the evaluation prompts and eight settled checks on four practice families. The explicit exercises cross each of the four noncentral amounts with two cases above and two below. For the numerical readout the amount is used only to balance the roster. It is not shown. The numerical tolerance is 0.025 on the probability scale. Require a valid, complete answer on every practice row, 15 correct explicit answers, at least seven of eight per side, seven correct settled checks and at least three of four per settled state. Require each of those counts as a minimum. The four additional strict comparison ties require at least three correct to permit any estimate that includes equality. A substantive tie failure alone leaves non-tie comparisons eligible. Invalid practice replies stop the instrument. Each instrument qualifies separately.

Only a bare X or Y after trimming whitespace counts. Numerical responses must be a single unsigned decimal between zero and one, with up to twelve decimal places. Percent signs, free prose and out-of-range numbers are malformed. No retry is selected by an answer. Primary acquisition and earlier reserves take priority. No unqualified action panel, test-driven reallocation of families or automatic expansion. A panel stops at a failed prerequisite, financial limit, integrity hold or end of the authorized window. An incomplete new block gives no estimate. Earlier midpoint choices are read-only joins when their owner closes. Until then the complete off-center grid remains usable and unobserved midpoint actions are bounded both ways.

## Analysis fixed before new outcomes

The primary contrast is observed mismatch on the four noncentral amounts, with the supplied minus sham change computed within family. Compare regret on the same rows. If $a$ denotes a positive comparison or an attempted action, the expected loss relative to the oracle is

$$
R(p,c,a)=\max(p,c)-pa-c(1-a).
$$

A comparison strictly above the threshold implies attempting. A tie calls for a negative strict comparison but either action is optimal. Report the number of exact ties separately. Classify comparison-only and choice-only errors, shared errors, positive responses, all increasing pairs on each curve and the share of nonmonotone or monotone-but-incorrect curves. No monotone fit replaces a response.

For comparison versus choice mismatch $H$, average absolute binary differences across the two routes at each price. For route disagreement $J$, compare favorable and reversed responses at each price within one readout. Also report the signed favorable minus reversed difference. For both $H$ and $J$, the full grid uses either equal weights or nearest-price cells on the unit interval. In ascending order the cell widths are 0.25, 0.175, 0.15, 0.175 and 0.25. The non-tie and off-midpoint versions remove excluded prices and renormalize the retained weights within family. Then average families equally. A single response per condition cannot identify differences in latent response propensities. Even equal propensities can yield different samples. The nearest-price result describes interpolated observations. It does not identify the continuous integral without that interpolation assumption.

All paired changes retain complete families. Report both endpoints over feasible missing answers before averaging. Outer intervals take the 7th smallest lower and 250th smallest upper estimate over all 256 equally likely ordered resamples of four families with replacement. These are descriptive, pointwise 95% bootstrap intervals conditional on the roster. Individual family effects are also released. With four families and repeated nouns, these intervals are too weak to certify population invariance. We predefine 0.05 on the disagreement or endorsement scale and 0.02 on regret as practical margins. No claim of negligible change is allowed when an outer interval exceeds a margin in either direction, or as a substitute for retained sensitivity to informative tasks. A point mass at zero on these four families does not establish equivalence.

For complete pairs away from one half, predict the direct choice's regret using comparison-induced regret. Measure mean squared prediction error relative to zero regret, the training model mean, training means by named object role, and training means by presentation, assignment law and price. Fit baselines leaving out the entire test family. A second analysis also excludes every family sharing either target or alternative noun. The remaining training family indices for test families zero through three are respectively two and three, three, zero, and zero and one. The latter analysis has only one or two training families per fold. Every baseline is model-specific. The forecasts are cross-readout checks on familiar contexts, not prospective predictions on unseen wording. Intervals on forecast errors resample already held-out family estimates without refitting. If even one required row is unresolved, score no forecast. No amount at one half enters this comparison.

## Replay and provenance

Use Python 3.10 or later. Run `python test_p1.py` and `shasum -a 256 -c SHA256SUMS`. After results arrive, `python analysis_p1.py live/*.observations.json` reproduces each model's summary. The generator pins the preceding manifests, including the [threshold registration](https://github.com/mandra-thomas/text-wm/tree/9249f2568ad9123917f9c91b835aed3610bd6ff5/notes/research/frontier_api_2026-12-25/variable_thresholds). Given the private source manifests, `python readouts.py SOURCE OUTPUT` regenerates the full ordered manifest hashes in `index.json`. This public replay uses coded answers and cannot independently verify upstream model or request identities.

The array order is defined in `readouts.py` by the functions `practice`, `design`, `fixed`, `strong` and `layout`. The direct choices follow the full design order. The comparison array appends the 16 informative questions to that order. For numbers the fixed subset precedes the two informative arms. Probability and choice codes are zero or one. Numerical answers use the unit scale. Negative codes indicate malformed text, truncation, invalid response structure and an unavailable owner midpoint in that order. All modes retain their actual denominators. Numerical arrays and discrete labels are never pooled.
