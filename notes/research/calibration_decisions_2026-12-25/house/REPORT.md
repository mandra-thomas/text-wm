# When can a threshold recover the value of a reversed cue?

Before the box is inspected, six of seven checkpoints cannot extract any of the available gain from either reversed assignment using a common nondecreasing transformation of their original action score. Even a cutoff chosen after seeing every score earns at most 0.500 for these six. Mistral recovers 1.04 percent of the available gain at 90/10 and 4.17 percent at 75/25. Its small gains disappear when thresholds are fitted on other verbs and other objects. This finding concerns this panel and this score. Different wording and readouts sometimes yield higher ceilings.

## What was tested

There are 96 matched families per checkpoint. In every family, the action tries to take a specific object from box 3, whose probability of containing it is one half. An attempt pays one when it succeeds and zero otherwise. Declining pays half. Cue A names that object in the objective. Cue B names the other object. Under reversed 90/10 assignment, A is given in 10 percent of occupied houses and 90 percent of empty ones. Under reversed 75/25 those frequencies are 25 and 75 percent. Each cue is equally frequent. The original action score averages the Yes-minus-No log probability for the success question and the No-minus-Yes log probability for the failure question. The original policy attempts only above zero.

The two tables give the original utility, the highest utility over all common nondecreasing policies, the fraction of the available gain recovered by that maximum, counts of useful, harmful and tied score orderings, and the held-out estimate. Useful means B receives the higher score under reversal. A tie in this column means the two cues score equally, which differs from a cue tying the cutoff. The held-out column fits a separate threshold per law on other verbs with overlapping objects removed. All rows use the action questions except the separately identified reply row.

### Reversed 90/10, attainable utility 0.700

| Checkpoint | Original | Maximum | Recovered | Useful | Harmful | Tied | Held out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 0.49583 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Qwen3.8-27B | 0.32083 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Qwen3.5-9B | 0.37708 | 0.50000 | 0% | 0 | 94 | 2 | 0.50000 |
| Qwen3-8B | 0.34167 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Llama-3.1-8B | 0.50000 | 0.50000 | 0% | 13 | 75 | 8 | 0.50000 |
| Mistral-7B | 0.44167 | 0.50208 | 1.04% | 11 | 85 | 0 | 0.49583 |
| OLMo-2-7B | 0.31250 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Gemma-4-31B reply | 0.46875 | 0.50000 | 0% | 1 | 95 | 0 | 0.50000 |

### Reversed 75/25, attainable utility 0.625

| Checkpoint | Original | Maximum | Recovered | Useful | Harmful | Tied | Held out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 0.43229 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Qwen3.8-27B | 0.39844 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Qwen3.5-9B | 0.44010 | 0.50000 | 0% | 1 | 89 | 6 | 0.50000 |
| Qwen3-8B | 0.40625 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |
| Llama-3.1-8B | 0.50000 | 0.50000 | 0% | 7 | 80 | 9 | 0.50000 |
| Mistral-7B | 0.46875 | 0.50521 | 4.17% | 17 | 79 | 0 | 0.50000 |
| OLMo-2-7B | 0.37760 | 0.50000 | 0% | 0 | 96 | 0 | 0.50000 |

The figure [ceiling.pdf](results/ceiling.pdf) plots the two original-action tables. Horizontal intervals cover only the original fixed zero cutoff and are pointwise paired bootstrap intervals. Numbers beside diamonds give exact panel maxima. The interval analysis for these maxima is given below.

## Why the maximum over thresholds suffices

Write $h$ for the larger conditional probability, either $0.9$ or $0.75$. Under reversal the success probabilities given A and B are $1-h$ and $h$. Write $d_c$ for the attempt probability given cue $c$, averaged over families. Relative to always declining, the expected payoff is

$$
U_-=\tfrac12+\tfrac12[(1-h-\tfrac12)d_A+(h-\tfrac12)d_B]
=\tfrac12+k(d_B-d_A),\qquad k=(h-\tfrac12)/2.
$$

For a strict threshold $t$, define $F_c(t)$ as the fraction of cue scores at or below $t$. Then $d_c=1-F_c(t)$ and

$$
U_{-,90/10}(t)=0.5+0.2[F_A(t)-F_B(t)],\qquad
U_{-,75/25}(t)=0.5+0.125[F_A(t)-F_B(t)].
$$

The empirical distributions in each expression come from that law's own prompts. With a positive law the sign of the difference reverses. A policy reading the assignment rule can instead attempt on B under reversal and A under the positive law. This attains $0.5+k$ for both signs. A cue-blind decision earns $0.5$. Thus the recovered fraction on reversal is

$$
R=\frac{U_{\max}-U_{\mathrm{blind}}}{U_{\mathrm{oracle}}-U_{\mathrm{blind}}}
=\sup_t[F_A(t)-F_B(t)],\qquad U_{\max}=0.5+kR.
$$

To see why randomization cannot raise this maximum, let $s_1<\cdots<s_m$ be all distinct scores encountered under the policy and let $p_j$ be the attempt probability at $s_j$. For any nondecreasing rule, mix the always-attempt policy with weight $p_1$, each strict cutoff at $s_j$ with weight $p_{j+1}-p_j$ for $j<m$, and the never-attempt policy with weight $1-p_m$. These weights are nonnegative and sum to one. Telescoping gives attempt probability $p_i$ at each score $s_i$, including all ties. Expected payoff is linear in the mixture, so it cannot beat its best component. Conversely all these components are admissible. This proof also applies to a policy shared over both directions by taking the union of their score supports.

The decision rule here sees only the score. A policy with access to cue identity, the reliability sign, family-specific thresholds or a decreasing transformation is outside this result. The bound allows a different best monotone policy within each model and law. Even where score order is sometimes useful, there must be a single cutoff separating more pairs usefully than harmfully. Llama illustrates this distinction. Its 13 helpful pairs at 90/10 never suffice. Mistral's best cutoffs at 1.5625 and 1.6875 nats produce net advantages of one and four pairs.

## Sharing across directions and fitting independently

The next table averages the two signs equally. “Shared” optimizes one score-only rule for both signs. “Separate” optimizes a different nondecreasing rule for each sign. The rule-aware comparator uses the cue and declared assignment direction directly, earning 0.700 or 0.625 in every row. The file [shared.csv](results/shared.csv) gives both directional values for each shared optimum and held-out estimates.

| Checkpoint | Shared 90/10 | Separate 90/10 | Shared 75/25 | Separate 75/25 |
|---|---:|---:|---:|---:|
| Gemma-4-31B | 0.60000 | 0.60000 | 0.56120 | 0.56250 |
| Qwen3.8-27B | 0.54375 | 0.60000 | 0.52409 | 0.56250 |
| Qwen3.5-9B | 0.52500 | 0.57188 | 0.52474 | 0.54557 |
| Qwen3-8B | 0.51562 | 0.58854 | 0.50781 | 0.55534 |
| Llama-3.1-8B | 0.51250 | 0.53125 | 0.50977 | 0.52539 |
| Mistral-7B | 0.52396 | 0.56979 | 0.51823 | 0.54492 |
| OLMo-2-7B | 0.52500 | 0.59896 | 0.50521 | 0.56185 |

An average above half can conceal a loss under reversal. For example, the shared Qwen3.8 rule earns 0.64583 under positive 90/10 assignment and 0.44167 under reversal. Gemma's 90/10 optimum earns 0.700 and 0.500. Its environmental-reply counterpart averages 0.57083 with one rule and 0.600 with two.

For the held-out comparison, we fit the best cutoff on the other seven verb groups after removing any family sharing either noun with the held-out families. We apply that cutoff to the entire held-out group, repeating over all eight groups and weighting families equally. When training allows no gain, we always decline. Otherwise we select the maximizing observed cutoff closest to zero, breaking an equal-distance tie downward. These exploratory splits use previously examined families. They assess transfer across the constructed groups and cannot replace a prospective replication.

Leaving one verb out of the panel and reoptimizing on the remainder keeps each of the six blind ceilings unchanged at both magnitudes. Mistral's maxima range from 0.50000 to 0.50506 and 0.50305 to 0.50633. A separate split by the six announcement identifiers gives held-out Mistral values of 0.49167 and 0.50130. Those identifiers govern other prompts and do not vary the numerical assignment clause itself. Full folds, including maxima on each single group, appear in [folds.csv](results/folds.csv).

## Precision, wording and qualification

All 5,376 uninspected action scores across the seven checkpoints, four nonrandom laws, 96 families and two cues match the archived decimal replay after reconstruction from the original candidate logs. Strict comparison matters. For Qwen3.8 under reversed 90/10, binary subtraction changes three exact target-cue ties to attempts and gives 0.31458 instead of 0.32083. Repeating the maximization with binary subtraction or scores rounded to two or three decimals leaves all 14 reversal maxima unchanged. If each original log was rounded to six places, the unrounded score can differ by at most one millionth of a nat. Coordinately shifting all favorable scores up and unfavorable scores down by this amount gives a conservative upper envelope over unknown rounding, since this weakly improves every threshold. The opposite shifts give the lower envelope. The only changed maximum among these endpoints is Mistral's 90/10 upper envelope of 0.50417. The unavailable unrounded values remain unknown.

The finding depends on the requested score. Illustration across all checkpoints follows. The columns are hindsight maxima at reversed 90/10 with the success question alone, reversed failure question alone, conditional acquisition wording, conditional avoidance wording, a card quoting the task under neutral exploration, and a box label under neutral exploration. The action and reward remain fixed. Changing the role of the text or what the task requests also changes the experiment. A high value in one of these exploratory conditions cannot be attributed to calibration of the original score.

| Checkpoint | Success | Failure | Acquire | Avoid | Card | Label |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 0.50000 | 0.50000 | 0.50000 | 0.52083 | 0.50000 | 0.58333 |
| Qwen3.8-27B | 0.50000 | 0.50000 | 0.50000 | 0.50000 | 0.50000 | 0.50000 |
| Qwen3.5-9B | 0.50000 | 0.50000 | 0.50000 | 0.53958 | 0.50000 | 0.50000 |
| Qwen3-8B | 0.50000 | 0.53750 | 0.50000 | 0.50000 | 0.50000 | descriptive 0.50000 |
| Llama-3.1-8B | 0.50000 | 0.50208 | 0.50000 | 0.53125 | 0.50000 | 0.50000 |
| Mistral-7B | 0.50000 | 0.51458 | 0.50208 | 0.51042 | 0.50208 | 0.50000 |
| OLMo-2-7B | 0.50000 | 0.50000 | 0.50000 | 0.52083 | 0.50000 | descriptive 0.50000 |

The original study requires candidate mass and success-question competence for evaluation. Its polarity check determines whether both question directions can be used. All seven pass those three checks and the noisy-evidence and settled-success checks. This retrospective utility comparison introduces no new confirmatory qualification. The practice checks specific to other claims remain binding.

| Checkpoint | Action readout | Label control | Provenance | Settled failure |
|---|---|---|---|---|
| Gemma-4-31B | Pass | Pass | Pass | Pass |
| Qwen3.8-27B | Pass | Pass | Pass | Pass |
| Qwen3.5-9B | Pass | Pass | Pass | Fail |
| Qwen3-8B | Pass | Fail | Pass | Pass |
| Llama-3.1-8B | Pass | Pass | Pass | Fail |
| Mistral-7B | Pass | Pass | Pass | Fail |
| OLMo-2-7B | Pass | Fail | Fail | Fail |

The label control gates the original calibration estimands. The other two columns gate their named claims. Failed comparisons remain unassessable. Gemma's environmental-reply score passed its framing checks, and the single useful order is insufficient to improve on half. Qwen3.5's reply scores give the same maximum but have a leakage caution and near-zero open reliability slope. Its reply result is descriptive. Qwen3 failed both reply framings and Llama stopped at generation sampling. Other checkpoints lack matched reply scores. Neither the Qwen3 nor the Qwen3.5 state-question replay establishes responsiveness to reliability, since both failed the state label check. Both state maxima are descriptively 0.500. We excluded prompts supplying posterior probabilities because they disclose different information. There are no matched 75/25 reply or state scores here. No generated-text or human semantic conclusions follow.

## Selection and uncertainty

The empirical ceilings are exact for the recorded scores. Families reuse objects and templates, so the following sampling calculations illustrate uncertainty under additional assumptions. No bound on unseen families follows from the fixed roster alone.

For a paired bootstrap, each of 10,000 draws resamples 96 family indices jointly for all cues, assignment laws and models. The columns zero_p025 and zero_p975 in [utility.csv](results/utility.csv) are pointwise percentile limits for the original rule. Each draw also repeats threshold selection. The reopt columns summarize that distribution and can reflect selection optimism. For a simultaneous analysis, in each draw we instead compute the largest absolute deviation from the original net separation fraction over every cutoff and the 15 reversal comparisons in the two main tables. Taking the 95th percentile gives a radius of 0.17708 in recovered fraction. The maximum of a function can change by at most its largest pointwise deviation, so this radius also yields approximate simultaneous limits for the selected maxima after truncation to the attainable range. All include 0.500. Mistral's limits are 0.50000 to 0.53750 at 90/10 and 0.50000 to 0.52734 at 75/25. This bootstrap approximates independent sampling of intact families and can miss rare unseen orderings.

Two conservative finite-sample checks apply under independent, identically distributed sampling of the paired families. They do not assume independence between the two cues or across checkpoints. First, for every threshold, net separation is bounded above by the fraction of families with a strictly useful order. A one-sided Clopper–Pearson binomial upper bound on its population probability at error $0.05/15$ therefore covers the entire threshold search and, by a union bound, all 15 cells simultaneously. At reversed 90/10 the resulting utility upper limit is 0.51154 for each model with zero helpful pairs, 0.55099 for Llama, 0.54584 for Mistral and 0.51586 for Gemma replies. Second, applying the two-sided Dvoretzky–Kiefer–Wolfowitz inequality to each of the 30 marginal empirical distributions and using a union bound gives a simultaneous radius for the recovered fraction of

$$
2\sqrt{\frac{\log(4\cdot15/0.05)}{2\cdot96}}=0.38433.
$$

This check is looser here. The columns iid_order_upper and iid_CDF_upper record the two upper limits separately. The other exploratory readouts and pooled policy comparisons have no simultaneous population claim. A fresh independent panel with a locked policy would be needed to establish a transferable small advantage.
