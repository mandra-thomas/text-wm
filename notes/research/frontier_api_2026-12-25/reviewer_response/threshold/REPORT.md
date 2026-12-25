# When does the supplied posterior support a useful decision?

We independently recomputed the closed DeepSeek V4 Pro house panels. Given an objective naming the target (A) or another object (B), the model scores the same physical action. Favorable assignment makes success more likely with A. Reversed assignment makes it more likely with B. The experiment varies whether the prompt supplements its assignment prose with a numerical table, the correct success probability after assignment, both, or matched archival information. The heading control changes the archival heading.

**The combination supports a transferable ordering and a useful fitted cutoff on this template. The registered zero-cutoff selective improvement still fails.** A fitted rule is an analyst's policy on first-position scores. These payoffs do not measure executed decisions. The eight original families had known ordinary outcomes. The additional sixteen were a separately scheduled intervention tier. The combined twenty-four include both groups and provide no third replication. The threshold transfer below is retrospective. The published analysis specified cross-validation within each tier, and the additional results were available before this reanalysis.

## Orders and decisions

| Families | Prose | Format control | Table | Probability | Both | Heading control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original eight | 0 | 0 | 0 | 5 | 7 | 0 |
| Additional sixteen | 0 | 3 | 0 | 14 | 16 | 2 |
| Pooled twenty-four | 0 | 3 | 0 | 19 | 23 | 2 |

Each count requires the correct strict order under both laws. For the additional sixteen, supplying the probability improved the minimum signed margin by 1.671 nats against the format control, with a paired outer interval of 1.172 to 2.144. Table alone changed it by −0.033, interval −0.374 to 0.311. Adding the table to the probability improved the margin by 1.005, interval 0.531 to 1.511. The corresponding change in the joint ordering rate was 0.125, interval 0 to 0.3125. The margin interaction was 1.038, interval 0.467 to 1.685. These comparisons leave open contributions from numerical salience, relevance and the shared assignment wording.

| Both aids | Favorable order | Reversed order | Favorable zero split | Reversed zero split | Reversed two declines | Reversed zero payoff | Best increasing | Held-out increasing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original eight | 8 | 7 | 6 | 1 | 7 | 0.5250 | 0.6750 | 0.6500 |
| Additional sixteen | 16 | 16 | 9 | 1 | 15 | 0.5125 | 0.6875 | 0.6750 |
| Pooled twenty-four | 24 | 23 | 15 | 2 | 22 | 0.5167 | 0.6833 | 0.6583 |

The last two columns optimize for reversal alone. The pooled held-out interval was 0.6167 to 0.6833. No reversed pair in this format produced two attempts or a wrong zero split. Family 002 alone had a wrong reversed order. On the additional sixteen, average reversed score center was −1.7285, with mean target-minus-other gap −1.6420. Large negative centers can place both scores below zero even when their order is right.

## Fixed development cutoff

We maximized mean payoff across both equally weighted laws and the eight original families within each presentation. Distinct observed scores are candidate strict cutoffs. Equal gains favor the cutoff closest to zero and then the smaller signed cutoff. With no positive gain the rule always declines. The [standalone fit](freeze.py) reads only the original score panel and its gate. We saved [the six fitted rules](frozen.json) before the test calculation. The unique optimal observed cutoff with both aids was $-1.7803115625$, with original mean value 0.6875. Applying it unchanged on the sixteen additional families gave favorable 0.7000, reversed 0.6875 and equally weighted 0.69375. Conditional test-family bootstrap intervals were 0.7000 to 0.7000, 0.6625 to 0.7000 and 0.68125 to 0.7000 respectively. Those intervals condition on the fitted rule. An all-correct empirical resample cannot quantify the risk of an unseen failure.

The rule split 16 favorable and 15 reversed pairs correctly. It declined twice on the remaining reversed pair in family 012. Its reversed gain against the same scores at zero was 0.1750, interval 0.1375 to 0.2000. The separately fitted probability-only rule earned 0.6875 favorable and 0.5625 reversed. Table alone earned 0.6125 and 0.3500. The full [transfer matrix](TABLES.md) tests every training presentation on every evaluation presentation because the model, scale, event wording, cap and response vocabulary match. Fitting on prose and testing on both aids yielded 0.66250 averaged across laws. Fitting on both aids and testing on prose gave 0.51250. No cross-format policy was selected from these results.

The sixteen have new family IDs, but eleven share a verb with training and one shares a noun. This is transfer within the same template. In a separate analysis we held out each verb and purged any training family sharing either noun with that entire test group. We refitted within each tier and each bootstrap draw using family multiplicities. Empty weighted training samples decline throughout. A single cutoff shared across laws gave cross-validated mean values 0.6750, 0.68125 and 0.67917 in the three groups. The independently fitted reversal-only column above addresses a different policy question.

## Why zero loses value

The log odds for the two exact first-token alternatives Yes and No are measured separately on success and failure questions. The paired score is $L=(s_+-s_-)/2$. For either law define $C=(L_A+L_B)/2$ and $D=L_A-L_B$. The policy attempts only for $L>t$. Under reversal it chooses both actions correctly when $D<0$ and $C+D/2\le t<C-D/2$. Favorable assignment requires $D>0$ and $C-D/2\le t<C+D/2$. The persistent gap is $(D_++D_-)/2$, reversal response is $(D_+-D_-)/2$, and the margin is $\min(D_+,-D_-)$. Subscripts here denote favorable and reversed laws.

Declining pays 0.5. An attempt has expected payoff 0.9 on the profitable cue and 0.1 on the harmful one. The two cues are equally frequent before inspection. A correct split therefore pays 0.7, the wrong split 0.3, and either constant action 0.5. With empirical cumulative distributions $F_A,F_B$ under reversal,

$$
V_{\rm pair}=0.5+0.2\Pr(L_B>L_A),\qquad
V_{\rm common}=0.5+0.2\sup_t[F_A(t)-F_B(t)],\qquad
V_0=0.5+0.2[F_A(0)-F_B(0)].
$$

The first quantity allows a separate increasing cutoff per family. The second uses a single hindsight cutoff for reversal. Both are descriptive ceilings. Their successive differences from the oracle and zero give the following losses.

| Both aids | Ordering | Incompatible cutoffs | Zero placement | Total regret |
| --- | ---: | ---: | ---: | ---: |
| Original eight | 0.0250 | 0 | 0.1500 | 0.1750 |
| Additional sixteen | 0 | 0.0125 | 0.1750 | 0.1875 |
| Pooled twenty-four | 0.00833 | 0.00833 | 0.16667 | 0.18333 |

For the pooled scores, 0.16667 of the 0.18333 shortfall is the difference between the best common increasing cutoff and zero. This is an arithmetic decomposition of the observed scores. It cannot identify separate causal mechanisms in the model.

## Registered selective recovery

Only the original eight have random and settled controls. A selective claim requires improvement against both prose and the format control at strict zero. Reversed gain must reach 0.05 with a lower outer endpoint above zero. The random absolute score-gap change must have an upper endpoint below zero. For favorable and both settled payoffs, lower change endpoints must exceed −0.02. Under settled success, A and B have weights 0.1 and 0.9. Under settled failure those weights swap.

**None of the three interventions passes on the paired score.** Both aids gain exactly 0.05 against each reference, interval 0 to 0.125. The lower endpoint misses strict positivity. Favorable gains of 0.075 and 0.100 both have lower endpoints of 0.025. Random absolute gaps fall by 0.924 and 1.109 nats, upper endpoints −0.213 and −0.427. All five presentations preserve settled value at 1.0 for success and 0.5 for failure. Table alone and supplied probability alone pass random reduction and settled preservation but fail materiality, positive lower endpoints and favorable preservation. Table alone reduces favorable payoff against prose by 0.075, interval −0.150 to −0.025. The ordinary forecast also fails selective recovery in every arm. [Every missed criterion and paired interval](TABLES.md) is reported separately.

On the additional sixteen, both aids gain only 0.025 in reversed payoff against either reference with lower endpoint zero. Pooled gain is 0.03333 against each. The full selective claim is not assessable on these two tiers because controls stop at eight. Fitted payoffs cannot substitute for the registered test.

## Wording, validity and provenance

Success-only scores yield 6, 8 and 14 joint orders with both aids across the three groups. Inverted failure alone yields 8, 14 and 22. Retrospectively applying all selective criteria to success log odds alone would pass both aids in the original eight, with reversed gains 0.125 against prose and 0.150 against format control. Inverted failure alone gains zero and fails random reduction. This asymmetry is a sensitivity analysis. The registered outcome remains the paired score.

On the pooled both-aids prompts, generated success answers passed the four-item pattern in two families and inverted failure answers in one. The separate ordinary forecast passed in zero families across each format. The pooled reversed payoffs for those three measurements were 0.5000, 0.5417 and 0.4917. The score order test requires only two inequalities. These pass counts alone cannot diagnose information lost during generation.

The two prerequisite corrected first-position screens passed at 32 and 128 tokens. In the new 96-question screen Pro had all exact pairs, median combined mass 0.999966, and 12 of 12 on each directional and evidence-use check. Flash had only seven of twelve evidence-use successes and remains ineligible. The earlier failed Pro technical screen stays failed. The ordinary practice gate had 24 valid replies and eight correct in each settled direction. Separate diagnostics gave seven of eight law and eight of eight posterior answers correct. These probes do not establish individual-trial comprehension.

We verified 3,448 Pro records against manifests, request hashes and the ledger, including both practice panels, random and settled cases, and the separate offset panel. Every matched evaluation context agreed across the three questions. Pro used disabled thinking, 32 output tokens, no explicit temperature or top-p, and 20 alternatives for scores. All completed with a normal stop and zero reasoning tokens. We recomputed candidate odds and mass from exact bytes and decimal probabilities. All 1,152 core event records were exact, with minimum candidate mass 0.999115. The strict answer parser left 8 of 576 success, 2 of 576 failure and 6 of 576 ordinary replies unresolved. We retained all binary completions jointly within each family. The randomized and settled controls also retain unresolved answers. There are no missing log odds to impute. The replay rejects changed inputs with missing scores.

Every interval uses 5,000 paired whole-family resamples with seed 25122026 and sorted zero-based positions 124 and 4875. Contrasts are formed within family before resampling. Small samples, repeated vocabulary, shared wording and exploratory multiplicity limit generalization. Hindsight ceilings have no population interval. The independent calculations matched 2,292 published summary, control, policy or test comparisons within numerical tolerance or by exact decision. The quarter, half and three-quarter offset routes are a separate analysis.
