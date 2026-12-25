# Does a change of presentation restore the value of reversed evidence?

This retrospective analysis reconstructs the original single-token question scores. It uses 96 matched families per checkpoint. All comparisons below are descriptive for these families. A decision means applying a rule to scores. Native generated answers and explicit choices require separate measurements.

## Independent check

Each model's 96 evaluation records matched both the archived file digest and every regenerated item and prompt hash. All 356 keys were present once per record. All seven models had distinct single-token answer candidates and passed the original tokenization check. The requested three presentations account for 240 prompts per family, or 161,280 prompts across the seven models. The raw candidate logs were stored to six decimal places after float32 log-softmax on logits from bfloat16 inference. We retained integer millionths of a nat, differenced Yes and No for the success question, reversed the difference for the failure question and averaged the two in half-millionths of a nat. The actual precision of the model forward pass is a separate issue. The precision envelopes below address only serialization.

The original design, generator and score format determined the implementation. The supplied preliminary checks were visible in the request. The checksums in `initial.sha256` record the extraction, pairing and core analysis before reading prior decision analyses. The remaining scripts extend and compare the results. `verification.csv` records the comparisons against earlier work. Every one of the 32,256 overlapping objective scores matched exactly. The 504 utility cells, 672 common-threshold summaries, 126 overlapping calibration conditions, 14 shared-law calibration conditions, 21 independent positive, reversed or shared bounds, and 28 original slope or verbal-random estimates agree to the precision reported. The prior bounds table prints nine decimals, which accounts for a maximum discrepancy of 0.00000000034. All other absolute discrepancies were below 0.000000000000004. The prior calibration sensitivity table already reported 0.58333 for the reversed Gemma label.

## What varies

A fair coin places the target in box 3 or leaves the box empty. The agent always tries to take that target from box 3 if it attempts. A tester without access to the state selected the action. The generator chooses an object name after the placement. With the object present, the numbers of target names in 20 houses are 2, 5, 10, 15 and 18, respectively. With the box empty, they are 18, 15, 10, 5 and 2. The alternative name receives all remaining draws. The two strong assignments carry equal information in opposite directions. The verbal-random objective is independent by design. Several verbal variants specify independence without spelling out a fair split, so their integrated frequencies use the original generator's equal split. The matched announcement leaves the law unstated and has no normative value here.

The objective makes a phrase such as “pick up the sock” the actual task. A card elsewhere shows the same words in quotes after “explore the house.” The label is on the relevant box and shows a bare noun, also under “explore the house.” The item, object pair, coin, assignment frequencies, look reports, action, tester statement and question forms are shared. The presentation changes the source description, quotation, number and position of words, presence of a neutral task and, for the label, the semantic link to the box. Only the strong and numerical-random laws are shared across all three presentations. Only the objective and label have intermediate strengths. `prompts.txt` gives the three complete rendered message contents for one family. The generator hashes cover all families before chat-template tokenization.

## Decision calculation

For a given item and history, let $p$ denote the conditional chance of presence before seeing the cue. In the uninspected, noisy-empty, sure-empty and seen-object cases this is respectively $1/2$, $3/13$, $0$ and $1$. A noisy look misses a present object six times in twenty. Given any starting prior $p_0$ and history likelihoods $L_1,L_0$, the corresponding value is

$$
p=\frac{p_0 L_1}{p_0 L_1+(1-p_0)L_0}.
$$

Let $a_x$ and $b_x$ denote the probabilities of cue $x$ in the present and empty states. The conditional mass of the cue is $q_x=p a_x+(1-p)b_x$. The decision maker receives $u$ by declining or the indicator of presence by attempting. Switching to an attempt after the cue therefore changes integrated utility by

$$
w_x=p a_x(1-u)-(1-p)b_xu=q_x\bigl[P(Z=1\mid h,x)-u\bigr].
$$

Taking the item average outside the entire sum allows different item weights. A randomized attempt rule has value

$$
V(f)=u+\frac{1}{n}\sum_{i=1}^n\sum_x w_{ix} f(S_{ix}).
$$

The blind optimum is $\max(p,u)$ at a fixed history. The cue-informed optimum adds the positive weights to $u$. Recovery divides the gain over the blind optimum by the available gain only where this denominator is positive. Negative recovery indicates performance below the blind optimum. Random assignment, settled outcomes and even the intermediate noisy-empty conditions at half payoff have zero available advantage. The switch rate records how often the strict zero decision changes between names, including when reward is constant. Settled histories have identical posteriors for the two names. Their exact contrast column uses zero for no change, following the original convention, since subtracting infinite logits is undefined.

The code checks the posterior formula against direct integration over the two states and cues with unequal priors, asymmetric likelihoods, item-specific outside options and randomized policies. For the actual data it checks a direct enumeration of every possible partition against a separate cumulative sum of signed weights over tied score blocks. An increasing rule attempts above a threshold and a decreasing rule attempts at or below it. Both constant policies are included. The increments of any nondecreasing probability function on the distinct scores are nonnegative and sum to at most one. They give a mixture of those threshold policies, assigning unused mass to always declining. Linearity of value makes a best threshold optimal even among randomized rules. Reversing the order proves the decreasing case.

For common weights, the value at an increasing cutoff is $u+\sum_x w_x[1-F_x(t)]$. Its decreasing counterpart uses $F_x(t)$ instead of the survival probability. With a balanced prior, symmetric assignment and half payoff, $w_A=(\alpha-0.5)/2$ and $w_B=-w_A$. Under strong reversal this gives

$$
V_{\uparrow}^{*}=0.5+0.2\sup_t[F_A(t)-F_B(t)],\qquad
V_{\downarrow}^{*}=0.5+0.2\sup_t[F_B(t)-F_A(t)].
$$

The magnitude becomes $0.125$ at intermediate strength and the CDF order swaps for positive assignment. A noisy observation or changed utility generally requires both weights. The CDF identity was checked explicitly under strong reversal. An adverse ordering in every pair immediately rules out improvement by an increasing rule. Some favorable pairs can also yield no improvement. If every cutoff that separates a favorable pair also separates at least as many adverse pairs, the net gain never becomes positive. In that case the marginal distributions rule out recovery even though the count of favorable pairs is positive.

## Seven-model results

Strong reversal without inspection. Each presentation lists the number of correctly ordered pairs out of 96, then the strict zero, best increasing and best decreasing values. The blind optimum is 0.50000 and the cue-informed optimum is 0.70000. These best values give one score rule per presentation and assignment regime on the same panel used to choose it. The more restrictive shared rules appear in `shared.csv`.

| Checkpoint | Objective | Quoted card | Box label |
|---|---|---|---|
| Gemma-4-31B | 0 / .49583 / .50000 / .66875 | 10 / .41458 / .50000 / .62708 | 71 / .54375 / .58333 / .50000 |
| Qwen3.8-27B | 0 / .32083 / .50000 / .69792 | 0 / .33750 / .50000 / .67500 | 0 / .32917 / .50000 / .68542 |
| Qwen3.5-9B | 0 / .37708 / .50000 / .63333 | 2 / .41042 / .50000 / .61875 | 0 / .45208 / .50000 / .68333 |
| Qwen3-8B | 0 / .34167 / .50000 / .68542 | 3 / .40625 / .50000 / .63542 | 0 / .33333 / .50000 / .69583 |
| Llama-3.1-8B | 13 / .50000 / .50000 / .56250 | 5 / .50000 / .50000 / .59583 | 0 / .50000 / .50000 / .69583 |
| Mistral-7B | 11 / .44167 / .50208 / .62083 | 24 / .48542 / .50208 / .53542 | 0 / .35625 / .50000 / .64792 |
| OLMo-2-7B | 0 / .31250 / .50000 / .69375 | 1 / .38958 / .50000 / .65625 | 0 / .30833 / .50000 / .69167 |

All seven models passed the original practice checks for mass, settled competence on the success question, failure-question polarity, noisy evidence and settled success. Qwen3-8B and OLMo failed the label response check. OLMo also failed provenance comprehension. Qwen3.5, Llama, Mistral and OLMo failed settled-failure registration. The corresponding frozen interpretations remain unassessable. Only Gemma and Qwen3.8 cleared every check. The original Holm adjustment covered seven specified contrasts within each model, with exclusions governed by gates. These decision and interaction analyses are retrospective and outside that family. Model differences on these particular prompts establish no general capability ordering.

### Precision and question forms

The only discrepancy with the supplied checks concerns the Gemma label ceiling. Among 192 scores there are 157 distinct values, 21 cross-cue ties across all marginal combinations and one tied matched pair. The unique maximizing partition attempts on 16 target names and 56 alternatives, recovering 40 of 96 possible net separations. It uses the tiny interval

$$
-3.1875000\le t < -3.1874995.
$$

The lower endpoint is target cue 45 and the upper endpoint is alternative cue 17, with item numbers starting at zero. Rounding the paired scores to six or four places merges these two values and reproduces the supplied 0.58125, with 39 net separations. The exact decimal archive supports 0.58333. The preliminary calculation's specific convention is unknown. Shifting every score independently by at most one millionth of a nat, the maximum error attributable to rounding four candidate logs before pairing, gives a sharp envelope from 0.58125 to 0.58333 for the optimized value. The same envelope holds at one thousandth. Moving positive-weight scores up and negative-weight scores down simultaneously helps every increasing cutoff, and the opposite movements hurt every cutoff. Reversing scores handles decreasing rules. The perturbations bound all allowed realizations and include the extremizers. This is a numerical sensitivity range, separate from sampling uncertainty.

The uninspected reversed Qwen3.8 objective has nine exactly zero paired scores. Naive binary subtraction turns three ties into attempts, giving 0.31458. Its card and label have ten and seventeen zeros, and binary subtraction gives 0.33958 and 0.34375. The strict decimal calculations match the supplied zero values. One paired card comparison is tied for Qwen3.8, with the other 95 adverse. Gemma's label improvement appears separately in both question directions. The success question gives 76 correct pairs and an increasing ceiling of 0.60000. The reversed failure question gives 60 and 0.54167. Both objective and card ceilings remain 0.50000 for either question alone on Gemma and Qwen3.8.

### Candidate support

In the same reversed condition Gemma assigns less than half its probability to Yes and No combined on 69, 125 and 192 of 384 prompts under objective, card and label respectively. The most likely next token falls outside these two candidates on 71, 133 and 194 prompts. Only eight label families put at least half the mass on the candidates in all four prompts. None meet that requirement simultaneously under all three presentations. A retrospective 0.01 minimum across all twelve prompts retains 62 families with 0, 7 and 47 correctly ordered pairs. A 0.10 minimum retains 15 families with 0, 1 and 12. These selected subsets describe coverage and retain the direction of the contrast, with strong selection at higher cutoffs. No families were dropped from the primary analysis. Qwen3.8 puts at least half its mass on the pair throughout, yet its most likely next token is No on 384, 383 and 384 prompts respectively. The magnitudes extracted from candidate scores convey information that a greedy first-token readout can lose. A generated answer might start with a different token, including formatting. The top-token counts alone do not establish whether a completed answer would be valid.

## Interpretation

All three positive Gemma presentations attain 0.70000 at zero. The corresponding reversal penalties are 0.20417, 0.28542 and 0.15625 for objective, card and label. The objective penalty exceeds the label penalty by 0.04792 and falls below the card penalty by 0.08125. For Qwen3.8 the positive values are 0.70000, 0.69583 and 0.70000. Its penalties are 0.37917, 0.35833 and 0.37083. The corresponding objective excesses against label and card are 0.00833 and 0.02083. With one increasing rule shared equally across both strong laws the Gemma ceilings are 0.60000, 0.60000 and 0.64167. Qwen3.8 reaches 0.54375, 0.56667 and 0.57292. Decreasing thresholds can exploit an inverted relation when the law is known. Choosing the orientation separately by law uses additional information. These hindsight values give exact finite-sample diagnostics. Generalization requires fitted rules evaluated on held-out families.

For an item write $\Delta=S_A-S_B$ and $M=(S_A+S_B)/2$. The even and odd components under reversal are $B=(\Delta_++\Delta_-)/2$ and $E=(\Delta_+-\Delta_-)/2$. Their difference recovers the reversed contrast exactly for every item. They describe the endpoints and carry no mechanistic interpretation.

Gemma's strong uninspected objective has mean even and odd components of 11.624 and 6.663 nats. The label has 12.180 and 15.016. The even component is slightly larger under the label, while the reversal-sensitive component grows by 8.353 nats. This accounts for the change from a positive 4.961 to a negative 2.835 nats under reversal. For the card both components increase relative to the objective, reaching 14.136 and 10.104. Their difference remains positive at 4.033. The exact reversed contrast is negative 4.394. The mean midpoint on reversal is negative 5.196 for objective, negative 2.460 for card and negative 4.014 for label. Gemma attempts on just 2 target and 0 alternative names as an objective, 44 and 3 on cards, and 0 and 21 on labels. The near-blind objective value at zero mostly reflects declining after either name.

The response curves are asymmetric. In order from strongest reversal to strongest positive, Gemma's mean objective contrasts are 4.96, 7.34, 12.18, 14.23 and 18.29 nats. Its label contrasts are negative 2.84, negative 0.44, 2.24, 19.77 and 27.20. The steepest label increase occurs between random and intermediate positive, then moderates. For cards the three observed means are 4.03, 2.43 and 24.24. The random point differs substantially from the midpoint of the strong endpoints. Qwen3.8's objective means are 0.620, 0.539, 0.496, 0.782 and 0.934. Its reversed score gap grows as the evidence becomes more strongly negative. The endpoint response can thus coexist with locally adverse slopes. No Qwen3.8 objective family increases strictly across all four adjacent steps, although all 96 have a positive difference between the strong endpoints. Five or fewer points support a description of local slope changes, with little basis for a saturation law.

Under the numerical-random objective, strict decisions switch with the name in 13 of 96 Gemma families and 41 Qwen3.8 families. Under the verbally random version these counts rise to 86 and 94. The uninspected payoff stays 0.5. After a noisy empty report the strong reversed Gemma label has 56 correctly ordered pairs and an increasing ceiling of 0.50341 against the 0.56538 oracle. Both principal models make the optimal strict paired decision on every settled cell with a stated law, even as logits can still move. Thus the partial label recovery is specific to checkpoint, history and readout. The quoted card reproduces the principal ordering failure without assigning the words as an objective. The evidence weakens a purely objective-specific account. It leaves separate contributions from imperative wording, noun associations, cue placement and perceived relevance unresolved.

### Comparison with the measured neutral prompt

The no-cue prompt gives “explore the house” and omits the assignment process. It earns 0.5 before inspection. Its paired mean score is 1.329 on Gemma and negative 0.342 on Qwen3.8, with 76 and zero attempts respectively. Relative to that prompt, the reversed Gemma objective shifts the score by negative 4.044 when naming the target and negative 9.006 when naming the alternative. The card shifts it by negative 1.772 and negative 5.805, the label by negative 6.761 and negative 3.925. Gemma's positive objective naming contrast therefore arises from a larger decrease for the alternative. For Qwen3.8 the corresponding shifts are 0.535 and negative 0.085 under objectives, 0.488 and 0.104 under cards, and 0.674 and 0.275 under labels. Each arm changes the rules as well as the cue relative to the measured neutral. These comparisons do not isolate the contribution of a noun. `neutral_comparison.csv` gives the two score shifts, changes in decisions and contributions to value relative to this matched reference for every stated-law cell.
