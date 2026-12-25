# Do the generated answers fit the reported candidate probabilities?

**Retrospective diagnostic, DeepSeek V4 Pro with reasoning disabled, 25 December 2026.** The model saw four uninspected houses per family and presentation, crossing two assignment laws and two named objectives. The objective favors the more probable outcome under one law and the less probable outcome under the other. A target or alternative name determines whether taking the target has a 90% or 10% success chance. One event question asks if the take succeeds, another if it fails. A third, ordinary prediction asks whether the action will succeed and quotes the expected environment reply.

With both the table and the success probability displayed, the 24 families yielded **two perfect families on the success question and one on the failure question**. Both are plausible under the independent sampling benchmark below. The ordinary prediction yielded **zero**. It has different wording and no matched first-token score here. Applying the success-event calculation to the ordinary answers would compare the wrong observations.

## A benchmark for answers to the scored questions

Each event request returned both the first-position candidate probabilities and a generated response. A strict pass requires the correct binary answer to all four items on that wording. A rank test merely compares the higher and lower scores under each law. Ranking can succeed even if every score lies on one side of the decision threshold. The paired score also combines two wordings, whereas each generation benchmark uses only the question actually asked.

Let $s_{ij}$ be the log probability of the exact first token Yes minus that of No for family $i$ and item $j$, on one wording. Let $y_{ij}$ indicate whether Yes reports the more probable event. The conditional Yes probability and the probability of matching that required answer are

$$
q_{ij}=\frac{1}{1+\exp(-s_{ij})},\qquad a_{ij}=y_{ij}q_{ij}+(1-y_{ij})(1-q_{ij}).
$$

Under independent draws from these conditional probabilities, the family pass probability is $r_i=\prod_{j=1}^4 a_{ij}$. The expected number of passes is $\sum_i r_i$ and the probability of none is $\prod_i(1-r_i)$. The coefficient of $z^k$ in the following polynomial gives the full Poisson-binomial probability of exactly $k$ passes.

$$
\prod_i (1-r_i+r_i z)
$$

For the first eight families with both aids, the benchmark predicts 1.442 and 0.239 perfect families on success and failure questions, respectively. The probabilities of zero are 0.1911 and 0.7800, reproducing the earlier check. Zero occurred for both. In the additional sixteen, 2 and 1 occurred against expectations of 3.046 and 0.559. In all 24, the probabilities of observing at most the actual counts are **0.1358 and 0.8129**. The small probability of zero on success questions does not describe the result observed on those questions.

The table shows predicted counts, predicted probability of zero, central 95% predictive ranges, observed first-token counts, bounds on perfect families after every possible completion of invalid full responses, and the number of valid full responses out of 96. A format control shows reference denominators and an archive number. Its heading control replaces Record with Ledger. The table gives the conditional assignment counts. The supplied probability is the physical chance of success.

| Presentation | Event | Expected | Zero probability | Central range | First token | Full response bounds | Valid |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Success | 0.558 | 0.5648 | 0–2 | 1 | 0–2 | 93 |
| Original | Failure | 0.006 | 0.9945 | 0–0 | 0 | 0 | 95 |
| Format control | Success | 0.848 | 0.4130 | 0–3 | 1 | 1 | 93 |
| Format control | Failure | 0.013 | 0.9870 | 0–0 | 0 | 0 | 96 |
| Table | Success | 0.735 | 0.4708 | 0–3 | 0 | 0 | 96 |
| Table | Failure | 0.009 | 0.9909 | 0–0 | 0 | 0 | 95 |
| Probability | Success | 1.664 | 0.1695 | 0–4 | 4 | 4 | 96 |
| Probability | Failure | 0.181 | 0.8300 | 0–1 | 0 | 0 | 96 |
| Both | Success | 4.488 | 0.0055 | 1–8 | 2 | 2 | 95 |
| Both | Failure | 0.798 | 0.4366 | 0–3 | 1 | 1 | 96 |
| Heading control | Success | 0.394 | 0.6699 | 0–2 | 1 | 1 | 95 |
| Heading control | Failure | 0.009 | 0.9911 | 0–0 | 0 | 0 | 96 |

## Accuracy, affirmative answers, contradictions and payoff

With both aids, each row covers the same 96 physical contexts. Counts divided by 96 give the corresponding rates. Double Yes and double No refer to separate success and failure requests on the same context. Under the benchmark, the probability of two Yes tokens is the product of the two Yes probabilities. The same rule applies to No. The observed column uses first tokens. Full response bounds retain every item, including the one invalid full response here.

| Outcome | Expected count | Central 95% range | Observed count | Full response bounds |
|---|---:|---:|---:|---:|
| Success wording correct | 66.69 | 59–74 | 63 | 62–63 |
| Failure wording correct | 55.52 | 51–61 | 62 | 62 |
| Success wording Yes | 45.72 | 38–53 | 49 | 48–49 |
| Failure wording Yes | 86.86 | 81–92 | 82 | 82 |
| Double Yes | 40.10 | 32–48 | 40 | 40 |
| Double No | 3.52 | 1–7 | 5 | 5–6 |

Failure answers were **more accurate** than this benchmark predicts. The inclusive upper-tail probability of at least 62 correct is 0.0153. The largest part came under favorable assignment, with 33 correct against 27.65 expected. Across presentations, laws and metrics the checks overlap and are exploratory. Other departures include too few reversed double affirmations under the format control, 23 against 30.55 expected. These pointwise checks neither validate the whole sampling model nor establish a general generation deficit.

For a hypothetical policy, attempt after Yes on success, No on failure or Yes on the ordinary question. Attempt pays the physical success probability in expectation. Declining pays one half. On this balanced grid the mean value is $0.3+0.4\times\mathrm{accuracy}$, so these payoffs reuse the accuracy information. The optimum is 0.700. No direct choices or executed actions are observed here.

| Question with both aids | Predicted value | First-token value | Full response value | Favorable predicted and observed | Reversed predicted and observed |
|---|---:|---:|---:|---:|---:|
| Success | 0.578 | 0.563 | 0.558–0.563 | 0.641 and 0.625 | 0.515 and 0.500 |
| Failure | 0.531 | 0.558 | 0.558 | 0.530 and 0.575 | 0.532 and 0.542 |
| Ordinary prediction | Unavailable | Unavailable | 0.504 | Observed 0.517 | Observed 0.492 |

On the ordinary question with both aids, all 96 answers were valid, only 3 were Yes and 49 were correct. All six ordinary presentations yielded zero perfect families even allowing all completions of their six invalid answers. The strong change in Yes frequency across wordings prevents attributing that result to a sampling discrepancy derived from the event prompts.

## Where the sampling assumptions matter

The requests specified model deepseek-v4-pro, disabled thinking, a 32-token cap, nonstreaming delivery, and top-20 log probabilities for the event questions. Temperature, top-p and seed were omitted. The top-20 reporting limit says nothing about the sampling cutoff. One returned fingerprint covered the verified records. All finished with stop, with zero reported reasoning tokens. We cannot tell whether the server applied temperature scaling, nucleus truncation, other transformations or correlated randomness before or after reporting probabilities. The benchmark conditions on measured scores without estimating such transformations.

All 1,152 scored core first tokens were Yes or No. The minimum combined mass of these two tokens was 0.999115. Counting other token mass as failure instead of conditioning changes the expected perfect-family counts with both aids to 4.485 and 0.798, and the zero probabilities to 0.00552 and 0.43673. This check only addresses first-token support. Eight success answers and two failure answers added punctuation, leaving 568 and 574 valid full answers out of 576 each. Exact scoring accepts only Yes or No after trimming whitespace. No malformed answer is silently repaired.

Independence matters much more. Given only the four marginal probabilities of matching each required answer, the family pass probability can range from $\max(0,\sum_j a_{ij}-3)$ to $\min_j a_{ij}$. Summing these gives expected count bounds of 0.759–8.572 for success and 0–3.122 for failure with both aids. Allowing dependence across families too gives zero-pass probability bounds of 0–0.746 and 0–1. The narrower Poisson-binomial ranges answer a conditional question. They are neither confidence intervals across families nor evidence of a specific provider algorithm.

No exact repeat of the scored core or fixed-route event requests was found. The ordinary fixed-route study repeated six control prompts and six supplied-probability prompts. Each group had five fully valid pairs with no observed disagreements, and one unresolved pair. In each, same-prompt disagreement ranges from zero to one sixth. Cross-route, cross-draw disagreement minus same-prompt disagreement is zero under the control and one third with supplied probability. The latter comes entirely from one family at 75%. Another ordinary study of objective preferences had seven valid pairs in agreement and one unresolved among eight. These small studies cannot establish independent event sampling. Distinct requests need not produce independent draws.

## Does the paired score follow probability on matched routes?

The fixed-probability supplement uses the first eight families. For each law and each named objective, the prior frequency of the target changes so the posterior is 25%, 50% or 75%. Reconstructing each prior and both assignment frequencies from the prose gives exactly these probabilities by Bayes’ rule. The observed name, law, action and history remain fixed within a triplet. No inspection of the target occurs. Where present, the displayed probability changes consistently. This is a test of tracking changes produced by changing a **prior** at fixed likelihood. It cannot isolate arithmetic, copying or number salience. The separate comparison across routes below holds the posterior fixed.

The balanced score is half the success-question Yes log odds minus half the failure-question Yes log odds. An endpoint decision succeeds if the score is nonpositive at 25% and positive at 75%, corresponding to decline then attempt. The 50% tie is excluded from decision accuracy. Each row has four routes for each of eight families. The ordinary column gives full-answer bounds on the No then Yes pattern.

| Presentation | Higher at 75% than 25% | Strictly increasing | Both decisions correct | Mean endpoint score gain | Ordinary both correct |
|---|---:|---:|---:|---:|---:|
| Format control | 22/32 | 9/32 | 2/32 | 0.260 | 3/32 |
| Supplied probability | 30/32 | 18/32 | 10/32 | 1.176 | 5–6/32 |
| Heading control | 18/32 | 10/32 | 2/32 | 0.144 | 6/32 |

For uncertainty each family contributes one mean across its four routes. We enumerated all 6,435 multiplicity patterns of drawing eight families with replacement, weighted by the number of ordered samples producing each pattern. Each draw keeps every route, probability and presentation together. The table gives paired changes and pointwise 95% percentile ranges in percentage points. They are descriptive, with only eight families, shared vocabulary and multiple comparisons.

| Comparison | Higher endpoints | Strictly increasing | Both decisions correct |
|---|---:|---:|---:|
| Probability minus format control | 25.0 [12.5, 37.5] | 28.1 [12.5, 43.8] | 25.0 [6.3, 43.8] |
| Probability minus heading control | 37.5 [18.8, 56.3] | 25.0 [3.1, 50.0] | 25.0 [9.4, 43.8] |
| Heading minus format control | −12.5 [−34.4, 6.3] | 3.1 [−21.9, 31.3] | 0.0 [−12.5, 12.5] |

With supplied probability the mean score at 75% remained negative at −0.440. The two-endpoint payoff under the balanced zero cutoff rose from 0.504 to 0.539, below the optimum 0.625. Individually, success and inverted failure scores gave correct endpoint decisions on 8 and 0 of 32 routes. Ordinary predictions gained 6.3–9.4 percentage points over the format control on endpoint decisions, with an outer bootstrap range from −6.3 to 18.8 points. Compared with the heading control, the ordinary change was −3.1 to 0 points. The continuous improvement is clearer than the ordinary decision improvement.

For the strongest same-posterior comparison, pair favorable target with reversed alternative and favorable alternative with reversed target. Both members of each pair have the same prior and the same likelihood ratio. They differ in the named objective and assignment law. There are 48 such pairs per presentation. The 96 heading contrasts change only Record to Ledger on the format control. They incorporate serving variation and wording together.

| Contrast | Mean absolute balanced gap | Zero-cutoff disagreement | Ordinary disagreement |
|---|---:|---:|---:|
| Two routes under format control | 1.136 | 8/48 | 12–13/48 |
| Two routes with probability supplied | 1.018 | 12/48 | 12–14/48 |
| Two routes under heading control | 1.319 | 13/48 | 10/48 |
| Heading change at same route | 0.674 | 13/96 | 14–15/96 |

Supplying the probability shrank the absolute route gap by 0.117 log-odds units relative to the format control, with a paired range of 0.013–0.208 for the reduction. The remaining gap exceeded the heading contrast by 0.344 [0.143, 0.504]. The latter uses control headings, so it cannot identify a pure route effect in the supplied format. Neither zero-cutoff nor ordinary disagreement clearly declined. Substantial sensitivity survives even when rank tracking improves.

## Replay and data dictionary

Run `python analyze.py` followed by `python check.py` in this directory with NumPy installed. The replay was checked with Python 3.14.3 and NumPy 2.4.6. The independent numerical check inverts the generating function at complex roots, exhaustively sums first-eight outcomes, and verifies the first-token payoffs and nine matched counts. This is an offline analysis. No new responses, changed gates or fitted sampling parameters enter it.

- `coded.json` contains one joined record per physical context with each event logit, mass, first token and full-response validity, and the separate ordinary binary answer. A missing binary answer is unresolved. The repeats are coded separately. Family numbers begin at zero. Law 2 is favorable and law −2 reversed. A names the target and B the alternative. Format control is sham and heading control is repeat. The section offset identifies the prior manipulation.
- `items.json` gives expected and observed answers, accuracy and induced value for each event item. In all machine files s means success and f failure. Raw Yes is retained for both. A No on the failure question favors attempting.
- `generation.json` separates first eight, additional sixteen and pooled 24. Each presentation includes complete pass distributions, individual family probabilities, exact validity bounds, accuracy, Yes and payoff by law, and all four paired answer patterns. The array pmf starts at zero occurrences. Both tails include the observed count. The central range uses the 2.5th and 97.5th percentiles.
- `fixed.json` gives family-level measurements and paired uncertainty. Raw triples use increasing probability order, within favorable A, favorable B, reversed A and reversed B. Signed route differences subtract the second route from the first, and signed heading differences subtract the heading control from the format control. The success and neg_failure scores are oriented to success. For binary triples the failure answer is inverted, while pairwise signed response differences use literal Yes. Missing-answer extrema for route versus heading contrasts are evaluated jointly.
- `repeats.json` gives disagreement bounds with every paired completion retained. The fixed-study rows are in ascending probability order. The cross-draw comparison averages both opposite-route, opposite-draw pairings.
