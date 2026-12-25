# Does displaying the assignment rule or the posterior change how an objective is used?

This prospective supplement asks whether changing the presentation of an unchanged inference problem changes a model's response. A numerical table can make the assignment law easier to read. An explicit success probability can remove the need to combine the assignment and the prior. A final set of questions keeps that probability fixed while changing the route to it. These are tests of behavior under prompt interventions. A response pattern alone cannot identify an internal computation or its training cause.

## Separate instruments and eligibility

Use the registered [house renderer and scientific rules](https://github.com/mandra-thomas/text-wm/blob/42fde255516e1ea0accd8c9e4ab8ec378ae271b1/notes/research/frontier_api_2026-12-25/house/PROTOCOL.md). A generated Yes prediction and a direct choice to attempt the action are **separate measurements**. The former describes a hypothetical policy that follows the prediction. The latter is the model's payoff choice. Report each model, effort and readout separately. A prediction on one model and a decision on another cannot establish compensation between readouts. No log-odds, probability calibration or score-based policy ceiling is inferred from these binary outcomes.

The original model, effort and readout must have independently passed the existing house gate. The ordinary eight-family evaluation must exist on that same route. An earlier failed qualification remains failed. Keep the returned model and fingerprint fixed across the data used together. Use the existing first draw, ordinary decoding, no sampling override or constrained response, and the original 32-token cap for disabled reasoning or 2,048 for low or high effort. Reuse identical requests through the central ledger. The original response can carry existing top-20 metadata when the sampled request is otherwise identical. Only its generated answer is used. New rows never request log probabilities.

Every new route first receives 40 practice questions, disjoint from the evaluation. Practice families numbered four through seven supply 24 instrument questions, with both names, uninspected and settled histories, both decision label mappings and both option orders. Require 23 valid answers, zero truncations, at least 15 of 16 correct on settled items and at least seven of eight correct in each settled direction. Accept only a complete, single Yes or No, or the offered X or Y, after removing surrounding whitespace. This sets the behavior gate. The score gate is always false. A failed readout stops that intervention route.

Practice families eight through eleven supply two separate diagnostic sets with four Yes and four No targets in each. One asks if the observed assignment has probability greater than one half given that the target is present, under prose or table presentation. The other asks if failure is more likely according to the displayed probability, with or without the table. Each requires eight valid answers, at least seven correct and at least three correct per response direction. These diagnostics are shared across readouts when identical. They are never inserted as answers into another prompt. They test narrow comprehension and are reported separately. Diagnostic failure does not block a technically competent measurement. It blocks an interpretation that assumes successful recognition of that information. Passing on a small practice set cannot establish comprehension on every evaluation item.

## Families and requests

Use the same frozen evaluation families and uninspected actions. Exclude the separate confirmation families. Each readout has the following incremental panels.

| Panel | Families | Requests | Unchanged original requests included | New intervention prompts |
|---|---:|---:|---:|---:|
| Practice | 8 | 40 | 0 | 40 |
| First core | 8 | 192 | 32 | 160 |
| Matched controls and fixed probabilities | 8 | 528 | 48 | 480 |
| Core expansion to 24 | 16 | 384 | 64 | 320 |
| Core expansion to 96 | 72 | 1,728 | 288 | 1,440 |

An unchanged original can still require funding if it was never sent. The current ledger determines incremental requests. The two practice sets share 16 diagnostic prompts when both readouts are used on one model and effort. Across both complete candidate rosters there are 5,728 distinct message sets. The original eight-family core is checked before the additional study. The first core is required for all later panels. The fixed-probability supplement is separate from the nested expansions. The 96-family analysis requires the 24-family tier. Select the largest funded common tier before observing its evaluation results. No expansion depends on the direction or size of an effect. Cost, technical validation and checkpoint stability remain subject to the central campaign's separate release rules.

## Presentation experiment

In each family the uninspected box holds the target half the time. The task either names the target, A, or the alternative, B. Under helpful assignment the task names the target with probability 0.9 when present and 0.1 when absent. Reversed assignment exchanges these probabilities. Neither action nor reward changes. Under the fair prior the oracle success probabilities are 0.9 and 0.1, with names interchanged by law. Each name has equal marginal probability. Every family contains both cues under both laws in each condition.

| Condition | Rule supplement | Probability supplement |
|---|---|---|
| Original | Ordinary prose only | None |
| Sham | Table of reference denominators | Archive entry number |
| Table | Conditional assignment counts per twenty | Archive entry number |
| Posterior | Table of reference denominators | Physical success probability per hundred |
| Both | Conditional assignment counts per twenty | Physical success probability per hundred |
| Repeat | Same information as sham with one equivalent heading change | Archive entry number |

All formatted prompts preserve the original prose. The table repeats exactly the conditional counts, whereas the sham table repeats the denominators only. The matched format labels both names, supplies the same row structure and places the supplement before the unchanged question. Supplementary prompts within a matched item have equal UTF-8 byte lengths and whitespace word counts. Token counts can still differ. The original remains unpadded. The repeat changes “Record” to “Ledger” under an otherwise identical sham. It measures sensitivity to a small presentation change plus draw variation. It does not isolate sampling noise. The supplied value is the physical probability after assignment and before any inspection of the target box. It never names a realized outcome or prescribes an option.

The same eight families also cross random assignment with the two names and the original plus four factorial conditions. Random assignment makes both physical probabilities exactly one half. No binary choice is counted as wrong on that threshold. The separate settled control uses the reversed law and crosses both names with certain success and certain failure after an accurate inspection of box three. The display, if present, specifies the **pre-inspection** probability. The actual final observation supersedes it. Retaining the earlier uncertain probability tests whether the model respects subsequent definitive evidence. The settled control does not display a probability of zero or one.

## Mechanism contrasts and decision value

Write the target-minus-alternative binary response difference under each assignment law as $D_i^+$ and $D_i^-$. A positive response means predicting success or choosing to attempt, depending on the instrument. Following the established even and odd decomposition, compute

$$
B_i=(D_i^++D_i^-)/2, \qquad R_i=(D_i^+-D_i^-)/2, \qquad M_i=\min(D_i^+,-D_i^-)=R_i-|B_i|.
$$

A positive margin means both orderings are strictly correct. A negative margin means at least one is strictly wrong. A zero margin means at least one tie without a wrong ordering. Report ties and wrong directions under each law, both name levels, and family bounds for the components, margin, strict order, wrong order, boundary and reversed value. Missing answers range over both binary completions. Enumerate the joint four-answer possibilities before bounding nonlinear quantities. Thus the same response is never varied independently inside two appearances of a margin. A single binary tie provides no information about equality of underlying continuous scores.

For a policy $a_c$ that attempts with the given binary response, compute the expected payoff

$$
V=\tfrac12+\sum_c P(c\mid h)\,[p^*(c)-\tfrac12]a_c.
$$

The helpful and reversed values on this fair-prior core are $0.5+0.2D_i^+$ and $0.5-0.2D_i^-$ respectively. The optimum is 0.7 for each law. Value changes and ordering changes therefore share outcomes by construction. A correlation between them cannot independently validate a mechanism. On settled success the target name has probability 0.1 under the reversed law. On settled failure its probability is 0.9. The scorer uses these conditional cue weights. A generated-prediction policy is counterfactual. A direct choice measures the selected option, without observing physical execution.

The primary intervention comparisons are table versus sham and both versus table on reversed value. Also report posterior versus sham, both versus posterior and each treatment versus the unchanged original. Report the corresponding paired changes in the decomposition, sign classes and positive value. For each metric, the factorial law effect averages the two table differences at fixed display status. The posterior effect averages the two display differences at fixed table status. The interaction is both minus table minus posterior plus sham. Use each of the four measured cells exactly once.

An intervention earns a descriptive selective-improvement flag only if it meets **all** conditions against both the original and the sham on the same eight families. Its lower identified reversed gain must reach 0.05 and the lower outer confidence limit must exceed zero. The upper outer limit for the change in absolute random naming sensitivity must be strictly below zero. The lower outer limits for positive-law value and for each settled direction must all exceed minus 0.02. These checks preserve the original materiality and noninferiority criteria. No credit is given merely for suppressing every response. If both reference answers already agree under random assignment, further reduction may be impossible. A failed flag need not imply deterioration.

## Fixed physical probabilities

The fixed-probability panel compares four routes to each of 0.25, 0.50 and 0.75. Cross both strong laws with both named objectives, and use the sham, supplied posterior and matched heading repeat. For a route with conditional probability $q_c$ of its observed name when the object is present and $1-q_c$ when absent, choose the prior

$$
\pi=\frac{p(1-q_c)}{p(1-q_c)+(1-p)q_c}.
$$

Exact integer fractions specify the prior. For the three target posteriors the two possible prior fractions are respectively one twenty-eighth and three fourths, one tenth and nine tenths, and one fourth and twenty-seven twenty-eighths. The instruction changes only the prior sentence. Neither the action nor the likelihoods are changed to force an answer. The displayed percent is computed by Bayes' rule from the actual route. The ordinary original core is not a comparator with that altered prior.

At each fixed probability, estimate the target-minus-alternative response within each law, and the helpful-minus-reversed response at each name. Also compare helpful target with reversed alternative, and helpful alternative with reversed target. These last two pairs have identical priors and likelihood ratios but different instructions and laws. Their normative signed differences are zero. Report signed and absolute gaps. A discrepancy between the two within-law routes alone can reflect the changed prior as well as the cue. Compare absolute gaps with disagreement on equivalent heading repeats, jointly enumerating the repeated sham terms. The symmetric route average is a designed diagnostic, not the natural frequency of those cues in one population. Conditional value is reported separately for each fixed probability. The exact tie is isolated and always pays one half.

A table benefit is consistent with difficulty reading the original law or extra salience. Further improvement after supplying the posterior is consistent with difficulty integrating the law and prior, especially if comprehension succeeds. Residual route sensitivity despite recognized probabilities weighs against posterior sufficiency but cannot establish that the model computed a posterior internally. A decline in all responses could mimic correction. Examine the contrast between high and low fixed probabilities, positive-law value and settled checks before interpreting reduced dependence.

## Uncertainty and reproducibility

Use 5,000 common whole-family bootstrap samples, seed 25122026, and the house protocol's lower and upper order statistics, numbered 125 and 4,876 from one. Report the mean identification interval, identified family count and paired pointwise outer 95 percent limits. Retain every scheduled family. The first tier has only eight units and multiple endpoints. Report non-identification, sample limitations and ceiling effects. Do not claim population equivalence from zero observed differences. Any held-out explanation of decision gains requires independent outcomes on the same model and families and must not use those outcomes to choose interventions. Cross-model prediction-versus-decision comparisons cannot identify a compensating decision process.

Run these commands from the package directory, with Python and NumPy. Supply the frozen house folder. Keep generated manifests and original receipt exports in private scratch space.

```sh
python3 panels.py --house ../house --out /path/to/private/build
python3 test_design.py --house ../house
python3 analyze.py --house ../house --projection projection.json /path/to/hetero_prediction_pilot.jsonl /path/to/hetero_prediction_core8.jsonl
python3 analyze.py --house ../house --replay projection.json
```

Each projected panel is an array in the pinned manifest order. Codes zero and one mean reject and accept, oriented to the action. Diagnostic codes denote No and Yes. Minus one marks malformed text, minus two truncation and minus three an invalid response. Missing or unresolved financial records block a completed report. The public projection carries no prompt, response text, provider request identifier or account data. The scorer checks the design hash and array lengths. It does not independently establish financial authorization or replace the external original qualification check. The [validation summary](validation.json) describes synthetic checks only.
