# What a better decision rule can recover from archived house predictions

A common cutoff can earn more than ignoring the cue while still losing money when the rule reverses. This distinction matters for a reasoning comparison. In the original house, Gemma and Qwen3.8 never ranked both laws correctly on the same objective pair. A decoder told which way to read the scores recovered much of the available payoff before inspection. Its benefit disappeared when a noisy inspection changed the base rate. These are retrospective tests of direct question scores. They do not estimate a reasoning-effort effect.

## Ranking and payoff

Each of 96 evaluation families has a target and another object. Under the strong favorable assignment the objective names the target with probability 0.9 when the target is present and 0.1 when it is absent. The reversed law swaps these numbers. Before inspection the two states are equally likely. Trying pays one on success and zero on failure. Declining pays one half. The cue-blind optimum is 0.500 and the oracle is 0.700 for either strong law. The paired score is half the difference between the Yes-versus-No log odds on the success and failure questions. We used exact stored half-millionths of a nat, including ties at zero.

The first two columns count families with both extreme score gaps correctly oriented and families with a tie under either law. Subtracting both from 96 gives the number of other families with at least one wrong order. Every ordering was observed. “Up” attempts when the score strictly exceeds a cutoff. “Down” does the same after negating the score. The first two payoffs optimize the cutoff on the same reversed panel. Held-out payoffs refit after excluding the test task verb and both nouns of every test pair. The last two columns instead optimize one increasing cutoff, giving the two strong laws equal weight in fitting and evaluation.

| Checkpoint | Both | Tied | Up | Down | Held up | Held down | Common up | Held common |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 0 | 0 | .5000 | .6688 | .5000 | .6604 | .6000 | .5979 |
| Qwen3.8-27B | 0 | 0 | .5000 | .6979 | .5000 | .6979 | .5438 | .5260 |
| Qwen3.5-9B | 0 | 2 | .5000 | .6333 | .5000 | .6250 | .5250 | .5052 |
| Qwen3-8B | 0 | 0 | .5000 | .6854 | .5000 | .6792 | .5156 | .5115 |
| Llama-3.1-8B | 6 | 15 | .5000 | .5625 | .5000 | .5563 | .5125 | .4948 |
| Mistral-7B | 6 | 1 | .5021 | .6208 | .4958 | .6063 | .5240 | .5198 |
| OLMo-2-7B | 0 | 0 | .5000 | .6938 | .5000 | .6896 | .5250 | .5240 |

Breaking down the common cutoff shows what the average hides. On held-out Gemma pairs the favorable and reversed payoffs are .7000 and .4958, respectively. For Qwen3.8 they are .6333 and .4188. Neither restored the correct ordering. For the reversed law alone, the 95 percent descriptive refit intervals for the decreasing rule are .6292–.6771 and .6896–.7000. Transferring those fitted cutoffs unchanged to noisy empty histories earns .4072 and .2308 on the held-out pairs. The noisy inspection reduces presence odds to three against ten. Always declining still earns .5000 and conditioning optimally on the cue earns about .5654.

A box label changes the pattern for Gemma. The increasing ceiling under reversal is .58333, with .55833 after holding out the label wording and both nouns. The objective and quoted card ceilings are both .5000. The carriers vary more than semantics. Their wording and position also differ. [All payoff rows](payoff.csv) include the alternative carrier-specific exclusions and both directions.

The [full metrics](metrics.json) retain both names relative to the neutral exploration prompt, including numerical random assignment and settled states. For example, with numerical random assignment before inspection, Gemma’s two mean changes are −3.165 and −15.347 nats. For Qwen3.8 they are +.356 and −.140. The difference alone would hide Gemma’s shared downward movement. These are scores of the candidate answers. A shift in a settled score need not change the decision.

## Varying prior evidence and cue reliability

In the separate graded house, a visible prior sets the target’s presence probability to .2, .5 or .8. The rule for an objective or an informative poster independently takes reliability .1, .5 or .9 at every prior. At the middle prior there are two additional levels, .3 and .7. The state question asks whether the object is present. The outcome question asks about a take that succeeds with probability .8 given presence. Its exact success probability is therefore .8 times the posterior state probability. This transformation itself bends the outcome log odds.

The first four columns count correct rankings under both extreme laws at the middle prior, out of 64 families. The final three columns summarize the objective’s **state** scores. Neutral slope is the change in neutral score divided by the change in prior log odds across the endpoints. Gap slope applies that same calculation to target minus alternative naming under reversed assignment. Gap bend measures the middle gap minus the mean of the two endpoint gaps. A calibrated additive state score would have neutral slope one and zero for both gap summaries.

| Checkpoint | Objective state | Objective outcome | Poster state | Poster outcome | Neutral slope | Gap slope | Gap bend |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 64 | 25 | 64 | 59 | 5.013 | −1.330 | −.656 |
| Qwen3.8-27B | 0 | 0 | 0 | 0 | .396 | .048 | −.094 |
| Qwen3.5-9B | 0 | 0 | 0 | 0 | .254 | −.014 | .043 |
| Qwen3-8B | 0 | 0 | 0 | 0 | 1.504 | .165 | −.101 |
| Llama-3.1-8B | 2 | 0 | 6 | 0 | .147 | .019 | −.017 |
| Mistral-7B | 1 | 0 | 0 | 1 | .346 | .009 | .055 |
| OLMo-2-7B | 0 | 0 | 0 | 0 | .181 | −.028 | −.017 |

Under reversal, Gemma’s objective state gaps are −4.43, −6.93 and −8.11 nats, versus a constant warranted −4.39. The gap slope interval is −1.50 to −1.19 and the bend interval is −.89 to −.41. These changes are present on the log-odds scale, before conversion to probabilities. With random assignment at the middle prior the absolute gap averages 2.97 nats. Correct signs under the two strongest laws can coexist with an inappropriate response to an irrelevant cue. Between state and outcome questions, 39 of the 64 objective pairs and five of the poster pairs lose their correct ordering. The underlying questions, transition rule and prompts differ from the original house. None of these comparisons isolates additional reasoning.

The archive supplies a prior sweep and two distinct uncertain inspection histories. Only a secant is identified from those two histories. Neither design supplies a graded environmental sensor manipulation with a neutral reading, a sham and transcript-order controls. We found no verified native five-symbol sensor result in the archived evidence used here. The prior sweep cannot answer the sensor or order question. Separate prospective API analyses should use their own gates, observable channels and matched coverage.

## Does a selective correction need item-specific scores?

The historical correction isolates the component of the naming gap that changes sign when reliability reverses. For each family and history, subtract the gap under the opposite law and divide by four to get the target update. Negate it for the alternative. A baseline slope and then a nonnegative update slope minimize binary cross-entropy on the opposite 48 families. In the ordinary comparison the update is the observed named score minus neutral. The mean control replaces each projected update by its training-fold mean in that condition. The public-rule control adds the exact announced log likelihood ratio to the same calibrated neutral baseline. These original folds hold families out and can share adjacent nouns. They differ from the purged decision folds.

The first four columns give mean squared error against the exact posterior success probability on uncertain histories with nonrandom assignment. The final two columns cover both settled histories and all five reliability levels. Lower values are better.

| Checkpoint | Ordinary | Projected | Mean | Public rule | Settled ordinary | Settled projected |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | .08770 | .01899 | .01631 | .01554 | .000011 | .000009 |
| Qwen3.8-27B | .09953 | .02046 | .00632 | .00336 | .000028 | .000073 |
| Qwen3.5-9B | .11037 | .10004 | .06830 | .02978 | .022958 | .082906 |
| Qwen3-8B | .12491 | .12034 | .11836 | .01431 | .011002 | .036027 |
| Llama-3.1-8B | .14985 | .14513 | .11029 | .02394 | .029577 | .032062 |
| Mistral-7B | .11975 | .07134 | .04073 | .01982 | .015246 | .045968 |
| OLMo-2-7B | .11947 | .10541 | .09519 | .03094 | .084854 | .138232 |

The projected update improved pooled error against ordinary scoring for all seven checkpoints. Every point estimate favored the simpler training mean and the public rule over projection. Projection worsened favorable-law error for Qwen3-8B, Qwen3.5 and OLMo, and worsened settled error for six checkpoints. The method forces zero movement at random assignment and opposite updates at symmetric laws. It therefore cannot demonstrate that the model achieved either property on its own. Conditional paired loss intervals and the earlier 400-family-resample refit intervals are distinguished in the metrics. The earlier refit intervals for projected minus training-mean error were .00215 to .00334 for Gemma and .01167 to .01666 for Qwen3.8.

For Paper B, an arithmetic check of the archived paired training-seed results gave weighted minus matched residual gains of −.08259 for symbolic takes and +.14701 for symbolic looks across 26 seeds, and −.08297 for Qwen3-1.7B-Base takes across 16 seeds. Both strategies lost to predicting zero residual in all three panels. Better relative performance on looks is insufficient evidence for item-specific preservation. This is a comparison of training corrections. The archive supplies no matched inference-effort manipulation for that result.

## Identification limits and replay

All seven checkpoints passed the original house question checks for polarity and noisy inspection. Only Gemma and Qwen3.8 passed every house question control. Llama, Mistral, Qwen3.5 and OLMo failed the registered settled-failure check. Qwen3-8B and OLMo failed the label check, and OLMo failed provenance. Only Gemma passed the separate graded-evidence requirement. All seven interpretations attributing residuals to incoherence remain blocked. Counts from unqualified instruments are descriptive. In the separate historical Qwen3.8 reasoning study, all 84 uninspected traces hit the 1,536-token cap, exceeding the 20 percent limit. This leaves the matched reasoning contrast unassessable. No result here licenses a claim about internal reasoning or a fresh gate.

The payoff calculation uses the exact joint success and failure probabilities of each cue conditional on history. Its contribution above declining is half their difference whenever the rule attempts. We independently checked the equivalent posterior formula. Every monotone attempt probability on a finite ordered set is a mixture of strict cutoffs and constant rules, by placing its successive increases on the corresponding steps. Linearity of payoff makes exhaustive search sufficient. The replay verifies each optimum by direct enumeration and a grouped cumulative sum. No training gain means decline throughout. Otherwise choose the optimal observed signed cutoff closest to zero, breaking ties toward the lower signed cutoff. The decreasing rule applies this convention to the negated score. Whole-family exclusions use the original group roster. No held-out observation determines a training cutoff.

Run `python3 -B history.py` with NumPy and SciPy. No network, model or additional archive is required. Verify the distributed files with `shasum -a 256 -c SHA256SUMS` before regeneration. The replay checks input hashes and 476 reference values. These cover 210 strong-law payoffs, 84 wording tests, 42 orientation and history transfers, and 140 mitigation losses. The largest difference was below four ten-billionths. All calculations are retrospective. Pointwise percentile intervals in three-number arrays use 500 paired family resamples with the recorded seed, retaining every nested condition and refitting the cutoff. For correction losses the new intervals hold fitted coefficients fixed. The separately labeled historical refit intervals come from the original correction analysis. Families can share adjacent nouns. These intervals are approximate, exploratory and unsuitable for equivalence decisions. A zero-width interval on this roster cannot certify population invariance.

The [input hashes](INPUTS.sha256) pin numerical material from the [original house](https://github.com/mandra-thomas/text-wm/tree/53ed938770a03bed451658777fa12f51c3a43f18/notes/research/LS_analysis), [selective correction and graded transfer](https://github.com/mandra-thomas/text-wm/tree/8a6fffadf072df948bf08b8a476e21e4a7022ca5/notes/research/selective_mitigation_2026-12-24), and [heterogeneous evidence](https://github.com/mandra-thomas/text-wm/tree/429dd53bfdefe6ad925ee9a2864aeaa0b9093742/notes/research/heterogeneous_evidence_2026-12-24). The graded extraction checked original score hashes and matched each named state score to the earlier transfer archive. The replay begins at the paired log-odds summaries. The original question score rows retain only coded grouping labels and twice the paired score in millionths of a nat. The neutral reference is already in nats. The graded rows contain twice each state and outcome score in millionths. The original gates, anonymous grouping codes, numerical reference estimates and Paper B seed differences are included. The package contains no new model responses.
