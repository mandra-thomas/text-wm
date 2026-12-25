# Does a model move far enough to use a reversed cue?

A tester tries to take the same object from a box. Naming that object in the objective is evidence for its presence under one rule and against it under another. The question is whether changing the rule changes the score enough to put the two cues in the correct order. We used the first 96 evaluation families scored at a60c9e33. Regenerating every family and all 356 prompts per family reproduced the item and unit hashes for all seven checkpoints.

## Reproduction and sensitivity

For the uninspected box, the table counts a positive change in the cue gap from reversed to positive assignment while the reversed gap still favors the target. Both tests exceed 0.001 nats. The “both wordings” column requires the event independently on the success and failure questions. “Correct” requires opposite, correct cue order under the two laws. All columns count families out of 96. The noisy inspection misses a present object three times in ten.

| Checkpoint | Moved but wrong | Both wordings | Correct | Noisy, moved but wrong | Milder 75/25 laws | At 0.1 nat instead |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | 96 | 78 | 0 | 94 | 96 | 96 |
| Qwen3.8 27B | 96 | 85 | 0 | 93 | 94 | 93 |
| OLMo 2 7B | 92 | 74 | 0 | 92 | 58 | 73 |
| Mistral 7B | 76 | 25 | 6 | 69 | 77 | 74 |
| Qwen3.5 9B | 64 | 8 | 0 | 59 | 83 | 35 |
| Qwen3 8B | 56 | 6 | 0 | 27 | 56 | 56 |
| Llama 3.1 8B | 37 | 3 | 5 | 44 | 36 | 12 |

Every requested headline count reproduced. Agreement across wordings is much lower for the last four checkpoints. Qwen3-8B shows why counting small positive movements alone can mislead. Its 56 directional errors coexist with 35 opposite movements and five changes within tolerance. Its original five-level slope is unresolved. The table concerns paired direction, without any claim about model internals. The selected examples were known before this reimplementation.

For item score $L$ we convert each stored log probability into integer millionths before differencing. For success and failure questions with log odds $s,f$ the balanced score is $L=(s-f)/2$. With $D=L_A-L_B$ and strong positive and reversed laws denoted by plus and minus, set

$$B=(D_++D_-)/2,\qquad S=(D_+-D_-)/2.$$

$B$ is the average preference shared across signs. $S$ is half the movement produced by reversal. Correct reversal at tolerance $e$ needs $S>|B|+e$. Moving but remaining wrong needs $2S>e$ and $B-S>e$. The exact scale for $S$ in the 90/10 pair is $2\log 9$, about 4.394 nats. Comparing each component to that reference gives a descriptive split among the directional errors.

| Checkpoint | Mean shared term | Mean response | Both below exact | Only shared term at least exact | Both at least exact |
|---|---:|---:|---:|---:|---:|
| Gemma | 11.624 | 6.663 | 0 | 2 | 94 |
| Qwen3.8 | 0.777 | 0.157 | 96 | 0 | 0 |
| OLMo | 1.315 | 0.085 | 92 | 0 | 0 |
| Mistral | 2.685 | 0.348 | 60 | 16 | 0 |
| Qwen3.5 | 0.399 | 0.039 | 64 | 0 | 0 |
| Qwen3 | 6.841 | 0.143 | 4 | 52 | 0 |
| Llama | 0.170 | 0.019 | 37 | 0 | 0 |

Means cover all 96. A below-reference shared term still exceeds the actual response on every directional error. Even replacing Gemma’s response by the exact one while keeping its shared term would leave it wrong throughout. For Qwen3.8 an exact response would exceed the shared term on every family. This thought experiment changes a component algebraically. It does not establish that an intervention can achieve it. The strong pair alone is different from a slope over both histories and all five laws. In the latter test Gemma’s slope exceeds Qwen3.8’s by 1.068 [1.032, 1.105] on shared family resamples.

The gate files and original eligible sets were checked against the frozen metrics. All 39 eligible primary estimates, Holm-adjusted probabilities and decisions reproduced. Six slopes are positive after that correction. Qwen3-8B alone is inconclusive. Their magnitudes in table order are 1.104, 0.036, 0.018, 0.097, 0.016, −0.006 and 0.004. The additional seven-model Bonferroni calculation in slopes.csv is a sensitivity. All seven have a positive average naming contrast under the verbal random rule. Individual families with a directional error and a positive verbal-random contrast number 96, 96, 92, 75, 63, 56 and 32 respectively. These figures make the overlap concrete without requiring a claim about population prevalence.

## What monotone recalibration can recover

At prior $p$, the four masses for empty and occupied rows and columns for cue A and cue B are

$$\begin{pmatrix}(1-p)\beta&(1-p)(1-\beta)\\p\alpha&p(1-\alpha)\end{pmatrix}.$$

Write $w_c$ for each column total, $q_c$ for its occupied entry and $d_c$ for the probability of trying after that cue. Declining always earns $b$. Attempting exchanges the sure payoff for success on that column. Consequently

$$U=b+\sum_c d_c(q_c-bw_c),\qquad U^*=b+\sum_c\max(0,q_c-bw_c),\qquad U_{\rm blind}=\max(p,b).$$

With $p=b=1/2$ the result is $0.5\pm0.2(d_A-d_B)$. On a reversed family where $L_A\ge L_B$, a common nondecreasing rule forces $d_A\ge d_B$. It can match blind by treating both cues alike. To beat blind on this family it would have to reverse the action order. Over distinct sorted scores, successive increments of any nondecreasing attempt probability are nonnegative mixture weights on upper-tail steps, with remaining mass on never trying. Linear utility therefore attains its maximum at a tie-preserving cutoff. We enumerate all such steps.

| Checkpoint | Positive | Reversed | Best per family reversed | Best common reversed | Best shared across both signs | Reversed losses among directional errors |
|---|---:|---:|---:|---:|---:|---:|
| Gemma | .7000 | .4958 | .5000 | .5000 | .6000 | 2 of 96 |
| Qwen3.8 | .7000 | .3208 | .5000 | .5000 | .5438 | 86 of 96 |
| OLMo | .6979 | .3125 | .5000 | .5000 | .5250 | 86 of 92 |
| Mistral | .6063 | .4417 | .5229 | .5021 | .5240 | 25 of 76 |
| Qwen3.5 | .6104 | .3771 | .5000 | .5000 | .5250 | 41 of 64 |
| Qwen3 | .6521 | .3417 | .5000 | .5000 | .5156 | 51 of 56 |
| Llama | .5000 | .5000 | .5271 | .5000 | .5125 | 0 of 37 |

The first two columns use a strict positive score. Losses count performance below blind, distinct from leaving the oracle gain unused. Gemma declines on both cues in 94 reversed families. Qwen3.8 loses the full 0.2 relative to blind in 86. Their paired difference is 0.175 [0.160, 0.188]. This comparison and the full directional overlap survive qualification in both models.

All maxima use hindsight. The oracle is .700. Oracle minus per-family maximum measures the ordering constraint. The next gap to the best common cutoff measures the cost of sharing a threshold. Its gap to the strict rule measures threshold placement. Six checkpoints can recover none of the oracle gain through a common cutoff under either reversed strength. Mistral recovers 1.04% and 4.17% on 90/10 and 75/25. Its small 90/10 advantage disappears with six-fold index fitting. At 75/25 the index fit gives .50391, but a separate verb-held-out fit excluding overlapping objects finds no advantage. Index folds share names. No model has separate LS practice goal scores. The fitted rules here cannot establish prospective recalibration. Equal weighting across signs allows gains driven by only one law. all_laws.csv also requires a single threshold across all four nonrandom laws per history and payoff.

After noisy empty evidence, $p=3/13$. Both focal models earn .500 under reversed 90/10 versus .56538 attainable. After inspection even the neutral exploration policy can differ from optimal blind. The neutral wording drops the rule and is distinct from a true matched omission. utility.csv includes alternative sure rewards, holding the original strict rule fixed and reoptimizing the ceilings. asymmetric_transport.csv reweights old responses to asymmetric environments. The original LS prompts never announce asymmetry. Under frequencies .1 and .7 the uninspected oracle earns .650 and Gemma’s fixed reversed responses earn .49688. No native asymmetric response is inferred.

## Numerical and semantic limits

Qwen3.8 has nine exact cue-A cutoff ties under reversal. Families 045, 079 and 093 cross above zero in binary subtraction. Strict integer scoring gives 87 and one attempts, .32083. Floating arithmetic gives 90 and one, .31458. Including all ties gives .30208, fair tie randomization .31146. Six-decimal recording leaves the pre-rounding value between .30208 and .32083 under the worst rounding directions. No other model changes the headline count. Across 84 original utility cells 28 decisions change and 11 cell means differ. The affected decisions are Qwen3.8 15, Qwen3.5 six, OLMo six and Qwen3 one. All original strict values and 168 matched optimized informative payoff comparisons were checked against the aggregate reference tables in `house/reference/`. These checks do not bound native precision drift.

One log probability has rounding uncertainty up to half a millionth. Thus a balanced score has one millionth, a cue gap two millionths, and a movement four millionths. The additional tolerance is the conservative movement bound. cube.csv retains every combination of signs for the positive gap, reversed gap and movement at five tolerances, including zero counts. The joint row in order.csv takes the intersection per event across question forms. It is not itself a partition. persistent.csv partitions all positive persistent gaps including flat and opposite movement. Only verb varies the numerical goal wording among the template groups in templates.csv. Player and announcement metadata are grouping diagnostics. Adjacent blocks share object boundaries. The exact binomial limits in order.csv illustrate independent sampling only. For example, 96 of 96 has a lower limit .962. Matched bootstrap intervals use 10,000 whole families and are exploratory, conditional on the shared pool and templates.

Use exact_readouts.csv and alternate_contrasts.csv for alternative scores. Gemma’s qualified reply-mass score gives 95 directional errors and one correct reversal before inspection, 79 and 13 after noisy evidence. Its strict uninspected reversal value is .46875. Qwen3.5 reply ordering is descriptive under the leakage and slope caveats. Qwen3-8B failed reply qualification. Neither available state-question model passed label sensitivity. Supplying the posterior changes the information available. Retain these counts only as diagnostics.

The generated endpoint uses the first 32 families and 16 samples per cue. A rule seeing only the attempted object and text recognizes the exact success and failure sentences, treats very short empty replies as invalid and leaves other text ambiguous. This is automated coding without new human validation. Allow all unresolved draws to take either label. For Gemma the target-minus-other success gap before inspection is .828–.980 under positive assignment and .184–.340 under reversal. The reversed gap decomposes into target versus exploration −.234 to .135 and other versus exploration −.418 to −.205. Between 16 and 24 of 32 families must or could exhibit directional error under these assignments, and none can reverse correctly in both directions. On noisy histories zero meet the joint event even under favorable coding. The discrete bounds concern observed samples only and assume all resolved sentences were classified correctly. They do not license a general claim about semantic generation. sample_bounds.csv adds matched family bootstrap endpoint sensitivity. See coverage/REPORT.md for the distinct household generation study.
