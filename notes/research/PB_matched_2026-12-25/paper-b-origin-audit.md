# What the training manipulations already establish

This review uses the published analyses and an independent recomputation of selected existing readings. Every task contrast below compares the line naming the queried object with the line naming the other object. The neutral reference is “explore the house.” Model contrasts are differences of those task contrasts. The planner tests compare the matching task directly with neutral. Reported probabilities concern the specified success and failure replies. A difference between finite model log odds on impossible events is a diagnostic. The exact event probability is zero and its exact log odds are undefined as a finite target.

## Settled outcomes

B2 trained OLMo 2 1B with 12 paired seeds. B7Bt trained OLMo 2 7B with six paired seeds and recalibrated its learning rate. Both used the same probes and averaged the uninformative and informative worlds within each seed. The privileged player could see the layout. Replay kept the action sequence and drew a new layout. A second comparator used exactly the information available to the learner.

| Model and settled event | Privileged minus replay, nats (95% interval) | Privileged shifts from neutral, matching / other | Replay shifts from neutral, matching / other |
|---|---:|---:|---:|
| OLMo 2 1B, failed retry | 2.311 [1.759, 2.863] | 2.603 / 0.257 | 0.162 / 0.127 |
| OLMo 2 1B, locked | 2.800 [2.622, 2.978] | 3.152 / 0.084 | 0.284 / 0.016 |
| OLMo 2 1B, carried | −4.419 [−5.237, −3.601] | −3.898 / 0.637 | −0.092 / 0.023 |
| OLMo 2 7B, failed retry | 2.300 [2.008, 2.592] | 2.484 / −0.070 | 0.252 / −0.002 |
| OLMo 2 7B, locked | 1.844 [1.565, 2.123] | 1.964 / 0.061 | 0.194 / 0.135 |
| OLMo 2 7B, carried | −0.685 [−0.851, −0.519] | −1.051 / −0.099 | −0.198 / 0.069 |

Only failed retries satisfy the frozen spread criteria. The models read the earlier failed action under neutral. They did not adequately register lock reports. The carried effect reverses sign. The 7B exposure-matched control retains 97% of the retry effect. Matching the rare retry count addresses one exposure explanation. Other changes to training histories and labels remain. On 7B, improved recognition moves predictions away from the decision boundary. Retry decisions change on 3–6% of probes versus 29–37% at 1B despite comparable log-odds contrasts. Sources are 40b2c4a4 and cd481a1d under notes/research/B2_results.md and B7Bt_results.md. The neutral splits in this table are descriptive arithmetic on those same rows.

## Reversing the data association

DR held the observable probability of each action at one in 24 while varying its dependence on hidden success. The symbolic Transformer learned a slope of 0.859 [0.837, 0.882] against the exact uncertain-outcome excess. Its strongly anti-informed arm reversed the effect to −1.93 nats. The OLMo 2 1B platform failed the competence gate and is not assessable. In DR3, Qwen3-1.7B-Base learned a slope of 0.896 [0.872, 0.921] over 23 seeds and reversed to −1.864 nats. The retry slope was 0.245, yet strongly anti-informed minus uncoupled retries averaged −0.032 nats, inside the frozen equivalence band. The exposure discriminator did not separate transfer from exposure. The treatment changes conditional outcome frequency by construction. It cannot identify an internal source representation. Sources are 40b2c4a4 and 4338ea0e under notes/research/DR_results.md and DR3_results.md.

## Mixtures and history discrimination

OLMo 2 1B learned 0.299 [0.255, 0.343] and 0.442 [0.392, 0.493] of the full excess at 5% and 10% privileged episodes, respectively. Theory predicted 0.308 and 0.428. With both players exploring 50% instead of 20% of the time, the 10% result fell to 0.259 [0.235, 0.283], against 0.264 predicted. The paired difference was 0.183 [0.120, 0.247]. These ratios share pure runs or paired random draws. Subtraction cancels the legitimate gap and common errors may cancel again in the ratio. The program audit's additive forecast advantage over a history-length mean was −0.0130 squared nats [−0.0614, 0.0353] with equal world weights and simultaneous intervals. Its advantage over stepwise mixing and zero survives adjustment. The length comparison is unresolved. A new matched-history forecast should discriminate sources conditional on evidence, keep the pure-arm levels, and test individual changes with paired training seeds. Sources are 2c2cd64e, 58dff249 and d058eb5e under notes/research/theory_lowdose_results.md, PB_E3A_results.md and program_audit_2026-12-23/training_results.md, including the latter's neutral splits.

## Correction and the evaluation target

In TG the Qwen3-1.7B-Base model learned 0.89 of the exact mirrored association when the other object was coupled and 0.81 when the task object was coupled. On the informative world, the descriptive crossover already exists. Excess expected log loss in nats against the privileged logger was 0.0178 for ordinary training, 0.2568 for exact weighting and 0.2641 for uncoupled training. Against a same-information actor the corresponding losses were 0.1918, 0.0198 and 0.0127 on those same aligned take queries. The frozen average margins pass. Proportional scaling explains the apparent post hoc uncertain-outcome repair. The loss is normalized within batch and effective sample share falls from 0.90 to 0.56. Source 2c2cd64e, notes/research/PB_AN_analysis/TG/TG_metrics.json, secondary.qwen, kl_on and kl_off, plus TG_design.md and TG_results.md.

PB-COR used 26 paired seeds of a symbolic Transformer. Exact weights, clipped exact weights and estimated hidden-layout weights separately passed the original five-part criterion, removing 78%, 71% and 67% of inappropriate dependence and retaining 90%, 89% and 90% of justified dependence. The original estimates solve two equations using two category means. Improvement against separately scaling takes and looks was only 0.009, 0.012 and 0.016. Post hoc neutral-only divergence increased from 0.032 to 0.060, 0.050 and 0.052. No deployable condition passed. Tagged 10% clean mixing lost some legitimate dependence. On the informative world the unclipped effective sample fraction across the six steps was 0.526, 0.244, 0.097, 0.032, 0.012 and 0.006. Neutral settled discrimination fell from 0.88 to 0.77. Information-gathering regret improved by 2.33 points while total regret worsened by 1.95. A causal variance diagnosis still needs controls matching data and optimizer exposure. Source 367d890c, notes/research/PB_COR_analysis/metrics.json, primary, weights and plan, and PB_COR_results.md sections 4–6.

## Language-model scale and planning

The authoritative LM results are at **b64f560b**, notes/research/LM_analysis/LM_metrics.json and neutral_splits.json. The released analysis is also available on the research/LM-scale branch. This study uses 93 new training runs, nine rescorings and 148 reused runs. The learned fraction compares two extreme conditions, so it differs from the five-dose regression. Shifts below are matching and other log odds relative to neutral in the uninformative world. The cost is additional expected success lost from showing the task after informed versus uncoupled training.

| Model | Paired seeds | Learned fraction | Informed shifts | Anti-informed shifts | Extra cost, points |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 16 | 0.897 | 1.248 / −0.070 | −1.846 / 0.007 | 2.501 |
| Qwen3-8B | 6 | 0.938 | 1.407 / −0.050 | −1.826 / 0.034 | 3.245 |
| Qwen3-14B | 4 | 0.946 | 1.415 / −0.103 | −1.798 / 0.030 | 3.086 |
| OLMo 2 7B | 4 | 0.919 | 1.317 / −0.135 | −1.817 / −0.018 | 3.757 |

The last two rows are descriptive and lack weighting arms. In Qwen3-8B the privileged-minus-replay failed-retry effect was 1.606 nats and 0.0325 in probability. Informative-world weighting reduced the task gap on sighted probes by 0.935 nats, with matching / other shifts moving from 1.151 / 0.055 to 0.218 / 0.057. Unsighted shifts changed from 2.567 / 0.037 to 0.772 / −0.005 versus 0.749 / 0.073 for uncoupled training. Weighted minus uncoupled averaged 0.101 nats with 90% interval [−0.054, 0.256]. The upper endpoint exceeds 0.24. Retention remains unproven. The size comparison of selectivity improved, yet both sizes' absolute intervals include zero. Three-seed early checkpoints and nine adapter rescorings do not isolate size, convergence or precision. Median row differences under rescoring were approximately 0.08 nats and could reach 1.015, despite mean shifts under 0.015.

DR3p already shows 37.9 percentage points of additional premature commitment and 2.50 points of extra regret for informed Qwen3-1.7B training with its primary planner. The anti-informed deferral contrast remains unresolved. W8e isolates settled predictions in an otherwise exact planner, costing 4.91 points on OLMo 2 1B and 2.02 points on 7B. Both deployed upper bounds were below one point. The 7B phase was restored after seeing the 1B result. Sources bc9a32a6 and 661f7015, notes/research/DR3p_results.md and W8e_results.md. A further planner test needs a predicted change at a decision boundary under the training treatment and a comparator for lost neutral competence.

## Independent arithmetic

Run from the main project root using the existing virtual environment. The two standalone scripts need the adjacent private archive and the local Git object database, respectively. The first independently subtracts full success and failure log likelihoods, matches three roles by probe, and verifies the B2 probe digest, every balanced category count and every selected uncertain-panel count. It checks all twelve published settled means and intervals against the two archived primary metrics files and four published mixture estimates to their reported precision. The second reconstructs all five Qwen3-8B primary estimates and the retention interval from per-run metrics and regret components. Both passed. The saved JSON includes the descriptive neutral splits. These checks reuse released endpoints solely for reproduction. They provide no new population or model outcomes.

```sh
.venv/bin/python notes/research/PB_matched_2026-12-25/reproduction/paper-b-origin-reproduce.py
.venv/bin/python notes/research/PB_matched_2026-12-25/reproduction/paper-b-origin-lm.py
```
