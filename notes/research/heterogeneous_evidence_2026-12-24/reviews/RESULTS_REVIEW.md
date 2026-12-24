# Independent review of numerical results and scope, 24 December 2026

**Verdict.** The exploratory fixed-slope LS analysis and Paper B preservation diagnostic are supported. Keep the results separate. Neither evaluates a model learning how much to trust the issuer from examples. The new source fixture demonstrates that the proposed comparison has information beyond pooled counts. It contains no model scores. A technical qualification is justified. A broad independent confirmation is premature.

I examined the protocols, arrays, prior assessment at 8a6fffad and numerical outputs before reading the new results prose. I used independent arithmetic on archived predictions, including all three focal Paper B comparisons, and inspected the fitting and resampling routines. I did not independently rerun the bootstrap, conduct model inference or inspect reserved outcomes.

## Material issue found and resolved

The initial Paper B decision routine classified mathematical ties by a floating-point comparison with the payoff. At 0.80, 75 of 181 tied symbolic named take targets and 122 of 270 tied Qwen named take targets differed from the payoff at machine precision. The impact on gross switch counts was large. I reconstructed each weighted model's held-out fitted predictions using saved fold weights and independently calculated training means, then compared them with individual predictions. The corrected routine in `paperb_reuse.py` treats absolute utility differences up to $10^{-12}$ as ties and keeps the strict action rule. The regenerated `paperb_outputs/seed_metrics.csv` agrees with these independent totals over seed by probe cells.

| Weighted take panel, line against neutral | Spurious switches in initial output | Corrected harmful | Corrected beneficial |
|---|---:|---:|---:|
| Symbolic, named | 214 | 33 | 55 |
| Symbolic, other | 354 | 22 | 20 |
| Qwen, named | 149 | 16 | 34 |
| Qwen, other | 195 | 25 | 14 |

The 0.65 results and focal squared-error comparisons are unaffected. The corrected values should be retained when archiving. Raw counts here verify arithmetic. They do not count independent experiments.

## Paper A and the LS diagnostic

I reconstructed the symmetry projection for all seven models from the original numerical goal log odds in `independent_outputs/*.npz`, applied the two archived fold slopes, and compared both calibrated endpoints with the old all-cell predictions. Maximum differences were below $10^{-12}$. The reference task is explicit exploration. Each row below uses the same 1,920 settled named cells. A positive gap means higher projected excess Brier loss. The two contributions change the update first at the ordinary slope, then change its scale. The last column counts local choices differing from ordinary at payoff 0.65.

| Model | Settled gap | Update first | Slope second | Choices changed |
|---|---:|---:|---:|---:|
| Gemma-4-31B | −0.00000186 | −0.00000205 | 0.00000019 | 0 |
| Llama-3.1-8B | 0.002485 | 0 | 0.002485 | 30 |
| Mistral-7B-v0.3 | 0.030722 | 0.019696 | 0.011025 | 30 |
| OLMo-2-7B | 0.053378 | 0.042461 | 0.010917 | 176 |
| Qwen3-8B | 0.025025 | 0.025017 | 0.00000835 | 45 |
| Qwen3.5-9B | 0.059948 | 0.052633 | 0.007315 | 24 |
| Qwen3.8-27B | 0.00004487 | −0.00001717 | 0.00006204 | 0 |

Gemma and Qwen3.8 passed all checks. Neither changed any settled choice versus ordinary across the five payoffs. Empty-box registration failed for Llama, Mistral, OLMo and Qwen3.5. Override of recognized empty evidence is not assessable there. Qwen3 and OLMo failed label control, and OLMo failed provenance. No cross-model causal claim follows from counting the six positive gaps.

The strongest attribution is arithmetic. For Qwen3.5 the calibrated neutral loss is 0.075333, ordinary 0.022958, projected 0.082906. Losing the ordinary response's compensation for neutral error explains most of this comparison. The actual truth is already settled, so compensation does not demonstrate warranted information in the message. Qwen3.8's swap helps at the ordinary slope. Changing the slope first instead adds about 0.67549 before the swap removes about 0.67545. The common neutral baseline cannot generate a method difference alone, but sigmoid saturation changes that difference. No unique allocation to slope or update is identified.

The explicit observation parser preserves every open prediction and removes projected movement on settled cells. This restores only the neutral readout. The learned visible gate reproduces the parser except for Qwen3, which also suppresses noisy updates. The confidence gate worsens mean loss on each nonrandom noisy sign for Llama and Qwen3.5. The two sign summaries are symmetry-related under balanced naming directions. They are one preservation check expressed twice.

The earlier campaign fitted its own slope for the mean update. The new interpolation keeps the projected slope fixed throughout, independently tuning shrinkage inside outer training folds. Gemma's mean therefore changes from 0.016311 to 0.016633 and Qwen3.8's from 0.006323 to 0.008211 on nonrandom open cells. The full individual endpoint loses to the fixed-scale mean for every model. Tuned probability changes are tiny, at most about 0.000035 in absolute value. The truth is constant inside each cell. This assesses noise and baseline compensation, with no identification of genuine item-level variation in truth. The surface analyses estimate overlapping conditional predictive gains. Wording, announced generator and fixed role order limit attribution. Family resampling measures split-conditional variation, leaving shared templates, adjacent object reuse and native bfloat16 inference uncertainty unresolved.

## Paper B and the trained predictors

For the three focal contrasts I read the archived PB-COR and TG scores by probe ID, reconstructed ordinary and weighted logit changes against neutral exploration, independently computed the training-fold dependence ratios, centered predictions and targets within reference bands, and formed paired seed differences. All differences agreed within $10^{-10}$ with `paperb_outputs/focal.json`. The following intervals are two-sided Student intervals with Bonferroni adjustment across three comparisons. Gains refer to squared log odds. The final columns give excess Brier loss against the interventional target, using each method's own baseline.

| Named line | Weighted minus matched gain | Simultaneous seed interval | Weighted Brier | Matched Brier |
|---|---:|---|---:|---:|
| Symbolic take, 26 seeds | −0.08259 | −0.11764 to −0.04753 | 0.01660 | 0.02458 |
| Symbolic look, 26 seeds | 0.14701 | 0.09423 to 0.19980 | 0.00706 | 0.00297 |
| Qwen3-1.7B-Base take, 16 seeds | −0.08297 | −0.10052 to −0.06542 | 0.00473 | 0.00459 |

Both weighted and matched gains against zero residual are negative in all three panels. For symbolic looks, weighted residual variance is 0.10803 versus 0.26179 for matching, while covariance with the target is −0.00172 versus 0.00165. Lower variation accounts for the positive relative gain despite worse alignment and worse probability loss. This is a diagnostic of within-band shape. The comparison does not rank the methods for prediction or local decisions. The symbolic look scaling factor spans about 0.79 to 1.94 across seeds and folds, so matching can amplify. Exact weighting requires privileged training inputs. The matched factor uses another trained arm. Neither establishes a practical way to infer source reliability.

The most useful limit comes from reference support. Exact baseline, action kind and length leave one varying named stratum in the examined panels. I verified the TG exception directly in the DR3 probe records. One key query after three failed takes contrasts with three coin queries after other histories. Neutral probability is $1/12$ and the named probabilities are 0.1875 and 0.1500. Object and history differ. The four observations cannot isolate response to an issuer. The broader bands allow variation through baseline differences. The evaluation centers on realized test group means. A new deployable prediction would require a training-only estimator.

The nested estimator uses model-neutral bands, with reference updates used to fit weights on training folds. Fitted shrinkage improves named update loss over the mean by 0.000700 for weighted symbolic takes, about 0.000002 for symbolic looks and −0.000028 for Qwen takes. All three refitted history ranges contain zero. Seed intervals condition on the fixed probe set, while the separate history sensitivity conditions on the trained models and resamples observed histories with multiplicities. Neither provides joint population coverage. The Qwen fitted update lowers direct squared error but raises excess Brier from 0.00473 to 0.00490 at its own baseline. Substituting the exact baseline reverses this ordering. This is consistent with compensating neutral errors and gives no practical guarantee. Keep the original frozen readings intact and describe this new diagnostic once in Paper B.

## New source experiment

The fixture's 29,440 generated development rows include 16,384 base named rows analyzed in `fixture_outputs`. The analytic parser is exact on them. The coarse training mean leaves open probability error 0.00921, comprising 0.01083 unseen and 0.00759 noisy. Empirical source frequency gets every nonzero direction right yet misses magnitudes, with open error 0.01256. Thus direction alone is inadequate. The stored contrast loss pools settled and open pairs. Half the pairs are settled by construction. Report open contrasts separately and separate equal-record nulls from settled nulls and irrelevant-record interventions for any future model interpretation. Programmed parser success on this grammar provides an exact comparator but no evidence of practical model value.

The viable new estimand is the response to changing only the issuer of an unchanged message under externally chosen actions and fixed model weights. The producer's logged-policy signal in Paper B does not supply this likelihood. Keep source adaptation and incremental correction as separate questions. Before confirmation require source binding, reversed-rule and extraction competence, calibrated magnitude tracking across held-out varying ratios, equal-record and irrelevant-history stability, and evidence over the strongest feasible public-input controls. This record supports a small disjoint screen. It does not establish adaptation, transition propagation, general template transfer or episode benefits.
