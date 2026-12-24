# Independent review of the CED-Craft empirical results

24 December 2026. I checked the [results narrative](RESULTS.md) against the frozen [protocol](protocol.md), released projections, three prediction commitments and evaluator outputs. I used separate calculations without importing the study implementation. The forecast check starts with committed prediction vectors. The correction check starts with the projected raw scores and saved fit parameters. I did not refit the models or reopen the mixed archive.

## Custody, sample and fitting

The source freeze, projection digests, ordered commitment hashes, recorded release times and analysis checksums agree. Both models have the same ordered evaluation menu IDs at every stage. The reference panels contain only the corresponding line's scores and agree with the later full score panel. Only the outcome panel supplies the evaluation labels. These checks establish consistency with the recorded release order. File hashes alone cannot prove access controls or the projector's treatment of unreleased rows.

I reconstructed the six-stratum split of 60 qualification games. Calibration used 18 games with 129 menus. Learning and comparator selection used 42 games with 272 menus. The 81 evaluation games have 552 menus, 2,760 candidates and 11,040 scores per model. The game list digests agree with the prospective specification, every evaluation game passes the even-hash rule, and no evaluation game or canonical history crosses into fitting. I verified candidate regret from the before and after costs, including the one-unit cost of a rejected action. Every menu has a zero-regret action.

Both models have positive calibration slopes. I recovered the strict failure cutoffs, reconstructed mixture weights from the displayed goal, visible history and scores, and checked the selected penalized objective on learner games. For each learned and ablated fit the three starts reported success and passed the projected gradient rule. The selected start agrees with the frozen tie rule. The Qwen learned fit was interior. The Qwen ablation and both Gemma fits reached the lower intercept boundary. These diagnostics address admissibility of the recorded solutions and do not establish global optimality.

## Choices and their costs

I replayed first acceptable rank with rank-one fallback for every policy. These counts describe individual menus. The reported estimates first average local regret within game and then give equal weight to each game. A cost tie can occur even when feasibility changes.

| Model and displayed goal | Learned policy compared with | Changed picks | Cheaper | Costlier | Same cost among changes |
|---|---|---:|---:|---:|---:|
| Qwen, actual | Omission | 57 | 28 | 13 | 16 |
| Qwen, actual | Context | 173 | 67 | 43 | 63 |
| Qwen, different | Omission | 44 | 14 | 13 | 17 |
| Qwen, different | Context | 171 | 82 | 44 | 45 |
| Gemma, actual | Omission | 0 | 0 | 0 | 0 |
| Gemma, actual | Context | 27 | 6 | 5 | 16 |
| Gemma, different | Omission | 0 | 0 | 0 | 0 |
| Gemma, different | Context | 30 | 15 | 1 | 14 |

For Qwen with the actual goal, the learned policy reduced mean regret by 0.02827 against omission and 0.05028 against the context component. Its 57 changes relative to omission repaired 21 failures and introduced nine. The number of cheaper actions differs from the number of repaired failures. A gain in feasibility alone would therefore leave part of the cost question unresolved. Both the disagreement gate and the neutral instruction had slightly lower point costs than the learned policy. With the different goal, the learned policy's advantage over omission was only 0.00030, with a paired interval spanning both directions.

For Gemma, context received a weight of about six millionths on every candidate. The learned policy reproduced all omission choices under both goals. Its 0.02504 lower mean regret than the transferred different-goal component is fully explained by reproducing omission on these menus. The different-goal context comparison uses the frozen actual-goal cutoff. Recalibrating the different-goal line separately changes its mean regret from 0.31941 to 0.31128 for Gemma and from 0.41126 to 0.42937 for Qwen. Those operating points answer distinct questions.

## Forecasts and uncertainty

For each model I reconstructed all five directed contrasts from the native cutoffs. Unchanged picks had zero signed cost change and no directional events. The converse failed. With Qwen, changing from omission to the actual goal switched 189 selections, of which 54 tied on cost. For Gemma the corresponding counts were 27 and 16. The constrained contemporaneous estimate was zero on unchanged picks and otherwise equaled its unconstrained counterpart. Once both scores are known the switch indicator can be reconstructed exactly. That identity provides no evidence of advance prediction.

I recomputed the learner means, signed cost errors, squared and absolute losses, event Brier scores and reported loss differences. The prospective predictor using whole score-change vectors from learner games had larger mean squared error than the matched structure baseline on all five Qwen contrasts. It exceeded the learner mean on all five and the zero baseline on four. For Gemma it improved on structure in two point estimates, and on the learner mean and zero in only one, neutral versus omission. In that comparison the donor-minus-structure difference was −0.00316 and the donor-minus-zero interval included zero. The later estimate using both score vectors improved on the donor predictor for Gemma's different goal versus omission. This gain required observing the new scores.

The independent replay matched 2,696 point summaries and their game-level sums and denominators, including failures summed within game. I checked mixed-menu ranking separately with half credit for ties and checked false acceptance rates by pooling failed candidates. Using direct indexing into sorted games, I reproduced 228 interval or suppression decisions across policy regret and paired forecast squared-loss differences, with 4,000 common resamples and seed 2026122404. Numerical comparisons used an absolute tolerance of one hundred-billionth. The review did not independently retrain forecast regressions, repeat the donor feature generation or audit every secondary detector statistic.

The [results narrative](RESULTS.md) is consistent with these checks. The narrow finding is a local gain against both components for Qwen under the actual goal. Neither reliable signed-cost forecasting across contrasts nor a gain beyond omission for Gemma follows. The intervals are pointwise and conditional on the fits. Reusing previously opened games with engineered menus limits inference to the recorded decisions. A separate, prospective test on new games with actual policy visits would be needed to assess episode-level benefits.
