# Why the same policy change has different costs

The verifier sees the true objective, no objective, or a neutral instruction to explore. The proposer always pursues the true objective and lists unfinished crafts before missing inputs. Each prompt has its own cutoff fitted on earlier games. We replayed 180 games for each model. Every executed arm finished within budget. On every matched proposal we checked the exact one-step excess cost from the simulator. A failed action wastes one interaction and each feasible action advances a shortest path. On this panel total regret therefore equals interactions beyond the optimum.

## Common decisions and subsequent histories

The first three numerical columns below partition extra opening failures for display relative to omission, summed across 180 games. Both-default menus choose the same proposal and contribute zero. The columns headed First different action and Later partition extra failures across the full episode. The first different action may come after the opening. These are two decompositions of different quantities.

| Verifier | Enter fallback | Leave fallback | Both pass | Opening total | First different action | Later | Episode total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 83 | −1 | 40 | 122 | 165 | 317 | 482 |
| Qwen3-8B | 1 | −20 | −17 | −36 | −94 | −269 | −363 |
| Mistral-7B | 12 | −50 | −22 | −60 | −64 | 24 | −40 |
| Gemma-4-31B | 0 | 0 | 26 | 26 | 41 | −25 | 16 |

Relative to neutral exploration, the same four opening totals are 107, −10, −49 and 20. At the first difference they are 155, 19, −48 and 35. Subsequent histories add 362, 163, 21 and −18. A striking counterexample is Qwen3-8B. Display initially saves ten failures relative to neutral, yet ultimately costs 182 interactions. After the first different action both states and future scoring policies may differ. The later term alone cannot identify the effect of revisiting different states. The exact-history forks and conservative occupancy bounds in results.json retain this uncertainty.

## Scores, cutoffs and discrimination at the opening

Every model saw the same 540 feasible and 479 infeasible proposals. Subtract the cutoff shift from the score shift to obtain the change in margin. The table reports mean candidate margins and score shifts in nats within each model. Ranking is the fraction of feasible versus infeasible pairs ordered correctly, with ties split and menus equally weighted. All 180 openings contain both kinds of action.

| Verifier | Omitted feasible margin | Feasible score shift | Cutoff shift | Feasible margin shift | Infeasible margin shift | Omitted ranking | Shown ranking |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | 0.177 | 0.159 | 1.047 | −0.888 | 0.258 | .984 | .731 |
| Qwen3-8B | −5.957 | 1.656 | −5.031 | 6.687 | 1.302 | .711 | .821 |
| Mistral-7B | −5.080 | 1.823 | −0.969 | 2.792 | −0.486 | .624 | .851 |
| Gemma-4-31B | 39.390 | 1.078 | −1.359 | 2.438 | 1.342 | 1.000 | 1.000 |

The scores are not probabilities and their scale is model specific. Qwen3.5’s feasible scores rise on average, yet the cutoff rises more. Its infeasible scores rise by 1.305 nats, reducing separation. Qwen3 benefits from both a more permissive cutoff and improved ranking versus omission. Its ranking gain versus neutral is only 0.009 [−0.012, 0.031]. Gemma separates all opening pairs, but the lower cutoff lets more infeasible proposals through.

## What the interventions distinguish

**Qwen3.5-9B.** At the opening, 323 formerly accepted feasible candidates are rejected and 44 formerly rejected infeasible candidates pass. Total rejection rises from 9 to 88 menus. Entering fallback accounts for 83 of 122 net extra failures, while passing choices contribute 40. Restoring newly rejected feasible candidates on each arm’s own evolving history saves 3.62 interactions per game. Blocking newly accepted infeasible candidates changes cost by 0.01. These repairs touch 874 and 107 candidates respectively, so the raw gap does not estimate the relative value of one edit. Even always taking the highest score leaves a displayed-minus-omitted gap of 0.81. Both acceptance and ranking matter. The observed diagonal comparison cannot establish the episode score-by-cutoff interaction.

**Qwen3-8B.** The opening gain divides between leaving fallback and better choices when both menus pass. The first-passing effect changes from −2.02 versus omission to +1.01 versus neutral. Under unconditional highest-score selection the corresponding gaps are −0.49 and +0.11. Omission is weak even without thresholding, and rejection alone cannot explain the gain. Restoring feasible actions and removing infeasible passes each help the displayed arm, by 0.71 and 0.50 interactions. An average advantage over omission coexists with specific, repairable errors.

**Mistral-7B.** Opening gains dominate losses, with 73 improved and 13 worsened actions. The subsequent histories offset part of that advantage. Across episodes 79 improve and 48 worsen versus omission. The net changes of −0.22 versus omission and −0.15 versus neutral leave the direction uncertain. Both repairs together save 1.61 interactions relative to display. This is evidence for opposing effects across games and over time. The small mean is insufficient evidence for invariance.

**Gemma-4-31B.** No opening defaults occur under either prompt, and no feasible candidate needs restoration on any executed restoration path. Nonetheless 27 newly accepted infeasible proposals occur at the opening. Blocking these new errors throughout play saves 0.52 interactions per game. The first different action adds 41 failures and later histories offset 25. There are 50 worse and 45 better episodes. Under highest-score selection every prompt attains optimum. Strong ranking protects that policy, while first-passing selection can still execute a lower-ranked infeasible action. A zero-event population here gives no estimate of benefit per feasible restoration or a guarantee for new games.

## Controls and interpretation

The archived randomized reversion and random-sign controls roughly match the pooled edit rate of the combined repair for the first three models. They track their own histories, so the actual edit counts and locations differ. Even untargeted reversion saves 1.52 interactions for Qwen3.5, versus 3.96 for both targeted repairs. For Qwen3 and Mistral its changes are +0.07 and +0.04 respectively. Gemma has no archived executed random control. To compare all four fairly, the local analysis enumerates random edits on exactly the same menu, matching the number of pass-to-fail and fail-to-pass changes separately. A second control restricts those edits to actions crossing the two thresholds. If only one subset is possible this test cannot distinguish targeting. These controls evaluate immediate regret only.

At the opening, combined repair minus uniform equal-count edits changes regret by −0.620, −0.057, −0.075 and −0.108 per game respectively. Restricting random edits to crossing candidates leaves multiple choices on just 1, 11, 8 and 0 openings. That stricter comparison has little ability to isolate the value of oracle targeting. Replacing first-proposal fallback with the highest score, leaving passing decisions alone, saves 0.267, 0.050, 0.300 and 0.000 opening failures per game. A uniform fallback saves 0.254, 0.027, 0.183 and 0.000.

## Direct comparisons and sensitivity

The paired contrast between the two Qwen changes versus omission is 4.69 [4.22, 5.18] interactions. Under the two observation modes, explicit inventory and history alone, Qwen3.5 costs 2.73 and 2.62 more interactions while Qwen3 saves 1.90 and 2.13. Mistral’s change goes from −0.75 at depth three to +0.32 at depth four. Gemma’s goes from −0.13 to +0.30. These subgroups are descriptive. Shifting either opening cutoff by one grid unit or using the archived 20% operating points preserves the opening direction in each model.

Both mixed post-divergence continuations are available in the primary cache for only 13 of 177 divergent games, 11 of 167, 9 of 163 and 63 of 121. On omission histories, the sum of local policy changes for Qwen3.5 lies between −0.061 and +0.822 interactions per game. The residual attributable to evaluating the shown policy on its own histories instead of omission histories therefore lies between 1.856 and 2.739 on this panel. The corresponding residual bounds include zero for each other model. These are conservative missing-score bounds, not sampling intervals or evidence that the first different action alone caused subsequent harm.

See TABLES.md for absolute costs, direct paired intervals, neutral and other-objective comparisons, and local fallback-only, unrestricted and matched controls. See README.md for the estimands, denominator and boundary conventions, validation and reproduction. The comparisons are retrospective and conditional on the original scores and calibrated cutoffs. Fitting uncertainty is absent. The four checkpoints are separate cases, with two Qwen relatives. The deterministic order is unusually poor. Following the first proposal costs 16.60 interactions against 5.66 for the feasibility oracle. The results do not measure a general deployment penalty.
