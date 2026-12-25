# Predicting when verifier distortions affect planning

We tested whether reference scores, proposal order and action costs predict the consequences of showing a verifier the planner's objective. This retrospective analysis reuses two distinct crafting samples. All comparisons below use a neutral exploration line as the reference.

On 552 fixed menus, applying empirical score shifts to reference scores and combining the resulting action probabilities with exact recipe-derived costs reduced Qwen3.5-9B’s mean squared error to 0.150. Direct regression with those same costs gave 0.203. The shift forecast overestimated average harm, and its advantage disappeared with learned cost estimates. Gemma-4-31B’s matched-cost difference was uncertain. Splitting the forecast into switching, cost change and direction gave no clear improvement over direct regression.

Across 180 executed games per model, Qwen3.5-9B used 2.87 extra interactions with the actual objective. Its first different action accounted for 0.86 and the two subsequent paths for 2.01. Gemma’s initial cost of 0.19 was partly offset by 0.10 fewer later interactions. Qwen3-8B used 1.01 more interactions. Mistral-7B used 0.15 fewer, with a paired interval spanning zero. Both mixed continuations were cached for three of Qwen3.5-9B’s 174 divergent games, leaving the sign of the causal interaction unresolved.

The [full analysis](predictive_downstream_2026-12-25/RESULTS.md) includes the alternate goal, omission comparison, uncertainty and limitations. The [reproduction guide](predictive_downstream_2026-12-25/README.md) links the numerical outputs, methods and checks.
