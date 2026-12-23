# Independent review of logged workshop results, 23 December 2026

**Pass for the planned exploratory use.** I found no discrepancy requiring a rerun or a change to the analysis. The question is whether changing the task line changes the first action chosen from an already recorded menu, and which features accompany a change from a working choice to a failing one. The menus, states and later histories stay fixed. Extra failures per logged game measure the sum across those states divided by all 81 games. They cannot establish a change in episode success, trajectory length or behavior after an altered action.

## Scope and verification

I checked DOWNSTREAM_PLAN.md and DOWNSTREAM_CODE_CONFIRM.md against downstream.py, downstream_results/manifest.json, metrics.json and table.md. The script SHA-256 matches the reviewed version beginning d8b8c7d4. The reviewed metrics SHA-256 is 8275a8c38aeaa9d801cb01473f57401ee4a688ff39b06d91825cc9a4bf2958f4.

I reused the reviewed input reader. Reconstructed metadata matched the entire manifest, including pinned pack and shard digests, prompt checks, scoring revision, development thresholds and qualification gates including craft-only. The reader verifies that the complement of the hash-selected exploration games exactly equals the 69 sealed games and excludes 60 qualification games. The filter precedes item and score decoding, with game, partition and allowed key checked for scores. I used only permitted numeric records. The omitted-line keys serve as coverage checks. Per model there are 11,040 verified keys and 8,280 analyzed keys on 552 mixed menus containing 2,760 candidates. The plan discloses two earlier qualification snippets during implementation. Those records were excluded here. Original qualification used omission and does not establish competence of the neutral exploration policy. Mistral and Qwen3.5 were selected originally using prior effects.

After loading, I independently replayed strict acceptance, ties, first-choice fallback and prefix membership. I checked selected failures against harms less rescues, both directions of the stage accounting, decomposition of changed choices, neutral sensitivity and specificity, event and game counts, and support. I recalculated the six ranking areas using the weighted cumulative distribution of negatives with half credit at ties, independently of the implementation's game-pair matrix. I reproduced all per-game, stage and ranking intervals, support suppressions, paired differences and deletion checks using the shared 4,000 game draws with seed 2026122307. The rendered table matches the JSON. This validates the archived analysis conditional on its inputs and reader. It does not independently validate simulator truth or model scoring.

## Observations

Every row compares one craft goal with the same neutral exploration reference for that model. Both choices use the neutral development cutoff in the main analysis. The last column changes the craft cutoff to its own development value. Net counts are harms less rescues across all states. The prefix ends at the first neutral acceptance, or at the end of the menu on fallback. The corruption columns count states with at least one newly incorrect classification.

| Model | Goal | Any corruption | In prefix | Harms | Rescues | Net, common cutoff | Net, own cutoff |
|---|---|---:|---:|---:|---:|---:|---:|
| Mistral-7B-v0.3 | Real | 232 | 159 | 69 | 40 | 29 | 2 |
| Mistral-7B-v0.3 | Alternative | 259 | 181 | 95 | 38 | 57 | 29 |
| Qwen3-8B | Real | 270 | 182 | 84 | 29 | 55 | 6 |
| Qwen3-8B | Alternative | 329 | 253 | 120 | 20 | 100 | 61 |
| Qwen3.5-9B | Real | 204 | 78 | 56 | 27 | 29 | 44 |
| Qwen3.5-9B | Alternative | 237 | 99 | 70 | 14 | 56 | 73 |
| Gemma4-31B-IT | Real | 23 | 8 | 8 | 20 | −12 | −10 |
| Gemma4-31B-IT | Alternative | 63 | 28 | 25 | 5 | 20 | 9 |

At the neutral cutoff the numbers of working candidates accepted out of 1,381 were 464 for Mistral, 755 for Qwen3-8B, 1,013 for Qwen3.5-9B and 1,381 for Gemma. Their specificities on 1,379 failures were 0.887, 0.884, 0.893 and 0.876 respectively. These different starting points affect what can change. With the real goal, intervention fallback accompanied 48 of 69 harms for Mistral and 64 of 84 for Qwen3-8B, compared with 4 of 56 for Qwen3.5 and none of 8 for Gemma. Under separate cutoffs, the real-goal net intervals for Mistral and Qwen3-8B span zero, Qwen3.5's remains positive and Gemma's reaches zero from below. Gemma's alternative-goal interval then spans zero. Switching the cutoff changes the decision rule alongside the prompt. These descriptive intervals hold development thresholds fixed.

## Ranking interpretation

Harm is ranked only among neutral successes, with continued success including a change to another working choice. All menus are mixed. The real and alternative goal harm counts and game counts respectively are 69 in 42 and 95 in 51 for Mistral, 84 in 48 and 120 in 60 for Qwen3-8B, 56 in 37 and 70 in 46 for Qwen3.5, and 8 in 8 and 25 in 21 for Gemma under the common cutoff. Negative states occur in at least 79 games in each of these comparisons. Across both rules every ranking clears the five-game support floor.

The area under the receiver operating characteristic curve measures how often a harmed state ranks above a continued success, splitting ties equally. For signed movement the planned direction treats increases in predicted success as riskier. Values below 0.5 indicate a tendency in the opposite direction. They can carry information. Absolute movement ranks higher than this signed orientation in Mistral and Qwen3-8B for both goals. The approximate adjusted intervals for those four differences lie above zero. Qwen3.5's two differences are small and both intervals span zero. Gemma's real-goal difference is uncertain with only eight harms. Its alternative-goal interval narrowly favors the signed orientation, from −0.156 to −0.003 for absolute less signed. No general advantage for magnitude follows.

Corruption fraction ranks higher than absolute movement in each common-cutoff cell, with all eight approximate adjusted intervals above zero. The association between corruption and harm is partly mechanical. Every harm requires a corruption somewhere in the neutral prefix, while many corruptions occur outside that prefix or leave the selected outcome intact. The numerical ordering of ranking areas is empirical. Corruption uses both intervention scores and simulator labels. Signed and absolute movement also require intervention scores, as does discrimination loss, which additionally needs labels. Neutral error uses labels and proximity uses neutral scores and the cutoff. These rankings cannot establish prospective or incremental predictive performance, causal priority or a generally superior marker.

## Uncertainty and limits

All 16 planned common-cutoff differences used paired bootstrap standard deviations and the prespecified Bonferroni normal critical value of 2.95517. No single-game deletion produced an undefined difference or reversed its sign. The sensitivity rule has no paired comparisons. Gemma's discrimination loss is constant on ranking support in each of its four cells, yielding 0.500 with the interval withheld. All eight Gemma selected-given-prefix stage intervals were withheld for sparse complement support, sometimes also zero spread. In particular, all eight real-goal common-cutoff prefix corruptions led to harm in this sample. That observed fraction is not a logical guarantee. Only the reverse inclusion is necessary. Sixteen draws lacked a denominator for Gemma's alternative-goal common-cutoff rescue fraction conditional on a prefix correction. All other reported estimates had 4,000 valid draws.

Rare exact ties do not establish score precision. For Qwen3.5 under the common cutoff, five real-goal and six alternative-goal harms involved either a tie anywhere or a neutral examined score within one grid unit. The earlier omission-repeat disagreements for Mistral and Qwen3-8B and the different format of other repeat checks preclude a general noise bound. Keep all findings exploratory and specific to these logged menus, models and cutoffs.
