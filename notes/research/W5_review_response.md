# W5: answers to the two reviews of version 1 (2026-12-11, before any score)

Reviews, verbatim: `review_W5_method_2026-12-11.md`, `review_W5_implementation_2026-12-11.md`. "Design" is version 2.

## Methodological review

| Point | Answer |
|---|---|
| 1 margin as large as the errors; cue control already met | Accepted. No margin or equivalence reading remains. Squared error is primary, log ratios are given, matched sets are stratified with distinct contexts. The cue control is fitted in-set with the unlocked cue, and its result is stated in the design as a known limit. |
| 2 T2 confounded with difficulty | Accepted. Replaced by E1 on matched sets (one query rule, equal strata), with a query bootstrap. |
| 3 T4 arithmetic, comparator, not the motivating question | Accepted. H3 is dropped. H4 contains privileged data and is compared with M25 at the same privileged share, beside the exact benefit. Competence rule added at the coordinator's request. |
| 4 T1 not a test | Accepted. Now E2, described as a size; reversal needs two opposite simple effects; split by empty history. |
| 5 T3 interaction is not a crossover | Accepted. E3 reports simple effects and calls a crossover only if each arm is better at home. |
| 6 interventional wording on privileged histories | Accepted. Take-over reference added; limit stated. |
| 7 detectable but negligible | Moot: no test readings. |
| 8 arm confounded with training batch | Partly accepted. M25 seed 0 is retrained and the offset reported as a bound; retraining all seeds does not fit the cap. |
| 9 expansion rule | Accepted. No automatic expansion; a milestone would use new seeds only. |
| 10 other scales | Accepted. Rewritten; absolute log-odds error added. |
| 11 heavy tails, duplicates | Accepted. Two clips, top-1% share, distinct contexts. |
| 12 to 17 | Accepted: no tests; own-take sentence dropped; "coverage" defined as everything else that differs; the ranking analysis removed; per-set results throughout. |

## Implementation review

| Point | Answer |
|---|---|
| 1 scoring check below bf16 resolution | Accepted. New limits and the first 32 probes, as suggested. |
| 2 rescoring time | Accepted. 38 minutes, with 3,300 queries; least important arms last. |
| 3 one failure ends a job | Accepted. Per-unit handling in both loops; gate and runner check `adapter_config.json`. |
| 4 pipeline tolerance | Moot: the offset is reported, not a pass or fail. |
| 5 probe identity | Accepted. Runner enforces the frozen hash; the analysis excludes other files. |
| 6, 7 stale gate, stuck chain | Accepted. |
| 8 resubmission against cap | Accepted. No automatic resubmission. |
| 9 report after coverage | Accepted. The coverage-count analysis is removed; metrics are saved before the report. |
| 10, 11 ranking, expansion | Removed. |
| 12 short reference | Accepted. Every needed row must be present on both sides. |
| 13 realised outcomes | Accepted. The claim is removed; `realized` is unused. |
| 14 environment record | Accepted (`importlib.metadata`). |
| 15 design and code gaps | Accepted. The goal-effect promise is dropped; per-arm values are in the matrix. |

## Confirming review of version 2 (`review_W5_confirming_2026-12-11.md`, "freeze after fixes")

| Point | Answer |
|---|---|
| 1 KL leg of the scoring check | Fixed: replaced by the mean absolute difference in success probability, at most 0.05. |
| 2 competence rule wrong in both directions | Fixed: the reading now uses the learning difference (realised minus exact), as suggested. Own-reference error is printed, not used. A test runs two equal learners through it. |
| 3 exploration, not diversity | Fixed: contrast renamed, the limit stated, exact comparators (P + S5, P + random) printed. The milestone is now the P + S5 arm. |
| 4 E1 baseline | Fixed: each arm against its own training histories, with the sign convention and the exact value. |
| 5, 6 matched-set composition | Stated in sections 4 and 6. The equal-weight version by stratum and role is not added. |
| 7, 9, 10 | Fixed (13-minute smoke, preconditions and a cancel-on-refusal trap, own-reference names). |
| 8 | No change needed. |
| 11 | Fixed: query intervals printed for E2 and E3; missing scores listed. |
| 12 to 15 | Fixed in text and tests. |

The confirming reviewer then checked the diff to 6b365f0 (second part of the same file): "freeze, after one text edit" (item A, the cause given for "only partly realised"). Made.
