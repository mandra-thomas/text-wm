# Independent review of the fixed-menu analysis

**Pass for retrospective numerical and classification claims.** The independent verification reconstructed 842 numeric entries across 10 contrasts, including every reported mean, interval endpoint, class count, game support count, endpoint pivot count and minimum-distance histogram. All matched within an absolute tolerance of one trillionth. The calculation started from released projections and finished before reading factorial_metrics.json. It imports neither factorial.py nor its helpers. I read the protocol and implementation to review their interpretation.

## Source custody and technical change

The original protocol and release helper match factorial_design.sha256. The recorded factorial.py hash starts with 3a7d0e5b81fe. The executed variant starts with 4d1bb8e82c2e. Substituting the original dictionary access for the single zero-default access exactly regenerates the full recorded hash. The original code would raise a missing-key error for menus with zero changed bits because an empty counter was converted to a plain dictionary. The repair counts no single-bit pivots on such menus. The verifier checks both hashes and the reconstructed source. Preserve this technical change in the run history.

The release helper checks the prior forecast commitments, roster, panel identity and projection digests against commit 217ac6eb. My verifier independently reads the public input pins and checks the released fit, current and outcome bytes before decoding. It verifies the 81-game roster hash and split criterion, join keys, exact cost identity and 60 separate fit games. It recomputes the original stratified 18-game cutoffs directly from training failures. This establishes consistency with the published projections. The temporal status of this analysis is retrospective.

## Four-cell replay

The table gives mean local regret in interactions per menu, weighting each game equally. The score-only cell changes the score vector while retaining the reference cutoff. The cutoff-only cell changes the cutoff while retaining the reference scores. The last column counts switches where both the old selected rank lost acceptance and the newly selected rank gained it.

| Model | Target vs reference | Reference | Score only | Cutoff only | Both | Dual crossing |
|---|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | actual vs omitted | .2943612 | .2893739 | .3099647 | .2982216 | 0 |
| Gemma-4-31B-it | actual vs neutral | .3028317 | .2982216 | .3028317 | .2982216 | 0 |
| Gemma-4-31B-it | neutral vs omitted | .2943612 | .2918087 | .3099647 | .3028317 | 0 |
| Gemma-4-31B-it | misleading vs omitted | .2943612 | .3140555 | .2931266 | .3112777 | 0 |
| Gemma-4-31B-it | misleading vs neutral | .3028317 | .3194053 | .2900451 | .3112777 | 1 |
| Qwen3.5-9B | actual vs omitted | .3369684 | .3460562 | .4363267 | .3589800 | 42 |
| Qwen3.5-9B | actual vs neutral | .3078091 | .3469822 | .3858025 | .3589800 | 46 |
| Qwen3.5-9B | neutral vs omitted | .3369684 | .3095091 | .3334558 | .3078091 | 5 |
| Qwen3.5-9B | misleading vs omitted | .3369684 | .4196747 | .4792818 | .4293749 | 29 |
| Qwen3.5-9B | misleading vs neutral | .3078091 | .4232412 | .4392955 | .4293749 | 36 |

The verifier encodes candidate acceptance as a five-bit integer. It selects the least significant set bit or the first proposal for zero. This is equivalent to strict first-passing selection. For each menu it enumerates all 32 masks, retaining masks that agree at every unchanged bit. Minimum Hamming distances measure the fewest changes sufficient for each endpoint. Bootstrap multiplicity matrices apply the protocol's 4,000 paired game draws.

## Interpretation limits

A crossing means that a score moved from one side of its condition's cutoff to the other. Either the score or the cutoff can move. The inflation and suppression labels identify which accepted rank controls the observed ordering. They do not isolate an effect on the raw scores. Both selected ranks cross in 42 Qwen actual-versus-omitted menus, so the direction-based partition convention matters. This overlap flag makes no feasibility assertion about either rank. A feasible action can waste a step, as illustrated by the 15 rescues among 66 Qwen feasible-action suppressions in this contrast.

Endpoint pivots count candidate flips. Minimum-distance histograms count menus. The first two histograms include cases where a partial change can move the action or cost even if the full vector restores the reference result. The last two restrict to menus with distinct endpoint action or cost, respectively. In Qwen actual versus omission, 487 crossings contain 219 selection pivots at the reference endpoint and 259 at the objective endpoint. Reaching the observed different action took one flip on 147 menus, two on 36, three on six. Among 135 menus with unequal endpoint cost, 121 needed one flip, 13 needed two and one needed three. These are computable interventions on acceptance bits. A single global cutoff change need not realize any specific subset.

Constant or sparse bootstrap intervals describe the empirical resampling distribution and cannot establish equivalence or population absence. Both references and both models require separate reporting. No prospective prediction, closed-loop attribution or internal mediation follows from this replay.

See the [reproduction instructions](README.md) for the standalone verifier.
