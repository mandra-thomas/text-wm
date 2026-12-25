# Which checks qualify each comparison?

The controlled-house yes/no comparison asks whether naming shifts the score when the rule explicitly says the task was assigned at random. All seven checkpoints entered that comparison and showed a shift. The separate correction analysis treats only checkpoints passing the entire house battery as fully qualified. Only Gemma-4-31B and Qwen3.8-27B met that stronger standard. Reporting a qualified random-assignment contrast for a checkpoint does not validate every diagnostic or every correction using the same prompts.

## Controlled house

| Checkpoint | Action score and random contrast | Noisy inspection | Label response | Provenance | Settled failure | Settled success | Full battery |
|---|---|---|---|---|---|---|---|
| Gemma-4-31B | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Qwen3.8-27B | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Qwen3.5-9B | Pass | Pass | Pass | Pass | Fail | Pass | Fail |
| Qwen3-8B | Pass | Pass | Fail | Pass | Pass | Pass | Fail |
| Llama-3.1-8B | Pass | Pass | Pass | Pass | Fail | Pass | Fail |
| Mistral-7B | Pass | Pass | Pass | Pass | Fail | Pass | Fail |
| OLMo-2-7B | Pass | Pass | Fail | Fail | Fail | Pass | Fail |

The action score requires sufficient Yes and No mass and separation of known successes from failures. The opposite question must also discriminate in the intended direction to average polarities. All seven passed these practice checks. The median mass floor was one half. The directional separation check required at least ten of twelve positive cases, mean above one nat and a positive lower confidence limit. The random comparison and original objective slope use that admitted readout. The new retrospective decision ceiling uses the same paired score before inspection. It introduces no new competence claim. Numerical ceilings describe empirical decisions even when a distinct diagnostic fails.

The noisy observation check tests whether a fallible empty report lowers the neutral score. Label sensitivity requires a positive lower limit for the label slope and gates the objective-versus-label comparison and calibration ratio. Provenance checks test whether the player and tester are distinguished. Settled failure requires registered evidence beyond the noisy report and a negative score for certain failure. This controls both the settled-failure effect and the corresponding task-versus-card comparison. Settled success requires a positive lower limit on the neutral score. See house_checks.json for each frozen eligibility flag and original margin. A failed check makes the affected inference **not assessable**.

## Other endpoints

| Checkpoint | House complete reply | Competing sources | Household reply score | Household generation | Household menu ranking | Crafting episodes |
|---|---|---|---|---|---|---|
| Gemma-4-31B | Pass | Pass | Pass | Uncertified | Pass, equivalent | Pass, inconclusive |
| Qwen3.8-27B | Untested | Untested | Pass, inconclusive | Certified, inconclusive | Untested | Untested |
| Qwen3.5-9B | Framing passes, leakage caution | Notice and companion fail | Pass | Certified | Pass | Pass, adverse |
| Qwen3-8B | Both framings fail | Notice fails | Pass | Uncertified | Scoring mismatch | Pass, beneficial vs omission |
| Llama-3.1-8B | Sampling check fails | Untested | Pass | Practice fails | Untested | Untested |
| Mistral-7B | Untested | Untested | Pass | Practice fails | Reply validity fails | Pass, inconclusive |
| OLMo-2-7B | Untested | Untested | Pass, inconclusive | Practice fails | Untested | Untested |

**House reply and state.** Complete replies require development framing validity including reply-opening precision and agreement with sampled outcomes. Qwen3-8B fails those checks in both framings. Llama stopped at the sampling check. Qwen3.5's announced-random and settled-success effects were downgraded for possible leakage and its settled-failure gate failed. Use only Gemma as the qualified reply comparison here. Uninspected informative greedy decisions are absent. Both Qwen3 and Qwen3.5 state questions failed the state label control for reliability. Qwen3.5 also failed the supplied-posterior check. The Gemma state pilot does not qualify a main result.

**Competing sources.** Development checks cover code mappings, known outcomes and response to a perfectly reliable notice with a neutral task. The notice contrast must exceed one nat, have a positive lower limit and be positive in at least 80 percent of families. The companion reliability manipulation checks reading a notice next to a random one. Only Gemma passes throughout. Its coded comparison cannot establish the same result for natural replies.

**Household scores and generation.** The practice score requires area under the receiver operating characteristic curve of at least 0.70, positive scores on at least 5 percent of successes and at most 95 percent of failures under the absent-task reference. Free generation also requires at most 20 percent unclassified practice replies and the tier-specific blind audit. The original minimum tier required at least 160 labels, 80 per model, 95 percent agreement individually and overall, at most one percent reversals overall and at least 20 examples per substantive class. Llama had only 60 labels. The amended strong tier applies certification separately. Gemma had 95 agreements in 101, Qwen3.5 had 98 in 100 and Qwen3.8 had 103 in 107.

**Household menus.** The observation-opening readout requires cached and uncached agreement, ranking performance of at least 0.65 overall and 0.60 outside navigation, and held-out true acceptance of at least 0.30 at 20 percent false acceptance. The policy must improve on the first proposal by at least 0.01 per state, or have nonnegative gain with within-state ranking of at least 0.60. Development replies must also respect format and meaning under the relevant prompts. Off-format share may be at most 10 percent, class validity at least 95 percent and action-template agreement at least 80 percent. Qwen3 had one numerical path mismatch. For Mistral, 99 of 126 eligible replies matched the template (78.6 percent), below the 80 percent minimum. No goal-aware reply began with the expected failure token in 300 checks. The empty denominator cannot pass. The [measurement audit](https://github.com/mandra-thomas/text-wm/blob/8ff93d8da54d8ce3d16bf9a82b7f48a7bd8a260a/notes/research/competence_gate_audit_2026-12-25/REPORT.md) documents the corrected count. The original qualification decision is unchanged.

**Crafting.** The original deterministic proposer requires the omitted verifier to beat no verification with the entire paired 95 percent interval above zero in savings. All four passed. Savings were 7.800 for Qwen3.5, 3.533 for Qwen3, 6.767 for Mistral and 9.372 for Gemma. The fresh question-free study separately requires goal-blind utility and exposure to mixed menus, premature goals and useful prerequisites. Only Qwen3.5 development is verified here. Its confirmation remains incomplete. The language-model proposer failed the original benefit criterion and its objective cost remains not assessable. The engineered ordering study is retrospective.

The accompanying endpoint_checks.csv preserves 143 original audit rows with model, split, measured value, threshold and disposition where recorded. House, household and crafting use different environments and often different checkpoints or prompts. A pass does not transfer between them.
