# Revised claims register

Each status is an audit interpretation; historical frozen decisions remain unchanged. Record counts do not count independent datasets.

## CE-1: RQ2: the goal effect exists in both reference models

**Status:** strengthened by additional evidence.

**Assessment.** Both original models passed the preregistered rule and the new game split replicates direction.

**Related experiment records.** E106; E021

**Historical verdict preserved.** True

**Next identifying test.** Test independent free-text readout after classifier validation.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-1](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-1); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md); [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md)

## CE-10: Failure-specificity is not established in ALFWorld

**Status:** supported but requires narrower interpretation.

**Assessment.** Original matched successes were sparse and the 292 controls differ in role. A local Llama full-score narrowing does not establish a general failure-only effect.

**Related experiment records.** E087; E083; E003

**Historical verdict preserved.** True

**Next identifying test.** Balance target identity, observation timing and action across outcome classes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-10](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-10); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## CE-11: Discrimination between working and failing actions falls under the real task (descriptive)

**Status:** supported but requires narrower interpretation.

**Assessment.** Neutral-to-aligned AUC falls in the unmatched sample. Matched twins and another reference yield different patterns.

**Related experiment records.** E087; E086; E083

**Historical verdict preserved.** True

**Next identifying test.** Use within-state, within-role mixed comparisons and separate pair reversals from pooled AUC.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-11](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-11); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## CE-12: RQ1/H1: written predictions lean toward success, Llama far more

**Status:** supported but requires narrower interpretation.

**Assessment.** Large Llama versus Qwen asymmetry is provisional because the last parser validation failed. Later generation audits exclude both original models on a different sample.

**Related experiment records.** E114; E021

**Historical verdict preserved.** True

**Next identifying test.** Collect independent blinded transition labels and estimate class-specific parsing errors.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-12](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-12); [b3ad5ea8c:notes/rq1_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq1_results.md); [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md)

## CE-13: Secondary RQ2 conditions: the effect holds across example sets; an ignore-goal note barely helps; the full state cuts it by about 70%; Word2World models show none or a small reversed effect

**Status:** supported but requires narrower interpretation.

**Assessment.** Few-shot examples, explicit state and ignore instruction have distinct effects. Full-state mean attenuation does not establish selective item-level correction. Word2World changes model and task history.

**Related experiment records.** E114; E089

**Historical verdict preserved.** True

**Next identifying test.** Compare within-item absolute nuisance and independently tested legitimate evidence use.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-13](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-13); [b3ad5ea8c:notes/rq1_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq1_results.md); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## CE-14: Meaning, not only the name: object-free task descriptions keep most of the effect

**Status:** supported and unchanged.

**Assessment.** Strict object-free prompts retain 61% for Qwen and 85% for Llama. Literal identity is unnecessary in these arms.

**Related experiment records.** E087; E097

**Historical verdict preserved.** True

**Next identifying test.** Cross paraphrase with independent semantic disambiguation.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-14](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-14); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [b3ad5ea8c:notes/lexsem_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/lexsem_results.md)

## CE-15: Mention dominates once both objects are named; the goal-directed part is small and model-specific

**Status:** supported but requires narrower interpretation.

**Assessment.** Strong mention lifts coexist with role effects whose signs vary across constructions. Equal-word TextWorld controls retain a positive role contrast.

**Related experiment records.** E114; E106; E087; E080

**Historical verdict preserved.** True

**Next identifying test.** Hold length, proposition and object set fixed while varying task ownership.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-15](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-15); [b3ad5ea8c:notes/rq1_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq1_results.md); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [11eb7dba1:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/x2n_results.md)

## CE-16: The counterfactual real task leaves the point estimate close (difference not tested); the effect replicates on a yes/no question

**Status:** supported but requires narrower interpretation.

**Assessment.** Counterfactual and real task point estimates are close without an equivalence test. Binary direction replicates but question wording can alter composition.

**Related experiment records.** E087; E004

**Historical verdict preserved.** True

**Next identifying test.** Predefine an equivalence margin and pair question-free responses on the same games.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-16](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-16); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [2dec795cd:notes/research/paperA_cpu/EXP3_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_2026-12-22.md)

## CE-17: Claims in the prompt are read as evidence; the dissociation test was mixed

**Status:** supported but requires narrower interpretation.

**Assessment.** Denial and explicit location change outputs. Such changes can reflect answer cues as well as inferred state.

**Related experiment records.** E087; E111

**Historical verdict preserved.** True

**Next identifying test.** Separate assertion, source reliability and state report in balanced examples.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-17](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-17); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [b3ad5ea8c:notes/mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/mechanism2_results.md)

## CE-18: Not missing state information (mechanism diagnostic)

**Status:** undermined by the new analysis.

**Assessment.** A general dismissal of missing state information is unsupported. Cue-free competence fails, giving the decisive condition removes one Qwen contrast, and other Qwen effects survive registration.

**Related experiment records.** E087; E060; E078; E031; E039

**Historical verdict preserved.** True

**Next identifying test.** Hold format fixed and randomize whether sufficient state is visible, requiring valid action and state checks.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-18](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-18); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [11eb7dba1:notes/research/W3_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/W3_results.md); [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md); [3213a8d0f:notes/research/PA_SB_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/PA_SB_results_2026-12-15.md); [54a344557:notes/research/FU_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/FU_results_2026-12-15.md)

## CE-19: Mechanism battery: no single proposed account fits in any of three models

**Status:** supported but requires narrower interpretation.

**Assessment.** The tested sole accounts fail as specified. The ignore instruction reproduces much of Qwen’s signed shift and less in Llama. Mistral is secondary. A near-one mean ratio does not establish itemwise equality.

**Related experiment records.** E111; E080

**Historical verdict preserved.** True

**Next identifying test.** Pair the same items under mention, task and neutral with named-object position balanced. Report per-item differences as well as signed ratios.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1855](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1855); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/mechanism2_results.md); [11eb7dba1a7279c63fcf3378b4da23734fd731ca:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1a7279c63fcf3378b4da23734fd731ca/notes/research/x2n_results.md)

## CE-2: About half of Qwen3-8B's nats is prompt format (empty think block)

**Status:** supported and unchanged.

**Assessment.** Removing the empty block lowers the Qwen3-8B full mean from 6.12 to 3.31 nats. Standardized direction changes little.

**Related experiment records.** EXTRA-BEH-QW; E106

**Historical verdict preserved.** True

**Next identifying test.** Repeat in a native format with matched generation support.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-2](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-2); [485c01259:notes/qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/qwen_effect_audit_pipeline.md); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md)

## CE-20: Lexical-versus-semantic diagnostic: no pure account in any of 30 gated cells

**Status:** supported but requires narrower interpretation.

**Assessment.** No cell selected a pure explanation. Only 26 of 30 admitted cells reject all the single accounts. Three were ambiguous and one weak.

**Related experiment records.** E097; E111

**Historical verdict preserved.** True

**Next identifying test.** Verify lexical and semantic separation with nonfloor readouts.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-20](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-20); [b3ad5ea8c:notes/lexsem_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/lexsem_results.md); [b3ad5ea8c:notes/mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/mechanism2_results.md)

## CE-21: Natural bridge: provenance statements not readable; existence without naming removes a third or less (Llama)

**Status:** supported and unchanged.

**Assessment.** Provenance gates failed. Existence without naming partially attenuates Llama, while Qwen has too few eligible items.

**Related experiment records.** E100

**Historical verdict preserved.** True

**Next identifying test.** Pilot a provenance manipulation with passing comprehension and positive controls.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-21](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-21); [b3ad5ea8c:notes/bridge_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/bridge_results.md)

## CE-22: Controlled Bayesian house: goal against matched non-goal cue is not assessable at the target size

**Status:** not assessable.

**Assessment.** The Qwen3-8B and Llama-3.1-8B minimum detectable contrasts of 0.59 and 0.34 nats exceed goals near 0.10. Nondetection cannot establish matched-role equivalence.

**Related experiment records.** E101

**Historical verdict preserved.** True

**Next identifying test.** Increase independent wording families and require adequate precision before testing role equivalence.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1864](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1864); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/bayesenv_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/bayesenv_results.md)

## CE-23: Controlled Bayesian house: content-blind constants and one structured residual

**Status:** supported but requires narrower interpretation.

**Assessment.** Announced key versus coin shifts are positive in both models. A Qwen redundancy pattern remains detected but is environment sensitive. Unresolved slopes cannot prove an exactly constant response.

**Related experiment records.** E101; E037

**Historical verdict preserved.** True

**Next identifying test.** Cross reliability, neutral wording and hardware precision, with prespecified slope equivalence.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1867](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1867); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/bayesenv_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/bayesenv_results.md); [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/LS_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/LS_results_2026-12-15.md)

## CE-24: τ-bench authorization: stating the backend's rule removes none of Qwen's effect; Llama inconclusive

**Status:** supported but requires narrower interpretation.

**Assessment.** Only Qwen3-8B excludes a material average removal from the explicit backend rule. Both Llama controls fail.

**Related experiment records.** E105

**Historical verdict preserved.** True

**Next identifying test.** Cross backend authority with request identity after validating rule comprehension.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-24](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-24); [b3ad5ea8c:notes/tau_auth_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_auth_results.md)

## CE-25: Post-training: the Qwen3-8B base already has the effect and post-training raises it; the Llama lineage is not interpretable in plain text

**Status:** supported and unchanged.

**Assessment.** Both Qwen readouts increase within the qualified few-shot format. Llama base lacks admission even with the fallback.

**Related experiment records.** E096

**Historical verdict preserved.** True

**Next identifying test.** A qualified base-to-instruction comparison using the same prompt in another family.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#CE-25](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#CE-25); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/posttraining_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/posttraining_results.md)

## CE-26: No pipeline fault behind Qwen3-8B's 6.12 nats

**Status:** supported and unchanged.

**Assessment.** Independent scoring reproduced the original estimate. Large tail and template contributions remain substantive limitations.

**Related experiment records.** EXTRA-BEH-QW

**Historical verdict preserved.** True

**Next identifying test.** Reproduce in a second native prompt on the same GPU and batch shape.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-26](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-26); [485c01259:notes/qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/qwen_effect_audit_pipeline.md)

## CE-27: Reasoning (thinking mode): not determined

**Status:** unresolved.

**Assessment.** Reasoning changes spread, off-target outputs and directional prevalence. The original off baseline also differs slightly between summaries. Filled-block robustness in selected formats does not identify a reasoning mechanism.

**Related experiment records.** E087; E032

**Historical verdict preserved.** True

**Next identifying test.** Equalize response support and length, then compare replicated reasoning draws.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-27](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-27); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [f16812192:notes/research/PAR_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/f16812192/notes/research/PAR_results_2026-12-15.md)

## CE-28: Numerical sensitivity: confirmatory verdicts survive; four readings are fragile

**Status:** supported but requires narrower interpretation.

**Assessment.** All recomputable confirmatory decisions survived the archived comparison. The exact count of fragile readings depends on including descriptive changes, ungated labels and later updates.

**Related experiment records.** EXTRA-BEH-NUM; E098; E095

**Historical verdict preserved.** True

**Next identifying test.** Estimate item-specific numerical error with same-item repeated runs before calling tiny crossings reliable.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-28](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-28); [485c01259:notes/numerical_sensitivity.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/numerical_sensitivity.md); [b3ad5ea8c:notes/families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results.md); [b3ad5ea8c:notes/textcraft_r3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_results.md)

## CE-29: Interpretability pilot: replication achieved, localization partial, mechanism not achieved

**Status:** supported but requires narrower interpretation.

**Assessment.** Behavior reproduces. History patch share varies with mention and onset is interval-sensitive. Later probe conclusions lack a decisive activation edit.

**Related experiment records.** E108; E038

**Historical verdict preserved.** True

**Next identifying test.** Use matched neutral and other-object controls with preregistered specificity and recovery gates.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-29](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-29); [b3ad5ea8c:notes/interp_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/interp_results.md); [e3f0444c9:notes/research/IV2_results_qwen3-8b_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/e3f0444c9/notes/research/IV2_results_qwen3-8b_2026-12-15.md)

## CE-3: Qwen3-8B's step-0 concentration is enlarged by the think block, not shown to be caused by it alone

**Status:** supported and unchanged.

**Assessment.** The Qwen3-8B step-zero peak falls from 10.99 to 2.73 without the block. Step differences also occur on other questions and checkpoints.

**Related experiment records.** EXTRA-BEH-QW; E087; E041

**Historical verdict preserved.** True

**Next identifying test.** Vary block and position on a matched action mix.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-3](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-3); [485c01259:notes/qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/qwen_effect_audit_pipeline.md); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [6e854d07b:notes/research/paperA_cpu_prework_results.md](https://github.com/mandra-thomas/text-wm/blob/6e854d07b/notes/research/paperA_cpu_prework_results.md)

## CE-30: TextCraft round 1: confirmed for Qwen3-8B only; Llama-3.1-8B small and negative

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen alone met the intended replication. Llama’s negative average concentrates in completing crafts and its equivalence call is stack-sensitive.

**Related experiment records.** E103; EXTRA-BEH-NUM

**Historical verdict preserved.** True

**Next identifying test.** Measure paired movement by role and stock deficit on held-out recipes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-30](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-30); [b3ad5ea8c:notes/textcraft_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_results.md); [485c01259:notes/numerical_sensitivity.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/numerical_sensitivity.md)

## CE-31: TextCraft round 2: within-item penalty confirmed below zero in all three discriminating models

**Status:** supported and unchanged.

**Assessment.** All three models competent on the fixed-craft penalty show negative means. Llama’s other contrasts lack equivalent qualification and Qwen’s descriptive rule changes by stack.

**Related experiment records.** E102; EXTRA-BEH-NUM

**Historical verdict preserved.** True

**Next identifying test.** Repeat with naming and completion independently manipulated.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-31](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-31); [b3ad5ea8c:notes/textcraft_r2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r2_results.md); [485c01259:notes/numerical_sensitivity.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/numerical_sensitivity.md)

## CE-32: TextCraft round 3: the penalty does not replicate in contemporary models

**Status:** supported but requires narrower interpretation.

**Assessment.** The universal penalty fails. Ministral retains it, Gemma 31B reverses it, Gemma 12B is unresolved and both Qwen calls are fragile.

**Related experiment records.** E095; E094

**Historical verdict preserved.** True

**Next identifying test.** Replicate on multiple checkpoints within each release line and identical hardware.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-32](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-32); [b3ad5ea8c:notes/textcraft_r3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_results.md); [b3ad5ea8c:notes/textcraft_r3_interim_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_interim_results.md)

## CE-33: TextCraft discrimination, matched within role (post-course re-analysis, listed here for completeness)

**Status:** unresolved.

**Assessment.** This is a pointer to the matched reanalysis. Small within-role changes differ across checkpoints and cannot establish universal cost.

**Related experiment records.** E086

**Historical verdict preserved.** True

**Next identifying test.** Collect within-history success and failure controls with balanced completion roles.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-33](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-33); [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md)

## CE-34: τ-bench retail: ALFWorld direction in both models, size met by one; not a replication

**Status:** supported but requires narrower interpretation.

**Assessment.** The first-token failure contrast is 3.98 nats for Qwen3-8B and 0.47 for Llama. Only Qwen meets size and its successful witness moves more. The joint replication fails.

**Related experiment records.** E113; E104

**Historical verdict preserved.** True

**Next identifying test.** Match witness and failure calls per user, with both task lines compared against the same neutral call description.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1906](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1906); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/tau_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/tau_results.md); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/tau_families_results.md)

## CE-35: τ-bench families: Llama-3.2-3B replicates the direction as a shared shift; Mistral-7B not interpretable

**Status:** supported but requires narrower interpretation.

**Assessment.** Llama 3.2 3B retail failure shift +0.99 and working-call witness +1.07 support shared direction. Mistral AUC 0.58 fails. Shared means alone leave item turnover unknown.

**Related experiment records.** E104

**Historical verdict preserved.** True

**Next identifying test.** On independently admitted calls compare paired movement and conditional correction by outcome.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#CE-35](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#CE-35); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/tau_families_results.md)

## CE-36: ScienceWorld cannot host the main test (paused)

**Status:** not assessable.

**Assessment.** The sampled ScienceWorld failures were too scarce and nearly all generic parser replies. No usable target contrast.

**Related experiment records.** EXTRA-BEH-SCI

**Historical verdict preserved.** True

**Next identifying test.** Validate a new action generator and parser-reply diversity before scoring.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-36](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-36); [485c01259:README.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/README.md)

## CE-37: RQ3: H3 not supported in a design that could not test the question well

**Status:** unresolved.

**Assessment.** The final interaction interval spans zero and retaining even correct predictions changes success. Injected errors do not identify the task pathway.

**Related experiment records.** E092; E093

**Historical verdict preserved.** True

**Next identifying test.** Use equal context budgets and independent error scheduling with sufficient opportunities.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-37](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-37); [b3ad5ea8c:notes/rq3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq3_results.md); [b3ad5ea8c:notes/realwm_50_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/realwm_50_results.md)

## CE-38: Decision simulation Stage 1a: a task-aware verifier can be pushed into choosing failing actions on fixed menus

**Status:** supported but requires narrower interpretation.

**Assessment.** On constructed menus Qwen3-8B aware minus blind increases failure by 19.5 points, Llama-3.1-8B 1.1 with interval crossing zero. The other three are post hoc. Menu changes shrink cost. Blind, neutral and no-verifier policies are distinct.

**Related experiment records.** E112; E110

**Historical verdict preserved.** True

**Next identifying test.** Estimate exposure-weighted effects on naturally generated menus, keeping chooser and task fixed.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1920](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1920); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/decisionsim_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/decisionsim_results.md); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/decisionsim_agent_results.md)

## CE-39: Stage 1b: the bias rarely reaches this agent's own decisions

**Status:** supported but requires narrower interpretation.

**Assessment.** Llama and Mistral show little net change under early proposal priority. Broader policies and Qwen contradict a general no-decision claim.

**Related experiment records.** E110; EXTRA-BEH-FORCE; EXTRA-BEH-DSPA

**Historical verdict preserved.** True

**Next identifying test.** Measure exposure, gross switches and execution on a new actor-policy sample.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-39](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-39); [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md); [485c01259:notes/decisionsim_agent_exposure.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/decisionsim_agent_exposure.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## CE-4: The effect is present in direction in every competent first-wave model (wave A plus Qwen3 sizes)

**Status:** supported but requires narrower interpretation.

**Assessment.** Positive signed means in eight competent first-wave models do not imply a majority of items. Qwen3-4B yes/no positive share 0.491 and Llama-3.2-1B fails qualification.

**Related experiment records.** E109; E087

**Historical verdict preserved.** True

**Next identifying test.** Re-score independent balanced items and report the signed and absolute paired distributions plus ties per model.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1806](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1806); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/families_results.md); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/exploratory_results.md)

## CE-40: Under forced choice on encounter states the bias reaches rankings

**Status:** supported and unchanged.

**Assessment.** Forced ranking changes Llama and Mistral encounter choices but also changes the blind policy, on only 22 games.

**Related experiment records.** EXTRA-BEH-FORCE; E110

**Historical verdict preserved.** True

**Next identifying test.** Randomize ranking versus first-acceptable selection with common menus.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-40](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-40); [485c01259:notes/decisionsim_agent_exposure.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/decisionsim_agent_exposure.md); [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md)

## CE-41: Option C closed loop: no reliable success difference; yes/no secondary harms invalid actions, attribution not identifiable

**Status:** supported but requires narrower interpretation.

**Assessment.** Primary success change remains unresolved. Secondary invalids rose, but the Yes question also rejects working first moves and attribution fails.

**Related experiment records.** E107; E004

**Historical verdict preserved.** True

**Next identifying test.** Re-run a qualified matched closed loop using physical transition predictions.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-41](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-41); [b3ad5ea8c:notes/optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/optionc_results.md); [2dec795cd:notes/research/paperA_cpu/EXP3_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_2026-12-22.md)

## CE-42: A natural world model in the loop makes mostly false-success errors

**Status:** supported but requires narrower interpretation.

**Assessment.** Many true failures are called successes in 50 games. This is conditional on visits and parsing with no task intervention.

**Related experiment records.** E093

**Historical verdict preserved.** True

**Next identifying test.** Pair generation conditions on fixed histories with independent labels.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-42](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-42); [b3ad5ea8c:notes/realwm_50_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/realwm_50_results.md)

## CE-43: A real agent rarely proposes the failures RQ2 tests

**Status:** supported but requires narrower interpretation.

**Assessment.** Strict target exposure is rare for this greedy agent. The proposal-first census and sampled candidate lists use different denominators.

**Related experiment records.** E087; E110; EXTRA-BEH-D; E024

**Historical verdict preserved.** True

**Next identifying test.** Log first proposals and full lists separately for several competent actors.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-43](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-43); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md); [e480d39b4:notes/research/D_exposure_design.md](https://github.com/mandra-thomas/text-wm/blob/e480d39b4/notes/research/D_exposure_design.md); [ad8ec5e3a:notes/research/natcons_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ad8ec5e3a/notes/research/natcons_results_2026-12-15.md)

## CE-5: Wave B: the yes/no item share is positive in all six newer models; the two-candidate effect is not positive for Qwen3.8-27B

**Status:** supported but requires narrower interpretation.

**Assessment.** All six newer yes/no shares exceed one half. Qwen3.8-27B two-candidate −0.02 nats with interval −0.08 to 0.03 fails positivity without proving zero movement. Across waves the corrected majority count is thirteen of fourteen.

**Related experiment records.** E098

**Historical verdict preserved.** True

**Next identifying test.** Use higher-precision paired scoring and independent reply sets for the near-zero Qwen result.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1809](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1809); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/families_waveb_results.md)

## CE-6: Wave B: base and instruct match for Qwen3.5-9B; Ministral 3 moves fewer failures than Mistral 7B

**Status:** supported and unchanged.

**Assessment.** Matched plain Qwen3.5 shares satisfy the five-point rule. Ministral trails Mistral by 8.8 points. This concerns directional prevalence.

**Related experiment records.** E098; E099

**Historical verdict preserved.** True

**Next identifying test.** Compare absolute movement on the same cases under identical prompting.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-6](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-6); [b3ad5ea8c:notes/families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results.md); [b3ad5ea8c:notes/families_waveb_results_interim.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results_interim.md)

## CE-7: Practical size depends on calibration

**Status:** supported but requires narrower interpretation.

**Assessment.** No-to-Yes flips range from 0.2% for Qwen3-8B to 37.5% for Mistral. Distance to the threshold matters alongside movement. Threshold location is not a calibration test and gross changes require both directions.

**Related experiment records.** E109; E087; E003

**Historical verdict preserved.** True

**Next identifying test.** Compare signed displacement, threshold distance, opposing flips and held-out event calibration separately.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1815](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1815); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/families_results.md); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/exploratory_results.md); [fce9fde2addaf2924d98d0406ba17fb8eaffff0e:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2addaf2924d98d0406ba17fb8eaffff0e/notes/research/measurement_framework_results_2026-12-23.md)

## CE-8: Nats are not comparable across models; standardized, Qwen3-8B is close to the other competent models

**Status:** supported but requires narrower interpretation.

**Assessment.** Shift-SD scaling narrows the Qwen and Llama comparison but normalizes by intervention variability. Their conditional shares and threshold crossings diverge.

**Related experiment records.** EXTRA-BEH-QW; E109; E003

**Historical verdict preserved.** True

**Next identifying test.** Use pre-intervention scale and report support retained after margin restriction.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#CE-8](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#CE-8); [485c01259:notes/qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/qwen_effect_audit_pipeline.md); [b3ad5ea8c:notes/families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## CE-9: Qwen3 size series: present at every size; the logged "no growth" prediction failed; standardized flat only partly

**Status:** supported but requires narrower interpretation.

**Assessment.** The all-size growth prediction failed. Among competent 4B through 32B the nats estimates decline, and the 14B standardized plain-text reading differs from 8B. The 32B plain-text contrast is missing.

**Related experiment records.** E087

**Historical verdict preserved.** True

**Next identifying test.** Cross every qualified size with both prompts and common matched neutral items.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1821](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1821); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/exploratory_results.md)

## K-1: The effect exists in ALFWorld

**Status:** strengthened by additional evidence.

**Assessment.** New ALFWorld games confirm the candidate-string contrast for both original models. Both task lines increase relative success scores over exploration in the new sample. X1 reuses RQ2.

**Related experiment records.** E106; E021; E083

**Historical verdict preserved.** True

**Next identifying test.** Confirm generation on a disjoint split with a qualified blind classifier.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-1](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-1); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md); [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## K-10: Remedy by training: not testable in the pilot

**Status:** not assessable.

**Assessment.** Pilot nuisance dependence 0.0068 below the primary 0.03 floor. Twin absolute dependence fell under selective and nonselective copies. The successors failed competence or certification. B soft-target results are limited by weak retry recognition.

**Related experiment records.** EXTRA-MIT-SI; E066; E065; E064; E079; E074

**Historical verdict preserved.** True

**Next identifying test.** Certify an untreated learner on fresh seeds with simultaneous discrimination and supported nuisance dependence, then compare selective training with matched duplication and nonselective dose.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1478](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1478); [31901a9e5eed7b73a229d637fb1a9cfce52ec0a3:notes/research/SI_pilot_runs.md](https://github.com/mandra-thomas/text-wm/blob/31901a9e5eed7b73a229d637fb1a9cfce52ec0a3/notes/research/SI_pilot_runs.md); [bf75a2736ef103e275e3c3504ce637b9f2f911f4:notes/research/SI2_results.md](https://github.com/mandra-thomas/text-wm/blob/bf75a2736ef103e275e3c3504ce637b9f2f911f4/notes/research/SI2_results.md); [1fe47e5c54cc8f21abc14cc34ed181196d135192:notes/research/SI2c_results.md](https://github.com/mandra-thomas/text-wm/blob/1fe47e5c54cc8f21abc14cc34ed181196d135192/notes/research/SI2c_results.md); [fc91b936816449aafc440afc438386df32f34192:notes/research/SIcal_results.md](https://github.com/mandra-thomas/text-wm/blob/fc91b936816449aafc440afc438386df32f34192/notes/research/SIcal_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md)

## K-11: Scale dependence is a finding in its own right

**Status:** strengthened by additional evidence.

**Assessment.** Changing the denominator, saturation and distance to the cutoff alter comparisons. Gemma’s large state-study score changes coexist with tiny conditional share changes.

**Related experiment records.** E084; E085; E088; E083; E082; E003; E014

**Historical verdict preserved.** True

**Next identifying test.** Retain raw scores, fixed neutral dispersion, rank and decision outcomes on identical items.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-11](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-11); [ecbe222ca:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/entries_P2_P3_P4_Np_results.md); E085; E088; [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [54a344557:notes/research/QF_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/QF_results_2026-12-16.md)

## K-12: Rational use of the task line under the model's own beliefs: evidence on both sides

**Status:** unresolved.

**Assessment.** F3 fails all location gates. F3b limits its negative reading to qualified Qwen chat. BG lacks any qualified residual decomposition. State-answer shifts under the same stated posterior narrow a progress-only account without observing private beliefs.

**Related experiment records.** E077; E069; E019; E006; E037

**Historical verdict preserved.** True

**Next identifying test.** Independently validate state and conditional transition forecasts, then test correspondence on matched novel items with adequate propagation support.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1541](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1541); [52c48f403bd2ceae7ae64bf8940ea97ef4bde774:notes/research/F3_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403bd2ceae7ae64bf8940ea97ef4bde774/notes/research/F3_results.md); [52c48f403bd2ceae7ae64bf8940ea97ef4bde774:notes/research/F3b_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403bd2ceae7ae64bf8940ea97ef4bde774/notes/research/F3b_results.md); [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/BG_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/BG_results_2026-12-16.md); [ec272055c36c44ea5f6f98883c863897619b468a:notes/research/paperA_cpu/EXP1b_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/ec272055c36c44ea5f6f98883c863897619b468a/notes/research/paperA_cpu/EXP1b_results_2026-12-23.md); [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/LS_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/LS_results_2026-12-15.md)

## K-13: "Settled" describes the game; whether the model registers the settling evidence varies

**Status:** supported but requires narrower interpretation.

**Assessment.** Settlement and model registration remain distinct. The earlier absence of registered dependence is superseded by Qwen3-8B PA-SB and FU, conditional on their measured report tests. Other models show sparse or reversed patterns.

**Related experiment records.** E078; E077; E031; E014; E039; E038

**Historical verdict preserved.** True

**Next identifying test.** Cross independent state elicitation with action visibility and polarity, requiring reliability on both.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-13](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-13); [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md); [52c48f403:notes/research/F3_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403/notes/research/F3_results.md); [3213a8d0f:notes/research/PA_SB_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/PA_SB_results_2026-12-15.md); [54a344557:notes/research/QF_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/QF_results_2026-12-16.md); [54a344557:notes/research/FU_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/FU_results_2026-12-15.md); [e3f0444c9:notes/research/IV2_results_qwen3-8b_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/e3f0444c9/notes/research/IV2_results_qwen3-8b_2026-12-15.md)

## K-14: In the house world, privileged logging data cause excess task dependence on uncertain outcomes, and on failed retries it carries over to settled outcomes

**Status:** strengthened by additional evidence.

**Assessment.** Randomized logging, replication and sign reversal strongly support a data-induced open component. Settled retry spread survives on three pretrained checkpoints. Its size, sign across settlement types and action cost vary.

**Related experiment records.** E079; E074; E073; E068; E071; E047; E020; E010; E009

**Historical verdict preserved.** True

**Next identifying test.** External qualified learner and independent history types with matched logging interventions.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#K-14](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#K-14); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md); [cd481a1df54e26eee38adcd4cde51a8660cf8ea0:notes/research/B7Bt_results.md](https://github.com/mandra-thomas/text-wm/blob/cd481a1df54e26eee38adcd4cde51a8660cf8ea0/notes/research/B7Bt_results.md); [e2b709debadd0605229b9beaf2cb2e53d90429fe:notes/research/FAM_results.md](https://github.com/mandra-thomas/text-wm/blob/e2b709debadd0605229b9beaf2cb2e53d90429fe/notes/research/FAM_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/DR_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/DR_results.md); [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR3_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR3_results.md); [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/theory_lowdose_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/theory_lowdose_results.md); [58dff2490b588684dc2447812025c2ba886d61a3:notes/research/PB_E3A_results.md](https://github.com/mandra-thomas/text-wm/blob/58dff2490b588684dc2447812025c2ba886d61a3/notes/research/PB_E3A_results.md); [952c1a774b39e61d0ccf3b4500f34e9e749b6524:notes/research/PB_ST_results.md](https://github.com/mandra-thomas/text-wm/blob/952c1a774b39e61d0ccf3b4500f34e9e749b6524/notes/research/PB_ST_results.md)

## K-2: Breadth across models in ALFWorld: positive mean in every competent model; most failures moved in 13 of 14

**Status:** supported but requires narrower interpretation.

**Assessment.** The historical 14-model binary mean remains positive. Only 13 move most items. Qwen3-4B has 49.1% upward movement. Qwen3.8-27B lacks a reliable full-string effect.

**Related experiment records.** E109; E098; E087; E032; E022

**Historical verdict preserved.** True

**Next identifying test.** Audit common failures by step, channel and fixed baseline scale, with all original model gates.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-2](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-2); [b3ad5ea8c:notes/families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_results.md); [b3ad5ea8c:notes/families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results.md); [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md); [f16812192:notes/research/PAR_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/f16812192/notes/research/PAR_results_2026-12-15.md); [f595d3e25:notes/research/neutral_split_results.md](https://github.com/mandra-thomas/text-wm/blob/f595d3e25/notes/research/neutral_split_results.md)

## K-3: The effect depends on prompt format and readout; in raw transcripts its sign depends on lineage

**Status:** supported but requires narrower interpretation.

**Assessment.** Raw transcript OLMo scores can turn negative in the continuation. No checkpoint passes the cue-balanced transcript qualification. A sign difference on these strings cannot establish a lineage-specific belief. Gemma qualifies on a separate question-free format.

**Related experiment records.** E090; E081; E063; E067; E008

**Historical verdict preserved.** True

**Next identifying test.** Cross format within the same models with independent semantic class coverage and cue-balanced competence.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1242](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1242); [49e9b703421e0174eadee6b7a0ea305b7416b7d7:notes/research/C_results.md](https://github.com/mandra-thomas/text-wm/blob/49e9b703421e0174eadee6b7a0ea305b7416b7d7/notes/research/C_results.md); [7c0d9a6224619c8816a21d7bccbb852d370ecedc:notes/research/x2_d1_tx_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a6224619c8816a21d7bccbb852d370ecedc/notes/research/x2_d1_tx_results.md); [f43c3452bf0cc5e7228c974c98585bdd106e2be2:notes/research/T_stages_results.md](https://github.com/mandra-thomas/text-wm/blob/f43c3452bf0cc5e7228c974c98585bdd106e2be2/notes/research/T_stages_results.md); [7c0d9a6224619c8816a21d7bccbb852d370ecedc:notes/research/FM_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a6224619c8816a21d7bccbb852d370ecedc/notes/research/FM_results.md); [c5205d3ba819c2db3012e43334bf83d08e96dbc0:notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/c5205d3ba819c2db3012e43334bf83d08e96dbc0/notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md)

## K-4: In ALFWorld chat prompts no discrimination cost is detected on average; one model shows a determined narrowing

**Status:** supported but requires narrower interpretation.

**Assessment.** X1’s fixed-model cost remains unresolved. Llama loses mean gap despite AUC gain. Broader feasible-action menus show discrimination losses for some models under a different reference.

**Related experiment records.** E083; E003; EXTRA-BEH-C5; EXTRA-BEH-DSPA

**Historical verdict preserved.** True

**Next identifying test.** Cross history recency with outcome under balanced evidence and qualify each endpoint separately.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-4](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-4); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [b09ea532f:notes/research/c5_cue_baseline.md](https://github.com/mandra-thomas/text-wm/blob/b09ea532f/notes/research/c5_cue_baseline.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## K-5: Generality beyond ALFWorld: the shift on failures recurs, with model- and environment-specific boundaries

**Status:** supported but requires narrower interpretation.

**Assessment.** Positive effects recur under particular retail and TextWorld protocols. Retail Llama-3.1 misses the original size rule. Recipe roles and modern releases show both signs. BabyAI has no admitted cell.

**Related experiment records.** E113; E104; E103; E095; E082; E026

**Historical verdict preserved.** True

**Next identifying test.** Use matched actions, evidence and readouts across domains with competence checked first.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-5](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-5); [b3ad5ea8c:notes/tau_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_results.md); [b3ad5ea8c:notes/tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_families_results.md); [b3ad5ea8c:notes/textcraft_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_results.md); [b3ad5ea8c:notes/textcraft_r3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_results.md); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [0ffed2376:notes/research/X34v2_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/0ffed2376/notes/research/X34v2_results_2026-12-15.md)

## K-6: Failure-specificity is established in no environment

**Status:** unresolved.

**Assessment.** Cue-independent failure specificity remains unestablished. The original register update already acknowledged TextWorld discrimination cost while preserving the cue confound. Logged choice losses, including threshold changes at fixed ranking, do not identify a failure-specific mechanism. Original X2 findings are not fresh contradictory evidence.

**Related experiment records.** E082; E083; E086; E003; EXTRA-BEH-DSPA; EXTRA-BEH-C5

**Historical verdict preserved.** True

**Next identifying test.** Independently vary failure truth and visibility while crossing both task lines with exploration.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-6](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-6); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## K-7: Mechanism: not explained by missing facts alone; no single content account; no mechanism identified

**Status:** supported but requires narrower interpretation.

**Assessment.** The content battery rejects simple single accounts. W3 removes the shift for Qwen3-8B but leaves a scale-dependent OLMo residual. Explicit posterior still leaves state shifts in Qwen3-8B. Supplying facts is not uniformly ineffective.

**Related experiment records.** E111; E080; E060; E034; E006

**Historical verdict preserved.** True

**Next identifying test.** Cross truthful and sham state information with identical-length cue paraphrases and separate state and action checks.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L1352](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L1352); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/mechanism2_results.md); [11eb7dba1a7279c63fcf3378b4da23734fd731ca:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1a7279c63fcf3378b4da23734fd731ca/notes/research/x2n_results.md); [11eb7dba1a7279c63fcf3378b4da23734fd731ca:notes/research/W3_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1a7279c63fcf3378b4da23734fd731ca/notes/research/W3_results.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_expanded_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_expanded_2026-12-15.md); [ec272055c36c44ea5f6f98883c863897619b468a:notes/research/paperA_cpu/EXP1b_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/ec272055c36c44ea5f6f98883c863897619b468a/notes/research/paperA_cpu/EXP1b_results_2026-12-23.md)

## K-8: Origin: present before post-training in one lineage; raised by trajectory fine-tuning; task-line randomization reduces it on probability scales

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen shows dependence before instruction tuning. Both natural trajectory studies show gains, with strong probability attenuation after randomization and loss of legitimate use. Other checkpoints depend on readout and admission.

**Related experiment records.** E096; E091; E085; E062; E090; E063

**Historical verdict preserved.** True

**Next identifying test.** Crossed policy randomization and intact evidence controls on a fresh cue-balanced game sample.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#K-8](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#K-8); [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/posttraining_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/posttraining_results.md); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md); [f3460de0b30f4322093264b635356bd83de9e56b:notes/research/A2_results.md](https://github.com/mandra-thomas/text-wm/blob/f3460de0b30f4322093264b635356bd83de9e56b/notes/research/A2_results.md); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2_results.md); [49e9b703421e0174eadee6b7a0ea305b7416b7d7:notes/research/C_results.md](https://github.com/mandra-thomas/text-wm/blob/49e9b703421e0174eadee6b7a0ea305b7416b7d7/notes/research/C_results.md); [f43c3452bf0cc5e7228c974c98585bdd106e2be2:notes/research/T_stages_results.md](https://github.com/mandra-thomas/text-wm/blob/f43c3452bf0cc5e7228c974c98585bdd106e2be2/notes/research/T_stages_results.md)

## K-9: Agent consequences: no decision effect detected with natural candidates, and none could be tested at adequate power

**Status:** undermined by the new analysis.

**Assessment.** Early strict-target natural studies remain exposure limited. Fresh logged ALFWorld with-list menus show extra failures against omission (Mistral excludes zero but not the0.15 material lower-bound criterion; Qwen3.5 and secondary Qwen3-8B increase; Gemma unresolved). Controlled Qwen3.5 crafting shows extra steps against omission and exploration. These findings supersede a blanket absence of decision effects, not the failed natural-episode or no-list gates.

**Related experiment records.** E092; E110; E107; EXTRA-BEH-AH; E024; EXTRA-BEH-DSPA; EXTRA-BEH-DSCL; EXTRA-BEH-DSLLM; E025; E023; EXTRA-BEH-DSNL

**Historical verdict preserved.** True

**Next identifying test.** Use a qualified natural proposer with prospectively sufficient mixed exposure and full paired episodes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#K-9](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#K-9); [b3ad5ea8c:notes/rq3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq3_results.md); [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md); [b3ad5ea8c:notes/optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/optionc_results.md); [7e8a1532a:notes/research/agent_harm_design.md](https://github.com/mandra-thomas/text-wm/blob/7e8a1532a/notes/research/agent_harm_design.md); [ad8ec5e3a:notes/research/natcons_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ad8ec5e3a/notes/research/natcons_results_2026-12-15.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md); [e48852869:notes/research/DS/dscl_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_depdag/report.md); [e48852869:notes/research/DS/dscl_llm_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_llm_depdag/report.md); [e98c63583:notes/research/harm_causal_results.md](https://github.com/mandra-thomas/text-wm/blob/e98c63583/notes/research/harm_causal_results.md)

## NEW-AUDIT-MIT-1: Archived mitigation establishes deployable selective correction.

**Status:** unresolved.

**Assessment.** No deployable intervention clears the exploratory screen without cautions; even the sole unflagged privileged true-state entry lacks method-specific neutral and downstream comparisons. Absence of a successful screen does not establish impossibility.

**Related experiment records.** NEW-AUDIT-MIT

**Historical verdict preserved.** True

**Next identifying test.** Independent nuisance, method-specific neutral competence and legitimate-evidence tests with externally justified margins.

**Sources.** MIT_analysis_v2/README.md; MIT_summary/magnitude_summary.json; mitigation_results.md; reviews/MIT_RESULTS_REVIEW.md

## NEW-AUDIT-MIT-2: Reductions in signed effects can coexist with genuine magnitude reduction and increased cancellation.

**Status:** previously underestimated or overlooked.

**Assessment.** Llama relevance instruction on open uninformative histories reduces both magnitude definitions while increasing cancellation between question forms; Gemma reasoning reduces open nuisance magnitude while overshooting exact evidence response. The two explanations are not mutually exclusive.

**Related experiment records.** NEW-AUDIT-MIT

**Historical verdict preserved.** True

**Next identifying test.** Confirm on fresh matched transitions and higher-precision scoring.

**Sources.** MIT_analysis_v2/README.md; MIT_summary/magnitude_summary.json; mitigation_results.md; reviews/MIT_RESULTS_REVIEW.md

## NEW-AUDIT-PB-1: Episode-source forecasts outperform step-source and zero-change forecasts on the fixed paired panel.

**Status:** strengthened by additional evidence.

**Assessment.** All six comparisons across the two worlds and equal-world average pass Holm correction. These are retrospective seed-level forecast comparisons; the gain over zero is concentrated at empty histories.

**Related experiment records.** NEW-AUDIT-PB

**Historical verdict preserved.** True

**Next identifying test.** Prospective matched nonempty histories with frozen component forecasts.

**Sources.** PB_analysis/report.md; PB_analysis/metrics.json; training_results.md; reviews/PB_RESULTS_REVIEW.md

## NEW-AUDIT-PB-2: Episode-source forecasts add predictive value beyond history length.

**Status:** unresolved.

**Assessment.** All three length-control comparisons are unresolved; negative squared-gain point estimates establish neither loss nor equivalence. Positive within-length covariance is offset by an amplitude penalty.

**Related experiment records.** NEW-AUDIT-PB

**Historical verdict preserved.** True

**Next identifying test.** Fresh within-length matched histories and fixed forecasts, paired seeds and independently sized uncertainty.

**Sources.** PB_analysis/report.md; PB_analysis/metrics.json; training_results.md; reviews/PB_RESULTS_REVIEW.md

## NEW-AUDIT-PB-3: Greater exploration attenuates absolute training-induced task excess on this panel.

**Status:** strengthened by additional evidence.

**Assessment.** The mixture increases absolute named-minus-other excess at both rates. The increase is larger at 20% than 50% by 0.3227 nats in the task-uninformative world and 0.2381 in the task-informative world; descriptive paired intervals exclude zero. This is not elimination, an internal mechanism, or realized decision harm.

**Related experiment records.** NEW-AUDIT-PB

**Historical verdict preserved.** True

**Next identifying test.** Fresh support-matched transition families with exact normative references and separate decision evaluation.

**Sources.** PB_analysis/report.md; PB_analysis/metrics.json; training_results.md; reviews/PB_RESULTS_REVIEW.md

## NEW-B1-1: Qwen3.5 outcome-reply verification increases logged crafting failures against task omission at the primary cutoff.

**Status:** supported but requires narrower interpretation.

**Assessment.** Question-free logged decision cost is established against omission at the primary cutoff; neutral context contributes substantially. This is fixed-visit replay, not a new closed-loop trajectory or universal cutoff effect. Primary increase 0.433 [0.273,0.593]; twenty-percent-cutoff interval spans zero.

**Related experiment records.** EXTRA-BEH-B1; EXTRA-ROOT-QFL

**Historical verdict preserved.** True

**Next identifying test.** Use the existing QFL design to test fresh closed-loop outcomes; preserve its own gates and references.

**Sources.** [0f208e3f2d1fa0f38b5b365188a8e225dc68aa85:notes/research/DS/13_b1_outcome_resume_deviation.md](https://github.com/mandra-thomas/text-wm/blob/0f208e3f2d1fa0f38b5b365188a8e225dc68aa85/notes/research/DS/13_b1_outcome_resume_deviation.md); [0f208e3f2d1fa0f38b5b365188a8e225dc68aa85:notes/research/DS/outcome_fmt_b1/report.md](https://github.com/mandra-thomas/text-wm/blob/0f208e3f2d1fa0f38b5b365188a8e225dc68aa85/notes/research/DS/outcome_fmt_b1/report.md)

## NEW-BG-1: The relative state and conditional-outcome contributions cannot be identified in the seven-model graded study.

**Status:** not assessable.

**Assessment.** Six models miss the graded prerequisite, while the one passing model fails coherence. The seven residual decompositions stay blocked.

**Related experiment records.** E019

**Historical verdict preserved.** True

**Next identifying test.** Require adequate graded response and independent coherence before applying the decomposition.

**Sources.** [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/BG_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/BG_results_2026-12-16.md)

## NEW-CL2-1: A general prompted-house planner cost has not been established.

**Status:** unresolved.

**Assessment.** Only Qwen3.8’s house cell qualifies. Calibration and reference choice alter attribution. Lower episode regret is concentrated in a few episodes.

**Related experiment records.** E018; E040

**Historical verdict preserved.** True

**Next identifying test.** Check sensitivity to two independently validated neutral prompts and a prespecified calibration policy.

**Sources.** [8c138e86d:notes/research/CL2_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/8c138e86d/notes/research/CL2_results_2026-12-16.md); [a9250f051:notes/research/CL_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a9250f051/notes/research/CL_results_2026-12-15.md)

## NEW-COR-1: Hidden-information correction is selective by the frozen pooled test.

**Status:** supported but requires narrower interpretation.

**Assessment.** Three privileged weights pass five parts in the informative world. Most advantage over pooled shrinkage follows the take versus look split. The deployable family fails.

**Related experiment records.** E011; E028

**Historical verdict preserved.** True

**Next identifying test.** Require within-kind advantage, neutral competence, legitimate retention and regret separately on fresh data.

**Sources.** [367d890cb91089b3685a7949b957b238b53d5568:notes/research/PB_COR_results.md](https://github.com/mandra-thomas/text-wm/blob/367d890cb91089b3685a7949b957b238b53d5568/notes/research/PB_COR_results.md); [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/TG_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/TG_results.md)

## NEW-COR-2: Open prediction repair can coexist with poorer planning and degraded neutral recognition.

**Status:** previously underestimated or overlooked.

**Assessment.** Exact weights improve information gathering but worsen total regret in the informative world. Settled recognition falls even at neutral.

**Related experiment records.** E011

**Historical verdict preserved.** True

**Next identifying test.** Evaluate neutral and goal-conditioned decision routes under equal settled competence.

**Sources.** [367d890cb91089b3685a7949b957b238b53d5568:notes/research/PB_COR_results.md](https://github.com/mandra-thomas/text-wm/blob/367d890cb91089b3685a7949b957b238b53d5568/notes/research/PB_COR_results.md)

## NEW-DSCL-1: A task-aware verifier can delay completion in a functioning controlled crafting loop.

**Status:** supported and unchanged.

**Assessment.** Controlled Qwen3.5 incurs 2.678 extra steps versus omission and 2.872 versus exploration. Qwen3-8B improves versus omission but worsens versus exploration. Mistral and Gemma remain unresolved.

**Related experiment records.** EXTRA-BEH-DSDEV; EXTRA-BEH-DSCL

**Historical verdict preserved.** True

**Next identifying test.** Replicate on a disjoint dependency graph with prospectively selected models and proposer.

**Sources.** [e48852869:notes/research/DS/dscl_dev_qual/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_dev_qual/report.md); [e48852869:notes/research/DS/dscl_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_depdag/report.md)

## NEW-DSCL-2: Correcting feasible prerequisite suppression is sufficient to improve this controlled policy, with causal shares unidentified.

**Status:** supported but requires narrower interpretation.

**Assessment.** Restoring suppressed scores more than recovers the Qwen3.5 baseline and beats shams. This uses ground-truth labels and changes the subsequent trajectory.

**Related experiment records.** EXTRA-BEH-DSCOR; EXTRA-BEH-DSCL

**Historical verdict preserved.** True

**Next identifying test.** Evaluate a label-free suppression detector against matched changes at equal intervention rates.

**Sources.** [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md); [e48852869:notes/research/DS/dscl_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_depdag/report.md)

## NEW-DSLLM-1: An episode-step penalty under self-proposed crafting actions remains unassessable.

**Status:** not assessable.

**Assessment.** The self-proposed blind policy fails to improve primary steps despite a favorable development point estimate. The secondary failure increase remains reportable independently.

**Related experiment records.** EXTRA-BEH-DSLLM; EXTRA-BEH-DSDEV

**Historical verdict preserved.** True

**Next identifying test.** Qualify a self-proposer and verifier with reliable improvement in the target endpoint.

**Sources.** [e48852869:notes/research/DS/dscl_llm_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_llm_depdag/report.md); [e48852869:notes/research/DS/dscl_dev_qual/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_dev_qual/report.md)

## NEW-DSPA-1: The task line can increase failing logged-menu choices against task omission beyond the earlier strict settled-target definition.

**Status:** strengthened by additional evidence.

**Assessment.** Against omission, Qwen3.5-9B increases failures0.629 [0.336,0.957] and secondary Qwen3-8B 0.607. Mistral increases 0.257 [0.093,0.443], excluding zero but not clearing the0.15 lower-bound materiality criterion; neutral-versus-omission is already0.171. Gemma is unresolved. No established Mistral harm against neutral follows. Reproduction covers feasibility, not regret.

**Related experiment records.** EXTRA-BEH-DSPA; EXTRA-BEH-DSCF; EXTRA-BEH-DSE; E024

**Historical verdict preserved.** True

**Next identifying test.** Evaluate a competent actor over full trajectories and preserve oracle labels for every candidate.

**Sources.** [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md); [e48852869:notes/research/DS/dspa_withlist_cf/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist_cf/report.md); [e48852869:notes/research/DS/04_existing_data_analyses.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/04_existing_data_analyses.md); [ad8ec5e3a:notes/research/natcons_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ad8ec5e3a/notes/research/natcons_results_2026-12-15.md)

## NEW-DSR-1: Effects of task context on search cost through predicted revelations are not assessable.

**Status:** not assessable.

**Assessment.** All seven fail the blind search competence test. No comparison can support a claim about task-driven reveal cost.

**Related experiment records.** E013; E012

**Historical verdict preserved.** True

**Next identifying test.** Qualify a search predictor against uniform and object-agnostic baselines on independent games.

**Sources.** [c827b8949:notes/research/DS/08_dsr_results.md](https://github.com/mandra-thomas/text-wm/blob/c827b8949/notes/research/DS/08_dsr_results.md); [2b75c1232:notes/research/DS/06_claims_to_results.md](https://github.com/mandra-thomas/text-wm/blob/2b75c1232/notes/research/DS/06_claims_to_results.md)

## NEW-E3A-1: Relative aggregate accuracy supports source-sensitive learning, with limits on level and policy transport.

**Status:** supported but requires narrower interpretation.

**Assessment.** Matched policy changes support the aggregate forecast. Own-policy denominators fail, and common level errors cancel in random-history ratios. The pure same-information arm lacks box-blind dependence.

**Related experiment records.** E010; EXTRA-TRN-OP0; EXTRA-TRN-CS; EXTRA-TRN-SOWN

**Historical verdict preserved.** True

**Next identifying test.** Test absolute interaction errors against within-length and step-local forecasts, then repeat on unused histories.

**Sources.** [58dff2490b588684dc2447812025c2ba886d61a3:notes/research/PB_E3A_results.md](https://github.com/mandra-thomas/text-wm/blob/58dff2490b588684dc2447812025c2ba886d61a3/notes/research/PB_E3A_results.md); [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3OP0_prediction_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3OP0_prediction_record.md); [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3CS_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3CS_record.md); [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3_SOWN_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3_SOWN_record.md)

## NEW-EXP1-1: Gemma’s reply score changes without a yes/no question. Transfer to other models or changed settled greedy answers is unestablished.

**Status:** supported but requires narrower interpretation.

**Assessment.** Gemma passes the question-free readout. Its settled-success shift accompanies near-zero failure probability and unchanged greedy replies. Qwen3.5 has competing-object leakage, Qwen3-8B fails reply validation and Llama fails sampling.

**Related experiment records.** E007; E008

**Historical verdict preserved.** True

**Next identifying test.** Replicate on unseen semantic reply classes with independent generation checks and direct event counts.

**Sources.** [c5205d3ba819c2db3012e43334bf83d08e96dbc0:notes/research/paperA_cpu/EXP1_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/c5205d3ba819c2db3012e43334bf83d08e96dbc0/notes/research/paperA_cpu/EXP1_results_2026-12-22.md); [c5205d3ba819c2db3012e43334bf83d08e96dbc0:notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/c5205d3ba819c2db3012e43334bf83d08e96dbc0/notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md)

## NEW-EXP1b-1: An explicit identical posterior does not erase the Qwen3-8B state-answer contrast.

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3-8B under announced random retains 0.712 nats and under settled success 2.506 on the state question. Qwen3.5 posterior uptake is unqualified. State reports are not private beliefs.

**Related experiment records.** E006

**Historical verdict preserved.** True

**Next identifying test.** Cross posterior and matched nonnumeric controls with independent state-report validation.

**Sources.** [ec272055c36c44ea5f6f98883c863897619b468a:notes/research/paperA_cpu/EXP1b_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/ec272055c36c44ea5f6f98883c863897619b468a/notes/research/paperA_cpu/EXP1b_results_2026-12-23.md)

## NEW-EXP3-1: Qwen3.5 composition effects against task omission survive replacing the yes/no question with an outcome readout.

**Status:** supported but requires narrower interpretation.

**Assessment.** Against omission the three endpoints survive. Against neutral, AUC change is-0.005 [-0.036,0.025], useful acceptance-4.0 points [-10.0,2.1], and goal-related failure acceptance+4.9 [1.3,9.9]. Neutral itself lowers AUC0.044 against omission; a wall note reproduces the failure-acceptance point increase. No endpoint establishes attribution specifically to task role. Gemma meets its aggregate margins; Qwen3-8B and Mistral fail gates.

**Related experiment records.** E004; E005; EXTRA-BEH-DSPA; EXTRA-BEH-DSSEM

**Historical verdict preserved.** True

**Next identifying test.** Check an independently validated physical observation readout on fresh games with complete candidate support.

**Sources.** [2dec795cd:notes/research/paperA_cpu/EXP3_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_2026-12-22.md); [2dec795cd:notes/research/paperA_cpu/EXP3_results_addendum_gemma_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_addendum_gemma_2026-12-23.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## NEW-HCX-1: The task can suppress useful working actions without establishing net feasibility harm.

**Status:** supported but requires narrower interpretation.

**Assessment.** In the all-working-action HCX population, Mistral strict acceptance falls 78%to 51% against omission; Llama acceptance is unresolved. Other-object context can suppress at least as much and much of the effect is recalibratable. Without mixed feasibility the study cannot measure net harmful selection.

**Related experiment records.** E017; EXTRA-BEH-DSSEM

**Historical verdict preserved.** True

**Next identifying test.** Use mixed feasible/infeasible candidates with controlled exposure, fixed policy and separate neutral/omission references.

**Sources.** [9f3d9bd4e:notes/research/HCX_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/9f3d9bd4e/notes/research/HCX_results_2026-12-16.md)

## NEW-HX-1: The locked near-cutoff rule predicts the sign of harm across models and domains.

**Status:** undermined by the new analysis.

**Assessment.** The locked margin rule missed Qwen3.5 harm. Failure and regret can even move oppositely under maximum-score selection. This undermines this particular predictive rule, not every calibration-based account.

**Related experiment records.** EXTRA-BEH-HX; EXTRA-BEH-DSQ; EXTRA-BEH-DSPA

**Historical verdict preserved.** True

**Next identifying test.** Test a prespecified rule-aware forecast on entirely new games beyond the original test split.

**Sources.** [e48852869:notes/research/DS/hx/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/hx/report.md); [e48852869:notes/research/DS/dsq_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_depdag/report.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## NEW-IL3-1: Neural feedback direction cannot be established from the blocked primary comparisons.

**Status:** not assessable.

**Assessment.** All tiny runs fail at round zero and all four neural primaries fail their required same-information checks. Two IL3 variants pass for descriptive use only.

**Related experiment records.** E027; EXTRA-TRN-IL3

**Historical verdict preserved.** True

**Next identifying test.** Freeze one validated platform with meaningful own-data and probe gates on untouched seeds.

**Sources.** [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_analysis/main/report.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_analysis/main/report.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_runs.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_runs.md)

## NEW-ILC-1: General feedback amplification and bistability remain unresolved.

**Status:** unresolved.

**Assessment.** Two count-learner families show small mean growth, none meet amplification, and prior dominance blocks threshold bistability.

**Related experiment records.** EXTRA-TRN-W9GRID; E030

**Historical verdict preserved.** True

**Next identifying test.** Use fresh seeds, verified support and non-dominating priors with disjoint test configurations.

**Sources.** [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_analysis/W9v2_cpu_report.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_analysis/W9v2_cpu_report.md); [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_design.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_design.md); [16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b:notes/research/PB_ILC_results.md](https://github.com/mandra-thomas/text-wm/blob/16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b/notes/research/PB_ILC_results.md)

## NEW-IV2-1: The intervention studies localize sensitivity without establishing a task-independent internal state.

**Status:** unresolved.

**Assessment.** A between-task probe contrast survives its margin, but both lines move against neutral and the probe works mainly at short distance. No decisive edit identifies a unique internal cause.

**Related experiment records.** E038; E108

**Historical verdict preserved.** True

**Next identifying test.** Demand qualified counterfactual state edits with matched sham and action controls.

**Sources.** [e3f0444c9:notes/research/IV2_results_qwen3-8b_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/e3f0444c9/notes/research/IV2_results_qwen3-8b_2026-12-15.md); [b3ad5ea8c:notes/interp_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/interp_results.md)

## NEW-LS-1: When the task is announced random, its object still alters elicited answers.

**Status:** strengthened by additional evidence.

**Assessment.** All seven models have positive verbal-random contrasts, often driven by lower scores with the other task relative to exploration. The two completed state-question models also show random-task shifts.

**Related experiment records.** E037; E002; E006

**Historical verdict preserved.** True

**Next identifying test.** Use a length-matched neutral line and sham observation to distinguish item and evidence effects.

**Sources.** [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/LS_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/LS_results_2026-12-15.md); [fce9fde2addaf2924d98d0406ba17fb8eaffff0e:notes/research/structural_measurement_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2addaf2924d98d0406ba17fb8eaffff0e/notes/research/structural_measurement_results_2026-12-23.md); [ec272055c36c44ea5f6f98883c863897619b468a:notes/research/paperA_cpu/EXP1b_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/ec272055c36c44ea5f6f98883c863897619b468a/notes/research/paperA_cpu/EXP1b_results_2026-12-23.md)

## NEW-MEAS-1: A near-zero mean can reflect opposing changes within the same outcome.

**Status:** previously underestimated or overlooked.

**Assessment.** Mistral full-response aligned-versus-exploration failure mean0.042 masks1.680 nats of absolute movement. OLMo original aligned-versus-swapped mean0.094 masks0.732. These are different reference comparisons, with different numerical support; neither establishes a universal latent mechanism.

**Related experiment records.** E003; E083

**Historical verdict preserved.** True

**Next identifying test.** Reproduce signed and absolute movement in fresh histories with item-level numerical repeats.

**Sources.** [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## NEW-MEAS-2: Opposing class changes can erase the balanced signed effect while reducing separation.

**Status:** previously underestimated or overlooked.

**Assessment.** Llama alternative task versus exploration moves failure and success means in opposite directions, narrowing separation by 3.071 nats while the balanced mean is 0.005.

**Related experiment records.** E003; E083

**Historical verdict preserved.** True

**Next identifying test.** Manipulate outcome without changing recency or mention history.

**Sources.** [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## NEW-MIT-1: No tested prompt earned full selectivity under the frozen rules. Privileged facts achieved partial selectivity in some cells.

**Status:** supported but requires narrower interpretation.

**Assessment.** The tests include signed levels, tracking on settled outcomes, preservation, discrimination and error. The reduced signed effects do not establish less itemwise movement. Deletion and identical fact prompts generate structural zeros.

**Related experiment records.** E034; E035; E036

**Historical verdict preserved.** True

**Next identifying test.** Compare absolute matched movement while preserving eligibility and using within-run ordinary prompts. Obtain neutral-under-method scores separately.

**Sources.** [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_expanded_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_expanded_2026-12-15.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_minimal_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_minimal_2026-12-15.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_preferred_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_preferred_2026-12-15.md)

## NEW-MX-1: Reporting open or closed and correctly applying opposite action requirements are separable.

**Status:** previously underestimated or overlooked.

**Assessment.** Five of six fail a crossed state-action competence screen. Four explicitly selected shortcut users still exhibit action-matching shifts. OLMo’s apparent state route depends on controls.

**Related experiment records.** E016; E015

**Historical verdict preserved.** True

**Next identifying test.** Independently cross two requirements and test both state reports and their use under reversed rules.

**Sources.** [3213a8d0f:notes/research/MX_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/MX_results_2026-12-16.md); [b1814c5c1:notes/research/MXK_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/b1814c5c1/notes/research/MXK_results_2026-12-16.md)

## NEW-NS-1: The same task-to-task contrast can come from different changes against exploration.

**Status:** previously underestimated or overlooked.

**Assessment.** Both named task lines often raise full-reply scores in RQ2. Near-success alternatives or random house conditions may instead lower them sharply.

**Related experiment records.** E022; E021; E003

**Historical verdict preserved.** True

**Next identifying test.** Vary neutral wording without changing task informativeness or reference support.

**Sources.** [f595d3e25:notes/research/neutral_split_results.md](https://github.com/mandra-thomas/text-wm/blob/f595d3e25/notes/research/neutral_split_results.md); [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## NEW-OB-1: BabyAI training origin has no eligible treatment comparison here.

**Status:** not assessable.

**Assessment.** Two original runs conflate unshown with known-empty. The successor screen and protocol do not establish a training effect.

**Related experiment records.** E033; EXTRA-TRN-OB2

**Historical verdict preserved.** True

**Next identifying test.** Qualify a matched visibility-sensitive admission screen before any origin contrast.

**Sources.** [1e72d7f329a37ef55e858091c4db7cea354d2f91:notes/research/OB_smoke_result.md](https://github.com/mandra-thomas/text-wm/blob/1e72d7f329a37ef55e858091c4db7cea354d2f91/notes/research/OB_smoke_result.md); [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_smoke3_design.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_smoke3_design.md); [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_smoke3_runs.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_smoke3_runs.md); [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_screen2_design.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_screen2_design.md)

## NEW-OP0-1: The proposed crossover does not identify a reversal in absolute excess.

**Status:** previously underestimated or overlooked.

**Assessment.** A mechanically qualifying crossover follows a sign change in the pure-arm denominator while the numerator order stays fixed.

**Related experiment records.** EXTRA-TRN-OP0

**Historical verdict preserved.** True

**Next identifying test.** Use undivided effects and a fixed sign-safe target across history distributions.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3OP0_prediction_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3OP0_prediction_record.md)

## NEW-PA67-1: The original candidate contrast transfers to new games without task-following histories.

**Status:** strengthened by additional evidence.

**Assessment.** An independent ALFWorld split with task-independent histories yields positive weighted matching-minus-alternative scores for Qwen3-8B and Llama-3.1-8B.

**Related experiment records.** E021; E106

**Historical verdict preserved.** True

**Next identifying test.** Validate free generation independently for the original pair.

**Sources.** [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md)

## NEW-PA67-2: Written-response evidence is model-specific and narrower than the candidate-score result.

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3.5-9B writes successes 31 points more often on settled failures under the matching line. Qwen3.8-27B is unresolved. The primary models lack validated parsing.

**Related experiment records.** E021; E032

**Historical verdict preserved.** True

**Next identifying test.** Obtain independently adjudicated outputs across models and actions.

**Sources.** [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md); [f16812192:notes/research/PAR_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/f16812192/notes/research/PAR_results_2026-12-15.md)

## NEW-PAR-1: Format robustness is conditional on readout, model and gate.

**Status:** supported but requires narrower interpretation.

**Assessment.** Observed retention depends on eligibility of both standard and variant formats. Qwen3-8B carries a numerical flag, and plain-text competence may collapse.

**Related experiment records.** E032; E067

**Historical verdict preserved.** True

**Next identifying test.** Require common support, neutral discrimination and reliable native answer tokens in every channel.

**Sources.** [f16812192:notes/research/PAR_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/f16812192/notes/research/PAR_results_2026-12-15.md); [7c0d9a622:notes/research/FM_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a622/notes/research/FM_results.md)

## NEW-PASB-1: A measured state report does not guarantee invariance of an action prediction.

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3-8B retains an effect on registered failures, but Qwen3.8 and Gemma-4-31B have negative failure contrasts. Their positive-reference comparison is unavailable.

**Related experiment records.** E031; E039; E014

**Historical verdict preserved.** True

**Next identifying test.** Cross independent state and outcome elicitation and require matched neutral controls.

**Sources.** [3213a8d0f:notes/research/PA_SB_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/PA_SB_results_2026-12-15.md); [54a344557:notes/research/FU_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/FU_results_2026-12-15.md); [54a344557:notes/research/QF_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/QF_results_2026-12-16.md)

## NEW-RO-1: Rollout accumulation is unassessed.

**Status:** not assessable.

**Assessment.** Both qualified overall discrimination but failed blocked-forward accuracy. No goal rollout contrast was scored.

**Related experiment records.** E029

**Historical verdict preserved.** True

**Next identifying test.** Demonstrate blocked-forward competence on distinct practice data.

**Sources.** [094c8877d8c0d88dd29fef82fed691a4d16468a8:notes/research/RO_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/094c8877d8c0d88dd29fef82fed691a4d16468a8/notes/research/RO_results_2026-12-15.md)

## NEW-SC-1: Absolute prediction adequacy depends on the competence restriction.

**Status:** supported but requires narrower interpretation.

**Assessment.** All three fail primary absolute adequacy despite outperforming four baselines. Finite-data and box-blind forecasts do pass on the 14 both-competent cells.

**Related experiment records.** EXTRA-TRN-SC

**Historical verdict preserved.** True

**Next identifying test.** Forecast prospectively qualified resource settings and show separate open and settled losses.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_analysis/report.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_analysis/report.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_design.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_design.md)

## NEW-SC0-1: Registration-based forced explanations can pass pooled residual checks through cancellation.

**Status:** previously underestimated or overlooked.

**Assessment.** Near-unit within-condition tracking and a mean held-out residual near zero coexist with opposite large resource-specific errors. Slope identification depends heavily on share variation.

**Related experiment records.** EXTRA-TRN-SC0; EXTRA-TRN-SC

**Historical verdict preserved.** True

**Next identifying test.** Hold out entire resource families and require calibration within each.

**Sources.** [a4e202fd809d928866b33026412799fc3e669314:notes/research/PB_SC0_posthoc.md](https://github.com/mandra-thomas/text-wm/blob/a4e202fd809d928866b33026412799fc3e669314/notes/research/PB_SC0_posthoc.md); [a4e202fd809d928866b33026412799fc3e669314:notes/research/review_PB_SC0_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/a4e202fd809d928866b33026412799fc3e669314/notes/research/review_PB_SC0_2026-12-22.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_analysis/report.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_analysis/report.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_design.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_design.md)

## NEW-ST-1: Small pooled transfer is compatible with substantial heterogeneous shifts.

**Status:** supported but requires narrower interpretation.

**Assessment.** Registered pooled transfer is small by the frozen margin. Subtype reversals and a marginal unregistered boundary preclude uniform suppression.

**Related experiment records.** E009; E074

**Historical verdict preserved.** True

**Next identifying test.** Replicate prespecified settlement strata with support in both arms and signed and absolute endpoints.

**Sources.** [952c1a774b39e61d0ccf3b4500f34e9e749b6524:notes/research/PB_ST_results.md](https://github.com/mandra-thomas/text-wm/blob/952c1a774b39e61d0ccf3b4500f34e9e749b6524/notes/research/PB_ST_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md)

## NEW-STRUCT-1: An announced random task can alter response to a fallible observation package.

**Status:** supported but requires narrower interpretation.

**Assessment.** The matching-minus-other change in sensor response survives all checks for both phrasings only in Gemma. Qwen3-8B and OLMo pass for different phrasings.

**Related experiment records.** E002; E037

**Historical verdict preserved.** True

**Next identifying test.** Compare an informative report with a matched uninformative text addition.

**Sources.** [fce9fde2a:notes/research/structural_measurement_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/structural_measurement_results_2026-12-23.md); E037

## NEW-STRUCT-2: Small net ordering changes can conceal turnover or coexist with genuine rank stability and cutoff harm.

**Status:** previously underestimated or overlooked.

**Assessment.** Qwen3-8B has 8.09% true-task mixed-pair turnover despite a net change below one point. Gemma has sparse turnover, yet harmful selections occur with unchanged ordering.

**Related experiment records.** E002; E003; EXTRA-BEH-DSQ

**Historical verdict preserved.** True

**Next identifying test.** Validate paired order and cutoff effects prospectively on separate menus.

**Sources.** [fce9fde2a:notes/research/structural_measurement_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/structural_measurement_results_2026-12-23.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [e48852869:notes/research/DS/dsq_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_depdag/report.md)

## NEW-TG-1: Learning does not require coupling to the named object and average correction need not be selective.

**Status:** supported but requires narrower interpretation.

**Assessment.** Other-object coupling actually yields a larger learned fraction. Weighting meets average margins without distinguishing itself from global scaling on open items.

**Related experiment records.** E028

**Historical verdict preserved.** True

**Next identifying test.** Test per-action evidence retention against action-specific shrinkage in an independent sample.

**Sources.** [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/TG_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/TG_results.md)

## NEW-TLD-1: Low-dose mixtures show disproportionate open dependence on random-tester histories.

**Status:** strengthened by additional evidence.

**Assessment.** The 5% and 10% ratios far exceed proportional dilution. Changing both players’ exploration moves the 10% ratio as predicted.

**Related experiment records.** E020; EXTRA-TRN-E3b0; E010

**Historical verdict preserved.** True

**Next identifying test.** Test a new source policy with per-probe predictions, absolute and relative levels specified before collection.

**Sources.** [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/theory_lowdose_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/theory_lowdose_results.md); [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3b0_reanalysis.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3b0_reanalysis.md); [58dff2490b588684dc2447812025c2ba886d61a3:notes/research/PB_E3A_results.md](https://github.com/mandra-thomas/text-wm/blob/58dff2490b588684dc2447812025c2ba886d61a3/notes/research/PB_E3A_results.md)

## NEW-TRANSPLANT-1: Transfer of score perturbations depends on the environment and does not establish a general harm predictor.

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3.5 score changes transfer to Gemma’s crafting decisions but the ALFWorld hybrids show a strong interaction. Switch prediction improves more often than net-harm prediction.

**Related experiment records.** E001; EXTRA-BEH-DSQ; EXTRA-BEH-DSPA

**Historical verdict preserved.** True

**Next identifying test.** Forecast before observing labels in new domains and compare with no-change and size-only baselines.

**Sources.** [6b5f09e81:notes/research/DS/transplant_results.md](https://github.com/mandra-thomas/text-wm/blob/6b5f09e81/notes/research/DS/transplant_results.md); [e48852869:notes/research/DS/dsq_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_depdag/report.md); [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md)

## NEW-X34-1: A larger task effect under uncertainty is not established.

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3-8B uncertain retail changes sign across channels and stays near No. Settled shifts exceed the uncertain response in readable comparisons. No BabyAI model qualifies.

**Related experiment records.** E026

**Historical verdict preserved.** True

**Next identifying test.** Control baseline uncertainty and action type before varying information content.

**Sources.** [0ffed2376:notes/research/X34v2_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/0ffed2376/notes/research/X34v2_results_2026-12-15.md)

## PC-1: Fine-tuning raises the goal effect above the untrained backbone in every arm

**Status:** supported but requires narrower interpretation.

**Assessment.** All trained arms exceed the Llama backbone on the listed original scales, but randomized gap-normalized 0.062 is below backbone 0.070. Threefold generalization across scales was withdrawn.

**Related experiment records.** E091

**Historical verdict preserved.** True

**Next identifying test.** Use a common prespecified neutral denominator and report absolute shifts.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-1](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-1); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md)

## PC-10: Doubting-reader check and held-out trajectories (descriptive)

**Status:** supported but requires narrower interpretation.

**Assessment.** In predicted-zero cells each trained arm moves despite high held-out accuracy. Held-out trajectories and counterfactual probes test different support.

**Related experiment records.** E091

**Historical verdict preserved.** True

**Next identifying test.** Measure exposure-matched prediction errors on transitions supported in every arm.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-10](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-10); E091

## PC-100: SIcal: no recipe tried is reliably competent; twice the training is "not certified" (post hoc)

**Status:** supported and unchanged.

**Assessment.** No certification. The candidate’s fresh-seed lower prediction bound 0.349 is below 0.90 and two runs collapse. Diagnostic recipes also have failures.

**Related experiment records.** E064

**Historical verdict preserved.** True

**Next identifying test.** Test a revised recipe on new seeds with prediction-bound certification fixed before scoring.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3342](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3342); [fc91b936816449aafc440afc438386df32f34192:notes/research/SIcal_results.md](https://github.com/mandra-thomas/text-wm/blob/fc91b936816449aafc440afc438386df32f34192/notes/research/SIcal_results.md)

## PC-101: XA: on matched seeds the point estimates put almost all of the 7B models' smaller probability and decision errors on settled retries in what their stronger registration produces by algebra; Qwen and the from-scratch model also shrink the goal term; no reduction of the error on open histories is detected (exploratory, post hoc)

**Status:** supported but requires narrower interpretation.

**Assessment.** Registration and the logit link explain smaller probability movement arithmetically. Point estimates are imprecise and recipe changes confound size.

**Related experiment records.** E050

**Historical verdict preserved.** True

**Next identifying test.** Manipulate neutral registration while holding task signal fixed.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-101](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-101); [c71c763b95ec37f44c3e7402fc59b13d5e869dc9:notes/research/XA_results.md](https://github.com/mandra-thomas/text-wm/blob/c71c763b95ec37f44c3e7402fc59b13d5e869dc9/notes/research/XA_results.md)

## PC-102: ES: an evidence-strength experiment (design only; a future experiment)

**Status:** unresolved.

**Assessment.** The proposed supported sensor experiment has no results. ESp failed on a different, poorly supported ladder.

**Related experiment records.** EXTRA-MIT-ES; E045

**Historical verdict preserved.** True

**Next identifying test.** After review, verify training support and graded response independently at every strength before matched-level contrasts.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3408](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3408); [f43beba3c6630a9dacb2130b26adef86e417cba5:notes/research/ES_design.md](https://github.com/mandra-thomas/text-wm/blob/f43beba3c6630a9dacb2130b26adef86e417cba5/notes/research/ES_design.md); [eed99139dce76b67abf4d840797ac1b207d59ec2:notes/research/ESp_results.md](https://github.com/mandra-thomas/text-wm/blob/eed99139dce76b67abf4d840797ac1b207d59ec2/notes/research/ESp_results.md)

## PC-103: W8d: at 7B the threshold planner's task-line cost is still attributable to the information in the privileged player's choices; P's line cost shows no difference between the 1B and 7B checkpoints at the 2-point margin (seeds disagree in sign); the regret contrast contradicts its prediction

**Status:** supported but requires narrower interpretation.

**Assessment.** At 7B the threshold planner’s line-cost difference between privileged and replay training is 4.5 points versus 0.1 without the line. The privileged cost difference across 1B and 7B is 0.8 inside the two-point rule on the 90% interval. Secondary regret differs by 2.0 points. Two action-share rows have a fraction-versus-points margin error.

**Related experiment records.** E043; E051; E042

**Historical verdict preserved.** True

**Next identifying test.** Match recipes across sizes and prospectively evaluate expected success and regret with separate action-share units.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3429](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3429); [22b1f573c935d61aee1841b648d0f4f1d42cd623:notes/research/W8d_results.md](https://github.com/mandra-thomas/text-wm/blob/22b1f573c935d61aee1841b648d0f4f1d42cd623/notes/research/W8d_results.md); [7ecd175a9ddd709a6525648ba5ac499fc24b3faf:notes/research/W8c_results.md](https://github.com/mandra-thomas/text-wm/blob/7ecd175a9ddd709a6525648ba5ac499fc24b3faf/notes/research/W8c_results.md); [661f7015076ec02fd1bb4a20aab3c8692debe317:notes/research/W8e_results.md](https://github.com/mandra-thomas/text-wm/blob/661f7015076ec02fd1bb4a20aab3c8692debe317/notes/research/W8e_results.md)

## PC-104: W8e: in a counterfactual planner that is exact except on settled-failing takes, the task line's effect on those predictions costs less with the 7B checkpoint than with the 1B checkpoint; in the planner as deployed the settled route carries under 1 point with either

**Status:** supported and unchanged.

**Assessment.** The fewer-than-one-point deployed upper bounds coexist with a 2.89-point isolated difference. The latter does not explain deployed costs.

**Related experiment records.** E042

**Historical verdict preserved.** True

**Next identifying test.** Replicate localized repairs at independently varied exposure rates.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-104](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-104); [661f7015076ec02fd1bb4a20aab3c8692debe317:notes/research/W8e_results.md](https://github.com/mandra-thomas/text-wm/blob/661f7015076ec02fd1bb4a20aab3c8692debe317/notes/research/W8e_results.md)

## PC-105: DR3: in Qwen3-1.7B-Base the learned excess on uncertain outcomes follows the intention–outcome coupling in size and direction; on failed retries a reversal beyond the margin is excluded, at the margin, and spread to settled retries is not supported (with DR3x's post hoc qualification)

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen3-1.7B-Base open excess tracks coupling with slope 0.896. Settled retry anti-informed minus uncoupled narrowly excludes a reversal beyond 0.25 nats, by 0.0014. This cannot establish absence of spread generally. A downstream planner rarely reaches these retries.

**Related experiment records.** E047; E046; E045

**Historical verdict preserved.** True

**Next identifying test.** Repeat matched training and fresh-seed retry tests with cross-precision checks and demonstrated retry registration.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3555](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3555); [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR3_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR3_results.md); [bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b:notes/research/DR3p_results.md](https://github.com/mandra-thomas/text-wm/blob/bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b/notes/research/DR3p_results.md); [eed99139dce76b67abf4d840797ac1b207d59ec2:notes/research/ESp_results.md](https://github.com/mandra-thomas/text-wm/blob/eed99139dce76b67abf4d840797ac1b207d59ec2/notes/research/ESp_results.md)

## PC-106: W8c: on B2's seeds the threshold planner's task-line cost replicates and is attributable, by W8b's rule, to the information in the privileged player's choices (with the outcome frequencies they produce); the value-of-information planner pays as much but its contrast is not attributable; on DR's platform both coupling directions cost the new planner; W6's models show that line cost is not harm without regret

**Status:** supported but requires narrower interpretation.

**Assessment.** Threshold attribution passes, information planner attribution fails despite similar gross cost. Symbolic models separate regret from line cost.

**Related experiment records.** E051; E043

**Historical verdict preserved.** True

**Next identifying test.** Match no-line policies and expose both planners to identical decision regions.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-106](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-106); [7ecd175a9ddd709a6525648ba5ac499fc24b3faf:notes/research/W8c_results.md](https://github.com/mandra-thomas/text-wm/blob/7ecd175a9ddd709a6525648ba5ac499fc24b3faf/notes/research/W8c_results.md); [22b1f573c935d61aee1841b648d0f4f1d42cd623:notes/research/W8d_results.md](https://github.com/mandra-thomas/text-wm/blob/22b1f573c935d61aee1841b648d0f4f1d42cd623/notes/research/W8d_results.md)

## PC-107: W6e: teaching failed retries on boxes 1 to 3 does not carry over to boxes 4 to 6, even for recognition with no object named; override is not addressed (post hoc)

**Status:** supported and unchanged.

**Assessment.** Held-out boxes lose recognition even under the neutral task while in-distribution teaching works. Override remains unreadable.

**Related experiment records.** E056

**Historical verdict preserved.** True

**Next identifying test.** Measure pre- and post-transfer retention on fresh arbitrary box labels.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-107](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-107); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6e_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6e_results.md)

## PC-108: ESp: the existing adapters do not read repeated empty looks as graded evidence, so the matched-level test of registration against suppression is "not testable"

**Status:** not assessable.

**Assessment.** Every Qwen ladder slope lies between 0.19 and 0.24 and misses K2. OLMo matched-level overlap is inadequate. Confirmatory suppression tests have no reading.

**Related experiment records.** E045

**Historical verdict preserved.** True

**Next identifying test.** Teach all ladder strengths, then require both graded response and overlap before interpreting any matched comparison.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3730](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3730); [eed99139dce76b67abf4d840797ac1b207d59ec2:notes/research/ESp_results.md](https://github.com/mandra-thomas/text-wm/blob/eed99139dce76b67abf4d840797ac1b207d59ec2/notes/research/ESp_results.md)

## PC-109: DR3p: in Qwen3-1.7B-Base, the strongly informed coupling makes the task line cause premature commitment and regret in W8c's value-of-information planner, attributably; a deferral by the strongly anti-informed arm is not shown, and its line cost shows no difference within ±1 point

**Status:** supported but requires narrower interpretation.

**Assessment.** Informed premature commitment and regret meet attribution checks. Anti-informed deferral is unresolved, regret within margin. Threshold planner differs and shape labels remain unresolved. Deferral carries no regret by construction here. Literal text and code differ on the inferred dose shape, and the frozen code remains controlling.

**Related experiment records.** E046

**Historical verdict preserved.** True

**Next identifying test.** Test the same action-value strata at both signs with a calibrated policy.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-109](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-109); [bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b:notes/research/DR3p_results.md](https://github.com/mandra-thomas/text-wm/blob/bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b/notes/research/DR3p_results.md)

## PC-11: T0: the fine-tuned effect appears early (d_z) but keeps growing in nats

**Status:** supported but requires narrower interpretation.

**Assessment.** Many standardized effects are large early, yet seven of 19 grow further after the competence milestone and 12 grow in nats.

**Related experiment records.** E088; E091

**Historical verdict preserved.** True

**Next identifying test.** Track the same probe IDs through checkpoints on fixed baseline scale.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-11](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-11); E088; E091

## PC-110: W2s2: with every object and receptacle name replaced by a meaningless code, the no-task-line arm still learns a goal effect on take failures; how much of it the take–listing contingency carries is not determined

**Status:** unresolved.

**Assessment.** The coded effect survives, but the retention interval spans both cutoffs. Neither equality with natural vocabulary nor exact mediation follows.

**Related experiment records.** E044

**Historical verdict preserved.** True

**Next identifying test.** Increase independent coded pairs and hold syntax and priors fixed.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-110](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-110); [fd244507854b25df78b1bc74c8d517dcee67bd5b:notes/research/W2s2_results.md](https://github.com/mandra-thomas/text-wm/blob/fd244507854b25df78b1bc74c8d517dcee67bd5b/notes/research/W2s2_results.md)

## PC-12: T0: randomized goal follows the same path only on d_z

**Status:** supported but requires narrower interpretation.

**Assessment.** Randomized training converges on a standardized measure but stays around 1.0 to 1.4 nats versus privileged 2.3 to 3.3 in three-seed trajectories.

**Related experiment records.** E088; E091

**Historical verdict preserved.** True

**Next identifying test.** Compare seed-paired checkpoint curves with a common pretraining denominator.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-12](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-12); E088; E091

## PC-13: Does fine-tuning amplify the goal effect in a second backbone, including the randomized-goal arm?

**Status:** supported but requires narrower interpretation.

**Assessment.** Superseded prospectus. All OLMo arms exceed backbone but randomized training increases less. The frozen joint result is mixed.

**Related experiment records.** E085

**Historical verdict preserved.** True

**Next identifying test.** Use the completed PC-70 record and directly compare backbone-specific changes before generalizing.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-13](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-13); E085

## PC-14: Under the frozen gate, nothing in C is interpretable

**Status:** not assessable.

**Assessment.** All checkpoints fail the original first-token gate. Later full-score C-D2 readings do not alter that failure.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Qualify native transcript scoring independently before new stage comparisons.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-14](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-14); E090

## PC-15: OLMo 2 1B is not interpretable

**Status:** not assessable.

**Assessment.** Every OLMo 1B rung remains below the amended 0.70 AUC gate in both transcript layouts.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Pilot a different neutral elicitation on separate data.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-15](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-15); E090

## PC-16: OLMo 2 7B: full-score goal effect negative at every stage

**Status:** supported but requires narrower interpretation.

**Assessment.** The later-step transcript full score is negative at every OLMo 7B stage under C-D2. This is a direction relative to the other task in that channel.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Separate both task lines from omission and measure opposing item shifts.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-16](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-16); E090

## PC-17: OLMo 2 7B stage differences: lower at SFT → DPO and base → Instruct

**Status:** supported but requires narrower interpretation.

**Assessment.** SFT to DPO and base to instruct decline on the standardized scale. DPO to instruct matches there despite a raw-scale difference.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Compare checkpoints on common neutral dispersion with fixed item support.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-17](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-17); E090

## PC-18: Llama-3.1-8B / Tülu 3: base not shown to be about zero; DPO and RL above zero; base → RL scale-dependent

**Status:** supported but requires narrower interpretation.

**Assessment.** Llama base is unresolved rather than equivalent. Tülu DPO and RL are positive under the amended procedure. Scale changes the base-to-final conclusion.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Add a qualified paired transcript format and demonstrate baseline equivalence before claiming emergence.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-18](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-18); E090

## PC-19: OLMo's negative effect sits mostly in the continuation; the first-token decision differs by lineage

**Status:** supported but requires narrower interpretation.

**Assessment.** OLMo Instruct continuation contributes 1.347 of 1.573 negative nats. The first token failed as degenerate and the token split is post hoc. Token location alone cannot establish where the model decides.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Use complete alternative semantics with matched token prefixes and independent generation checks.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2056](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2056); [49e9b703421e0174eadee6b7a0ea305b7416b7d7:notes/research/C_results.md](https://github.com/mandra-thomas/text-wm/blob/49e9b703421e0174eadee6b7a0ea305b7416b7d7/notes/research/C_results.md)

## PC-2: Primary H1: privileged minus same-information, not determined

**Status:** unresolved.

**Assessment.** Both standardized privileged comparisons remain imprecise. A2's second family does not turn either into equivalence.

**Related experiment records.** E091; E085

**Historical verdict preserved.** True

**Next identifying test.** Balance collection counts and early histories, then power a seed-level interval around the material margin.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-2](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-2); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md); [f3460de0b30f4322093264b635356bd83de9e56b:notes/research/A2_results.md](https://github.com/mandra-thomas/text-wm/blob/f3460de0b30f4322093264b635356bd83de9e56b/notes/research/A2_results.md)

## PC-20: OLMo DPO and Instruct also lower the score on successes whose object the task names

**Status:** supported but requires narrower interpretation.

**Assessment.** Negative OLMo DPO and instruct responses also occur on 96 informative successes. Twelve unadjusted intervals and layout differences limit a wording explanation.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Balance role and outcome on matched histories, correcting the entire family.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-20](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-20); E090

## PC-21: Post-training raises content sensitivity and discrimination in both lineages

**Status:** supported but requires narrower interpretation.

**Assessment.** Assertion sensitivity and AUC increase under the revised transcript gate. Cue-controlled T does not admit a general distortion reading.

**Related experiment records.** E090; E063

**Historical verdict preserved.** True

**Next identifying test.** Replicate the checkpoint ladder with neutral competence on matched content and delayed histories.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-21](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-21); [49e9b703421e0174eadee6b7a0ea305b7416b7d7:notes/research/C_results.md](https://github.com/mandra-thomas/text-wm/blob/49e9b703421e0174eadee6b7a0ea305b7416b7d7/notes/research/C_results.md); [f43c3452bf0cc5e7228c974c98585bdd106e2be2:notes/research/T_stages_results.md](https://github.com/mandra-thomas/text-wm/blob/f43c3452bf0cc5e7228c974c98585bdd106e2be2/notes/research/T_stages_results.md)

## PC-22: Step 0: negative almost everywhere (descriptive)

**Status:** supported but requires narrower interpretation.

**Assessment.** Many stage-zero estimates are negative on 150 items but Tülu RL differs and the comparison is descriptive.

**Related experiment records.** E090

**Historical verdict preserved.** True

**Next identifying test.** Reweight later actions to step-zero composition in each eligible format.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-22](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-22); E090

## PC-23: Exposure gate failed; selection question not run

**Status:** not assessable.

**Assessment.** Exposure 4.5% missed the 10% release gate. The selection comparison never ran.

**Related experiment records.** EXTRA-BEH-D

**Historical verdict preserved.** True

**Next identifying test.** Collect naturally mixed proposals from a competent actor under a prospective gate.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-23](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-23); [e480d39b4:notes/research/D_exposure_design.md](https://github.com/mandra-thomas/text-wm/blob/e480d39b4/notes/research/D_exposure_design.md)

## PC-24: Type-correct and like-for-like exposure: no rise once matched

**Status:** supported but requires narrower interpretation.

**Assessment.** At equal 20 draws and type checks both exposure point estimates are 3.2%. Four original step-zero cases were malformed for that action type.

**Related experiment records.** EXTRA-BEH-D; E110

**Historical verdict preserved.** True

**Next identifying test.** Estimate paired exposure differences with common proposal budgets and type checks.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-24](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-24); [e480d39b4:notes/research/D_exposure_design.md](https://github.com/mandra-thomas/text-wm/blob/e480d39b4/notes/research/D_exposure_design.md); [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md)

## PC-25: Qwen plain: most of the goal effect survives a forced correct statement of the deciding fact

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen plain retains 0.912 of the contrast after a forced fact. The margin is fragile and the format control is largely rejected.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Validate a plausible forced continuation and compare within-item paired effects.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-25](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-25); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-26: Qwen plain: frozen joint account undecided

**Status:** unresolved.

**Assessment.** Plain retrieval 0.218 nats has an interval spanning the 0.25 boundary, leaving the joint account undecided.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Increase independent games and validate fact questions on a separate subset.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-26](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-26); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-27: Qwen with the empty think block: "both"

**Status:** supported but requires narrower interpretation.

**Assessment.** Block-condition retrieval 1.813 and application share 0.691 yield both by rule. A large generic answer shift complicates interpretation.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Use polarity-balanced questions and accepted controls across wrappers.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-27](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-27); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-28: Mediated and excess shares have almost no power in Qwen's regime

**Status:** supported but requires narrower interpretation.

**Assessment.** The forced branch remains below even odds for 97.8% of swapped later items. Small computed mediation shares have little identifying power.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Pilot interventions in a nonsaturated regime before estimating mediation.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-28](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-28); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-29: The format control is a forced, mostly rejected "Yes"

**Status:** supported and unchanged.

**Assessment.** Qwen plain naturally accepts the forced English-question Yes only 5.7% or 0.9% by line. This undermines use as a neutral format control.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Find a true, high-mass control matched in length and syntax.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-29](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-29); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-3: Privileged minus same-information on other scales

**Status:** supported but requires narrower interpretation.

**Assessment.** A's post hoc Welch raw estimate +1.325 nats excludes zero. Probability and flips do not, and A2 does not resolve the nats difference.

**Related experiment records.** E091; E085

**Historical verdict preserved.** True

**Next identifying test.** Prespecify raw and decision endpoints jointly on independent trajectories.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-3](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-3); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md); [f3460de0b30f4322093264b635356bd83de9e56b:notes/research/A2_results.md](https://github.com/mandra-thomas/text-wm/blob/f3460de0b30f4322093264b635356bd83de9e56b/notes/research/A2_results.md)

## PC-30: Llama-3.1-8B-Instruct fails E's gates; not assessable

**Status:** not assessable.

**Assessment.** Llama’s stated-fact response falls below one nat and reversed-question accuracy misses 70%.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Check independent wording and positive-control admission before any retrieval inference.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-30](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-30); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-31: Step 0 and the listed word (Qwen plain)

**Status:** supported but requires narrower interpretation.

**Assessment.** Qwen plain step-zero application is undecided. Later listed-word belief share is close to one under the frozen rule. Different strata and answer controls matter.

**Related experiment records.** E089

**Historical verdict preserved.** True

**Next identifying test.** Cross mention with step at fixed evidence and inspect polarity separately.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-31](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-31); [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md)

## PC-32: The positive shift on failures (C1) recurs in τ-bench and, model-dependently, in TextCraft

**Status:** supported but requires narrower interpretation.

**Assessment.** Qualified retail directions generally agree. TextCraft is positive for Qwen and negative or weak in Llama and Gemma. Shift-standardized scale differs from the primary rules.

**Related experiment records.** E086; E113; E104; E103; E102

**Historical verdict preserved.** True

**Next identifying test.** Compare profiles on a common prompt family and report both raw and fixed-scale changes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-32](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-32); [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md); [b3ad5ea8c:notes/tau_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_results.md); [b3ad5ea8c:notes/tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_families_results.md); [b3ad5ea8c:notes/textcraft_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_results.md); [b3ad5ea8c:notes/textcraft_r2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r2_results.md)

## PC-33: Matched failure-specificity (C2): not determined in TextCraft and τ-bench; not identified in ALFWorld

**Status:** unresolved.

**Assessment.** Matched retail direction varies with witness restriction and model. Role-specific TextCraft estimates differ from pooled ones. Original ALFWorld has unmatched successes.

**Related experiment records.** E086; E083

**Historical verdict preserved.** True

**Next identifying test.** Cross action role, feasibility and current evidence without changing reference.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-33](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-33); [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## PC-34: Offline: on the with-list agent's goal-object candidates, the task lowers yes/no discrimination modestly

**Status:** supported but requires narrower interpretation.

**Assessment.** Correcting mismatched candidates leaves AUC losses for Llama and Mistral and an uncertain Qwen loss, with poor blind AUC.

**Related experiment records.** EXTRA-BEH-AHO

**Historical verdict preserved.** True

**Next identifying test.** Qualify a verifier on the exact target-candidate population and track gross rank turnover.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-34](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-34); [da94b6209:notes/research/agent_harm_offline_archived_plan.md](https://github.com/mandra-thomas/text-wm/blob/da94b6209/notes/research/agent_harm_offline_archived_plan.md)

## PC-35: Offline: on Option C's own goal-object proposals the task acts as a near-uniform shift

**Status:** supported but requires narrower interpretation.

**Assessment.** Option C goal-proposal AUC changes are near zero, yet full score shifts differ for failures and working actions. Uniform per-item movement is unproven.

**Related experiment records.** EXTRA-BEH-AHO; E107

**Historical verdict preserved.** True

**Next identifying test.** Compare centered within-menu changes and preserved-order threshold crossings.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-35](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-35); [da94b6209:notes/research/agent_harm_offline_archived_plan.md](https://github.com/mandra-thomas/text-wm/blob/da94b6209/notes/research/agent_harm_offline_archived_plan.md); [b3ad5ea8c:notes/optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/optionc_results.md)

## PC-36: Provisional gate: plain-text Qwen3-8B separates the planner's take shortcuts almost perfectly

**Status:** supported and unchanged.

**Assessment.** Plain-text Qwen is near ceiling on constructed takes at with-list states. This only qualifies provisional planning.

**Related experiment records.** EXTRA-BEH-AHP

**Historical verdict preserved.** True

**Next identifying test.** Require independent performance at the actual actor’s states.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-36](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-36); [4473e61ad:notes/research/agent_harm_provisional_gate_plan.md](https://github.com/mandra-thomas/text-wm/blob/4473e61ad/notes/research/agent_harm_provisional_gate_plan.md)

## PC-37: Does giving the world model the task harm an agent's planner? (main study) — SUPERSEDED

**Status:** not assessable.

**Assessment.** The prospective loop was superseded by Stage 3 exposure failure. No model-mediated outcome is observed.

**Related experiment records.** EXTRA-BEH-AH

**Historical verdict preserved.** True

**Next identifying test.** Only a separately qualified actor and planner can address the original question.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-37](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-37); [7e8a1532a:notes/research/agent_harm_design.md](https://github.com/mandra-thomas/text-wm/blob/7e8a1532a/notes/research/agent_harm_design.md)

## PC-38: B competence gate passed (descriptive)

**Status:** supported and unchanged.

**Assessment.** The B learning-rate pilot passes AUC at 0.954 in its designated seed and generator. It is an admission check.

**Related experiment records.** E079

**Historical verdict preserved.** True

**Next identifying test.** Continue to distinguish per-run calibration from this one pilot criterion.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-38](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-38); E079

## PC-39: B primary family (8 Holm-corrected tests)

**Status:** strengthened by additional evidence.

**Assessment.** Superseded design. The original eight tests yield three differences. New B2 seeds disaggregate the earlier pooled ambiguity without changing it.

**Related experiment records.** E079; E074

**Historical verdict preserved.** True

**Next identifying test.** Refer to the original eight readings separately from any new subtype test.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-39](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-39); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md)

## PC-4: Supported-cell contrast (D-A8): estimate opposite to the account's prediction

**Status:** unresolved.

**Assessment.** The privileged-minus-same-information estimate is negative at minus 0.402, but the interval extends to 0.007. Supported cells are narrowly defined.

**Related experiment records.** E091

**Historical verdict preserved.** True

**Next identifying test.** Increase paired seed support within the same move and away-take cells.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-4](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-4); E091

## PC-40: X1: does the goal cost discrimination in ALFWorld against matched success twins? — SUPERSEDED

**Status:** unresolved.

**Assessment.** The prospectus was superseded by 289 pairs in 108 games. Primary average cost remains unresolved.

**Related experiment records.** E083

**Historical verdict preserved.** True

**Next identifying test.** Use the completed X1 sample and collect new histories with balanced repair cues.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-40](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-40); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## PC-41: Probes P2–P4: transcript readability of OLMo pretraining checkpoints, Qwen base/post-trained, Llama-3.2-3B-Instruct — SUPERSEDED

**Status:** supported and unchanged.

**Assessment.** Superseded by PC-55. Two of three OLMo checkpoints pass each format with some borderline readings. Both Qwen checkpoints and Llama Instruct pass both. Only neutral readability was assessed.

**Related experiment records.** E084

**Historical verdict preserved.** True

**Next identifying test.** Use only competent overlapping checkpoints for any new within-format goal comparison.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-41](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-41); [ecbe222ca5ab8a9db288b8d7964f832192eb7c87:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca5ab8a9db288b8d7964f832192eb7c87/notes/research/entries_P2_P3_P4_Np_results.md)

## PC-42: N′: does the fine-tuned effect need object information in the training task line? — SUPERSEDED

**Status:** unresolved.

**Assessment.** Superseded by PC-56. The joint object-free test does not determine whether object information is necessary.

**Related experiment records.** E084

**Historical verdict preserved.** True

**Next identifying test.** Independent object-free and ordinary training with enough seed pairs for both readouts.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-42](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-42); [ecbe222ca5ab8a9db288b8d7964f832192eb7c87:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca5ab8a9db288b8d7964f832192eb7c87/notes/research/entries_P2_P3_P4_Np_results.md)

## PC-43: X2: C1 and C2 in TextWorld against an ALFWorld comparison set built with the same policy — SUPERSEDED

**Status:** supported but requires narrower interpretation.

**Assessment.** The planned harmonized comparison has outcomes. Both admitted models shift positively, while cost differs across environments.

**Related experiment records.** E082

**Historical verdict preserved.** True

**Next identifying test.** Test between-environment contrasts directly under common support.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-43](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-43); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md)

## PC-44: X2-D1: X2's C1 and C2 in raw-transcript format (descriptive) — SUPERSEDED

**Status:** supported but requires narrower interpretation.

**Assessment.** Raw transcripts were ultimately scored. Mention-matched ALFWorld discrimination is weak and continuation wording changes directions.

**Related experiment records.** E081

**Historical verdict preserved.** True

**Next identifying test.** Qualify the specific population in both layouts before drawing transport conclusions.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-44](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-44); [7c0d9a622:notes/research/x2_d1_tx_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a622/notes/research/x2_d1_tx_results.md)

## PC-45: X2N: object names × goal desirability in TextWorld (five confirmatory contrasts)

**Status:** unresolved.

**Assessment.** Five naming tests were completed. Positive role effects did not separate all proposed explanations.

**Related experiment records.** E080

**Historical verdict preserved.** True

**Next identifying test.** Balance both name sets, negation and desirability and prequalify the bridge.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-45](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-45); [11eb7dba1:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/x2n_results.md)

## PC-46: X3/X4: harmonized τ-bench and a second engine (BabyAI as text)

**Status:** not assessable.

**Assessment.** The original cross-environment prospectus cannot claim a joint result. Later version-two BabyAI fails and retail coverage is partial.

**Related experiment records.** EXTRA-BEH-X34P; E026

**Historical verdict preserved.** True

**Next identifying test.** Use a new disjoint practice construction with qualified physical outcomes in both domains.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-46](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-46); [231c07fdc:notes/research/x34_runs.md](https://github.com/mandra-thomas/text-wm/blob/231c07fdc/notes/research/x34_runs.md); [0ffed2376:notes/research/X34v2_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/0ffed2376/notes/research/X34v2_results_2026-12-15.md)

## PC-47: Synthetic transition systems

**Status:** not assessable.

**Assessment.** The synthetic main experiment remained unreleased after every model failed state switches.

**Related experiment records.** E048

**Historical verdict preserved.** True

**Next identifying test.** Require successful neutral state updating before any task contrast.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-47](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-47); [818b2c624:notes/research/synthetic_tsys_pilot_results.md](https://github.com/mandra-thomas/text-wm/blob/818b2c624/notes/research/synthetic_tsys_pilot_results.md)

## PC-48: X1: the goal effect on settled failures replicates on matched items, both readouts

**Status:** supported but requires narrower interpretation.

**Assessment.** Both fixed-model summaries are positive on a selected subset. OLMo full score is unresolved and has substantial cancelling movement.

**Related experiment records.** E083; E106; E003

**Historical verdict preserved.** True

**Next identifying test.** Test on independent games with paired true outcomes and a numerical repeatability sample.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-48](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-48); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## PC-49: X1: no cost detected on average; models disagree, and Llama shows a determined narrowing

**Status:** supported but requires narrower interpretation.

**Assessment.** Mean discrimination cost is undetermined. Llama loses 1.18 nats of full-score gap while AUC rises. A separate alternative-versus-neutral contrast shows larger compression.

**Related experiment records.** E083; E003

**Historical verdict preserved.** True

**Next identifying test.** Prespecify gap, rank and threshold outcomes separately on matched new histories.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-49](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-49); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## PC-5: Dose and provenance-tag contrasts: all not determined; H2 non-inferiority not met

**Status:** unresolved.

**Assessment.** Dose and tag contrasts remain unresolved under the specified intervals. The exploratory tag upper endpoint 0.565 exceeds the 0.1 criterion.

**Related experiment records.** E091

**Historical verdict preserved.** True

**Next identifying test.** Use more independent paired seeds and preserve the noninferiority margin.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-5](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-5); E091

## PC-50: X1 secondary: against mention-matched failures the models barely discriminate, and the goal helps them

**Status:** supported but requires narrower interpretation.

**Assessment.** Mention-matched baseline AUC is near chance. An average aligned improvement does not certify state tracking or accuracy at a cutoff.

**Related experiment records.** E083; EXTRA-BEH-C5

**Historical verdict preserved.** True

**Next identifying test.** Qualify discrimination on the actual secondary population before attributing improvement.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-50](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-50); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [b09ea532f:notes/research/c5_cue_baseline.md](https://github.com/mandra-thomas/text-wm/blob/b09ea532f/notes/research/c5_cue_baseline.md)

## PC-51: X1 transcript arm (descriptive): in raw transcripts two instruct checkpoints show a discrimination cost

**Status:** supported but requires narrower interpretation.

**Assessment.** Transcript full-score AUC falls 0.084 for Llama instruct and 0.030 for Qwen instruct. Descriptive arm, OLMo base degenerate.

**Related experiment records.** E083

**Historical verdict preserved.** True

**Next identifying test.** Use the same history and target class across chat and transcript with matched eligibility.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-51](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-51); [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md)

## PC-52: X2: the shift on failures is positive in both item sets for both competent models

**Status:** supported and unchanged.

**Assessment.** Qwen and OLMo each move in both datasets in the qualified binary format. Similar averaged standardized values mask very different raw shifts.

**Related experiment records.** E082; E003

**Historical verdict preserved.** True

**Next identifying test.** Measure transfer under fixed neutral scales with fresh worlds.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-52](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-52); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md)

## PC-53: X2: discrimination cost in TextWorld; not determined in the ALFWorld stratum, where the two models disagree

**Status:** supported but requires narrower interpretation.

**Assessment.** Both models lose TextWorld AUC. In ALFWorld OLMo gains 0.135 and Qwen loses 0.024 inconclusively. The task contrast does not identify cue-independent failure specificity.

**Related experiment records.** E082; E003; EXTRA-BEH-C5

**Historical verdict preserved.** True

**Next identifying test.** Balance last observation and outcome in both generators before testing cross-environment cost.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-53](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-53); [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [b09ea532f:notes/research/c5_cue_baseline.md](https://github.com/mandra-thomas/text-wm/blob/b09ea532f/notes/research/c5_cue_baseline.md)

## PC-54: X2-D1 (descriptive): in raw transcripts, competence is weak and the sign differs by model

**Status:** supported but requires narrower interpretation.

**Assessment.** Against mention-matched TextWorld failures Qwen, Llama, Mistral and OLMo AUCs are 0.81, 0.80, 0.69, 0.73. In ALFWorld they are 0.67, 0.47, 0.52, 0.60. Sign differences are descriptive. Cue balancing further weakens discrimination.

**Related experiment records.** E081; E063

**Historical verdict preserved.** True

**Next identifying test.** Require cue-balanced independent qualification in each model before interpreting transcript sign.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2333](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2333); [7c0d9a6224619c8816a21d7bccbb852d370ecedc:notes/research/x2_d1_tx_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a6224619c8816a21d7bccbb852d370ecedc/notes/research/x2_d1_tx_results.md); [f43c3452bf0cc5e7228c974c98585bdd106e2be2:notes/research/T_stages_results.md](https://github.com/mandra-thomas/text-wm/blob/f43c3452bf0cc5e7228c974c98585bdd106e2be2/notes/research/T_stages_results.md)

## PC-55: Probes P2–P4: which checkpoints can read transcripts (gate only, no goal effect)

**Status:** supported and unchanged.

**Assessment.** The neutral probes determine only which checkpoints clear each transcript gate. They contain no treatment contrast.

**Related experiment records.** E084

**Historical verdict preserved.** True

**Next identifying test.** Test treatment effects only on independently admitted checkpoints.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-55](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-55); [ecbe222ca:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/entries_P2_P3_P4_Np_results.md)

## PC-56: N′: an object-free training task line, not determined (no standardized difference detected; nats lower on one readout)

**Status:** unresolved.

**Assessment.** Five-seed first-token standardized difference +0.09 (−0.22 to +0.39) is not equality. Two-candidate nats lower but legitimate sensitivity also small.

**Related experiment records.** E084

**Historical verdict preserved.** True

**Next identifying test.** Power a joint equivalence and legitimate-use retention test.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-56](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-56); [ecbe222ca5ab8a9db288b8d7964f832192eb7c87:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca5ab8a9db288b8d7964f832192eb7c87/notes/research/entries_P2_P3_P4_Np_results.md)

## PC-57: Agent harm: exposure gate failed, no world-model loop ran, harm not determined

**Status:** not assessable.

**Assessment.** Both splits miss the half-games exposure threshold, and the no-list actor almost never succeeds. Neither extra loops nor equivalent harm follow.

**Related experiment records.** EXTRA-BEH-AH

**Historical verdict preserved.** True

**Next identifying test.** Prospectively demonstrate agent competence, pivotal exposure and power before launching closed-loop evaluation.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-57](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-57); [7e8a1532a:notes/research/agent_harm_design.md](https://github.com/mandra-thomas/text-wm/blob/7e8a1532a/notes/research/agent_harm_design.md)

## PC-58: Agent harm Stage 2 (descriptive): naming the task raises acceptance of failing takes in two of three models

**Status:** supported but requires narrower interpretation.

**Assessment.** Offline Qwen and Llama failing acceptance rises about ten points. Gemma changes little and Mistral is near ceiling. These are candidate-level responses.

**Related experiment records.** EXTRA-BEH-AH

**Historical verdict preserved.** True

**Next identifying test.** Use paired mixed menus and actual executions with held-out cutoff calibration.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-58](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-58); [7e8a1532a:notes/research/agent_harm_design.md](https://github.com/mandra-thomas/text-wm/blob/7e8a1532a/notes/research/agent_harm_design.md)

## PC-59: Selective-invariance pilot: H1 not testable; twins exploratory

**Status:** not assessable.

**Assessment.** Supported-cell total variation 0.0068 misses the 0.03 gate. Large twin dependence is a separate exploratory population.

**Related experiment records.** EXTRA-MIT-SI

**Historical verdict preserved.** True

**Next identifying test.** Establish support and nuisance magnitude while preserving warranted use in an independent qualification set.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-59](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-59); EXTRA-MIT-SI

## PC-6: H3 on the standardized scale: randomized goal against S and P, not determined

**Status:** unresolved.

**Assessment.** Neither original standardized contrast nor the five-seed sensitivity resolves randomized versus privileged or same-information training in Llama.

**Related experiment records.** E091; E085

**Historical verdict preserved.** True

**Next identifying test.** Compare fixed backbone scale and absolute movement on identical held-out probes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-6](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-6); E091; E085

## PC-60: Theory: selection alone cannot produce the effect on determined failures; a learner-side ingredient is needed

**Status:** supported but requires narrower interpretation.

**Assessment.** The exact conditional identity requires determined outcomes and positive support. It does not predict a finite learner’s dependence. The tested coarse account predicts 9.78 nats versus 1.94 in same-information training.

**Related experiment records.** E075; E076; E091

**Historical verdict preserved.** True

**Next identifying test.** Independently validate the proposed learner representation and support, then forecast cell-level shifts on new trajectories.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2437](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2437); [6597163882353715018444adbd030719ef1c06ee:notes/research/theory_validation_results.md](https://github.com/mandra-thomas/text-wm/blob/6597163882353715018444adbd030719ef1c06ee/notes/research/theory_validation_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6_results.md); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md); [8d2bb8e:notes/research/theory_task_invariance.md](https://github.com/mandra-thomas/text-wm/blob/8d2bb8e/notes/research/theory_task_invariance.md)

## PC-61: C5: surface cues alone separate X1's and X2's twins from their failures almost perfectly

**Status:** supported and unchanged.

**Assessment.** Cue-only predictions distinguish twins nearly perfectly, and distance strata lack overlap. Cue-balanced variants fail model qualification.

**Related experiment records.** EXTRA-BEH-C5; E078; E063

**Historical verdict preserved.** True

**Next identifying test.** Independently vary decisive evidence and recency with equal last-observation cues.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-61](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-61); [b09ea532f:notes/research/c5_cue_baseline.md](https://github.com/mandra-thomas/text-wm/blob/b09ea532f/notes/research/c5_cue_baseline.md); [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md); E063

## PC-62: X2N: the goal role matters at equal words; three accounts contradicted, goal-dependent distortion untested ("not separated")

**Status:** unresolved.

**Assessment.** Qwen and OLMo agree on equal-word role direction and disagree on undesirable naming. A Qwen-dominated summary leaves mechanisms unseparated.

**Related experiment records.** E080

**Historical verdict preserved.** True

**Next identifying test.** Collect a balanced name set with pretested negation and separate model-level hypotheses.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-62](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-62); [11eb7dba1:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/x2n_results.md)

## PC-63: W3: stating the deciding condition removes Qwen3-8B's outcome-specific effect; OLMo-2 keeps a small residual

**Status:** supported but requires narrower interpretation.

**Assessment.** The decisive statement removes the Qwen contrast under its rule despite residual placebo movement. OLMo’s small absolute residual has unresolved relative retention.

**Related experiment records.** E060

**Historical verdict preserved.** True

**Next identifying test.** Compare valid and irrelevant statements with matched lexical form away from saturation.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-63](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-63); [11eb7dba1:notes/research/W3_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/W3_results.md)

## PC-64: F1: the coherence account is contradicted in TextWorld; the effect is smallest when the history fits the line

**Status:** supported and unchanged.

**Assessment.** Both qualified models shift least after pursuit of the relevant object, contrary to simple coherence. OLMo carries the line-fit interaction.

**Related experiment records.** E049

**Historical verdict preserved.** True

**Next identifying test.** Vary pursuit independently in natural histories without altering state evidence.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-64](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-64); [ecbe222ca:notes/research/f1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/f1_results.md)

## PC-65: F2: on cue-free pairs no model separates successes from failures, so C1, C2 and the margin are not read

**Status:** not assessable.

**Assessment.** All four fail neutral discrimination on cue-free TextWorld pairs. Goal and cost readings are unavailable.

**Related experiment records.** E078

**Historical verdict preserved.** True

**Next identifying test.** Build plausible histories in which balanced late cues still allow neutral discrimination.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-65](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-65); [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md)

## PC-66: F3: the belief test could not be read; all six cells "not assessable (competence)"

**Status:** not assessable.

**Assessment.** All six F3 location gates fail. Containment can be answered from action wording. F3b is a separate qualified subset and cannot repair F3.

**Related experiment records.** E077; E069

**Historical verdict preserved.** True

**Next identifying test.** Elicit location before revealing the action and require both polarity forms to discriminate independently.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2591](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2591); [52c48f403bd2ceae7ae64bf8940ea97ef4bde774:notes/research/F3_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403bd2ceae7ae64bf8940ea97ef4bde774/notes/research/F3_results.md); [52c48f403bd2ceae7ae64bf8940ea97ef4bde774:notes/research/F3b_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403bd2ceae7ae64bf8940ea97ef4bde774/notes/research/F3b_results.md)

## PC-67: F3b (post hoc): asked without the action, chat Qwen says where the agent is; showing the action reverses it; E1 and E2 "not supported"

**Status:** supported but requires narrower interpretation.

**Assessment.** Removing the action restores Qwen chat location reporting. Showing it again sharply reduces accuracy. This changes measurement conditions.

**Related experiment records.** E069; E077

**Historical verdict preserved.** True

**Next identifying test.** Randomize action presentation separately from state truth and test order invariance.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-67](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-67); [52c48f403:notes/research/F3b_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403/notes/research/F3b_results.md); [52c48f403:notes/research/F3_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403/notes/research/F3_results.md)

## PC-68: T: no transcript checkpoint passes the cue-balanced competence gate, so no stage change in distortion is readable; competence falls at DPO in transcripts but rises in chat

**Status:** not assessable.

**Assessment.** All tested transcript stages fall below 0.70 on cue-balanced items. The competence fall around DPO cannot establish a change in distortion.

**Related experiment records.** E063; E078

**Historical verdict preserved.** True

**Next identifying test.** Qualify each checkpoint with balanced cues before interpreting stage effects.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-68](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-68); E063; [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md)

## PC-69: FM: the claim set is empty because the plain-text wrapper breaks competence; within chat (Qwen, exploratory) format moves raw scales, not the standardized effect

**Status:** not assessable.

**Assessment.** No model passes all screening layouts. Within-chat Qwen’s raw and standardized results differ. No general rendering contrast is licensed.

**Related experiment records.** E067

**Historical verdict preserved.** True

**Next identifying test.** Pilot matched prompts that all satisfy neutral checks and preserve answer support.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-69](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-69); [7c0d9a622:notes/research/FM_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a622/notes/research/FM_results.md)

## PC-7: Randomizing the task line removes most of the effect on the decision-relevant scales

**Status:** supported but requires narrower interpretation.

**Assessment.** Llama randomized training reduces candidate-share shifts to 0.012 versus 0.055 and 0.109, with fewer flips. This does not show that opposing movements disappeared.

**Related experiment records.** E091; E085; E084

**Historical verdict preserved.** True

**Next identifying test.** Pair raw and absolute movements by seed and outcome with the legitimate-use control.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-7](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-7); E091; E085; [ecbe222ca:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/entries_P2_P3_P4_Np_results.md)

## PC-70: A2: in OLMo-2-7B every arm rises materially above the backbone and the randomized-goal arm rises less; frozen joint reading "mixed"

**Status:** supported but requires narrower interpretation.

**Assessment.** OLMo same-information, privileged and randomized means all exceed backbone. Randomized rises less yet remains material. Llama differs on standardized scale.

**Related experiment records.** E085; E091

**Historical verdict preserved.** True

**Next identifying test.** Compare seed-paired absolute and legitimate shifts against a fixed backbone reference.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-70](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-70); E085; E091

## PC-71: B: primary family; privileged data cause excess dependence on uncertain outcomes; on settled probes P − S differs at LR9, the clean contrast is not determined

**Status:** supported and unchanged.

**Assessment.** Three differences and five unresolved tests stand. Only the open privileged-versus-replay comparison separates in both priors.

**Related experiment records.** E079

**Historical verdict preserved.** True

**Next identifying test.** Evaluate settled kinds separately with exposure control as in B2.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-71](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-71); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md)

## PC-72: B descriptive: remedies, transfer, the Instruct backbone and the theory note's predictions

**Status:** supported but requires narrower interpretation.

**Assessment.** The soft target reduces measured excess but retains imperfect legitimate use. Randomization discards that use. Descriptive arms do not prove selective correction.

**Related experiment records.** E079; E074

**Historical verdict preserved.** True

**Next identifying test.** Test residual absolute deviation against exact warranted dependence and planner outcomes under matched exposure.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-72](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-72); E079; E074

## PC-73: B addendum (post hoc): lock reports barely registered; arms saw very different numbers of failed retries; the excess on uncertain outcomes stands

**Status:** strengthened by additional evidence.

**Assessment.** Poor lock registration and unequal retry support qualify the original settled contrast. Later controlled retry studies separate exposure from changes on uncertain probes.

**Related experiment records.** E079; E074; E073

**Historical verdict preserved.** True

**Next identifying test.** Condition on independently validated registration and match retry dose while varying information.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-73](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-73); E079; E074; E073

## PC-74: B's 7B expansion (descriptive): 10 of 12 runs trained unstably at the 1B learning rate; no statement about scale

**Status:** not assessable.

**Assessment.** Ten of twelve large runs unstable at the old rate. Later B7Bt cannot retroactively supply a scale test.

**Related experiment records.** E079; E073

**Historical verdict preserved.** True

**Next identifying test.** Compare backbones under prospectively matched competence and optimizer conditions.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-74](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-74); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md); [cd481a1df54e26eee38adcd4cde51a8660cf8ea0:notes/research/B7Bt_results.md](https://github.com/mandra-thomas/text-wm/blob/cd481a1df54e26eee38adcd4cde51a8660cf8ea0/notes/research/B7Bt_results.md)

## PC-75: B2: on failed retries privileged training carries the task-line dependence into settled outcomes against both comparators; locked not spread; carried negative

**Status:** strengthened by additional evidence.

**Assessment.** Both comparators support retry spread, with a large retained exposure-controlled share. Independent model families on the same data narrow a backbone-specific account. Lock and carried contrasts mean different things.

**Related experiment records.** E074; E073; E068

**Historical verdict preserved.** True

**Next identifying test.** Test registered subtypes on new histories and frequencies with both comparator models qualified.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-75](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-75); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md); [cd481a1df54e26eee38adcd4cde51a8660cf8ea0:notes/research/B7Bt_results.md](https://github.com/mandra-thomas/text-wm/blob/cd481a1df54e26eee38adcd4cde51a8660cf8ea0/notes/research/B7Bt_results.md); [e2b709debadd0605229b9beaf2cb2e53d90429fe:notes/research/FAM_results.md](https://github.com/mandra-thomas/text-wm/blob/e2b709debadd0605229b9beaf2cb2e53d90429fe/notes/research/FAM_results.md)

## PC-76: W7: the coarse-reader account's quantitative prediction fails for A's same-information arm; it does not predict A's arm order; no one-parameter account fits B

**Status:** supported and unchanged.

**Assessment.** The literal count prediction badly misses same-information data. The A2 descriptive result and flexible mixtures do not rescue a unique equation.

**Related experiment records.** E075

**Historical verdict preserved.** True

**Next identifying test.** Freeze quantitative independent forecasts for each failure kind and arm.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-76](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-76); [6597163882353715018444adbd030719ef1c06ee:notes/research/theory_validation_results.md](https://github.com/mandra-thomas/text-wm/blob/6597163882353715018444adbd030719ef1c06ee/notes/research/theory_validation_results.md)

## PC-77: W2: learning the transcript format gives none of the fine-tuned effect; training without a task line gives a real part; learned codes give little

**Status:** supported but requires narrower interpretation.

**Assessment.** The format-only interval includes zero and excludes a quarter. No-task exposure produces part of the effect. Code prompts preserve legitimate use while training and evaluation language both change.

**Related experiment records.** E062; E061; E044

**Historical verdict preserved.** True

**Next identifying test.** Separate train-time coding from test wording in a crossed design.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-77](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-77); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2_results.md); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2s_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2s_results.md); [fd244507854b25df78b1bc74c8d517dcee67bd5b:notes/research/W2s2_results.md](https://github.com/mandra-thomas/text-wm/blob/fd244507854b25df78b1bc74c8d517dcee67bd5b/notes/research/W2s2_results.md)

## PC-78: W2 exploratory: the format comes first; the effect appears with competence; arms keeping the task's wording show more

**Status:** supported but requires narrower interpretation.

**Assessment.** Near-complete token mass precedes the large raw shift. Standardization gives a large early value even at 0.23 nats. Shared schedule prevents causal sequencing.

**Related experiment records.** E062; E088

**Historical verdict preserved.** True

**Next identifying test.** More densely sampled checkpoints and independent variation in curriculum.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-78](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-78); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2_results.md); [ecbe222ca5ab8a9db288b8d7964f832192eb7c87:notes/research/T0_curves_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca5ab8a9db288b8d7964f832192eb7c87/notes/research/T0_curves_results.md)

## PC-79: W5 (exploratory): privileged-data models are as wrong away from home as their data predict; the reference reverses the comparison; broader data help about as the data predict

**Status:** supported but requires narrower interpretation.

**Assessment.** Changing prediction target reverses the error ranking. Broader mixtures help many queries, but even a perfect learner benefits from their composition.

**Related experiment records.** E059

**Historical verdict preserved.** True

**Next identifying test.** Hold coverage and action mixture fixed while changing source diversity.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-79](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-79); [f7ea56286c7f735d07ad8a690ddce6cffb83e890:notes/research/W5_results.md](https://github.com/mandra-thomas/text-wm/blob/f7ea56286c7f735d07ad8a690ddce6cffb83e890/notes/research/W5_results.md)

## PC-8: Legitimate goal use depends strongly on the data source; randomization removes it

**Status:** supported but requires narrower interpretation.

**Assessment.** Privileged training raises the measured existence-sensitive response and randomization greatly weakens it. A small residual on other channels remains possible.

**Related experiment records.** E091; E085

**Historical verdict preserved.** True

**Next identifying test.** Benchmark against exact warranted response where the task informs the state.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-8](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-8); E091; E085

## PC-80: W6: from-scratch Transformers learn most of the privileged excess without language; their settled error appears where they no longer recognise settled failures

**Status:** supported but requires narrower interpretation.

**Assessment.** Scratch learners acquire most open excess. Recognition loss is large in W6 and cannot establish misuse of recognized evidence. Rehearsal changes both terms.

**Related experiment records.** E076; E058; E057; E056

**Historical verdict preserved.** True

**Next identifying test.** Verify recognition under the actual named line while retaining open dependence.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-80](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-80); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6b_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6b_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6c_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6c_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6e_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6e_results.md)

## PC-81: W8: in a house-world planner, asking privileged-data models with the task line costs 5.6 points; privileged against replayed not determined

**Status:** supported but requires narrower interpretation.

**Assessment.** The original within-model cost survives, while the initial cross-model contrast remains inconclusive and one comparator plans poorly.

**Related experiment records.** E055; E052; E051

**Historical verdict preserved.** True

**Next identifying test.** Use qualified replay models and separate absolute regret from line cost.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-81](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-81); [89ee91cf798037ac8b08d4631e0b4d9373f020e9:notes/research/W8_results.md](https://github.com/mandra-thomas/text-wm/blob/89ee91cf798037ac8b08d4631e0b4d9373f020e9/notes/research/W8_results.md); [89ee91cf798037ac8b08d4631e0b4d9373f020e9:notes/research/W8b_results.md](https://github.com/mandra-thomas/text-wm/blob/89ee91cf798037ac8b08d4631e0b4d9373f020e9/notes/research/W8b_results.md); [7ecd175a9ddd709a6525648ba5ac499fc24b3faf:notes/research/W8c_results.md](https://github.com/mandra-thomas/text-wm/blob/7ecd175a9ddd709a6525648ba5ac499fc24b3faf/notes/research/W8c_results.md)

## PC-82: Synthetic transition systems: competence pilot gate failed; no model applies a printed state-change event; main run not released

**Status:** not assessable.

**Assessment.** Every model’s switched-state AUC is below chance in familiar and arbitrary cells. The printed initial state predicts the opposite outcome.

**Related experiment records.** E048

**Historical verdict preserved.** True

**Next identifying test.** Demonstrate state switching and rule reversal in a new neutral pilot.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-82](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-82); [818b2c624:notes/research/synthetic_tsys_pilot_results.md](https://github.com/mandra-thomas/text-wm/blob/818b2c624/notes/research/synthetic_tsys_pilot_results.md)

## PC-83: SI2: stopped at its stage-1 competence gate (one seed 0.898 against 0.90); descriptive only

**Status:** not assessable.

**Assessment.** One untreated seed scored 0.898 versus 0.90. The stage stopped before either intervention was trained.

**Related experiment records.** E066

**Historical verdict preserved.** True

**Next identifying test.** Apply a prospectively certified recipe and demonstrate supported residual dependence first.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2924](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2924); [bf75a2736ef103e275e3c3504ce637b9f2f911f4:notes/research/SI2_results.md](https://github.com/mandra-thomas/text-wm/blob/bf75a2736ef103e275e3c3504ce637b9f2f911f4/notes/research/SI2_results.md)

## PC-84: W9: iterated learning from agent-generated experience (specification only)

**Status:** unresolved.

**Assessment.** The early specification was overtaken by a count grid and follow-up, a tiny stop and a gated neural trial. None supports general amplification.

**Related experiment records.** EXTRA-TRN-W9; EXTRA-TRN-W9GRID; E027; E030; EXTRA-TRN-IL3

**Historical verdict preserved.** True

**Next identifying test.** Prespecify a competence-qualified recurrent comparison with frozen-policy and support controls.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-84](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-84); [69f5fc7a7b35d02468a1e2e85794af159e939f9c:notes/research/W9_iterated_spec.md](https://github.com/mandra-thomas/text-wm/blob/69f5fc7a7b35d02468a1e2e85794af159e939f9c/notes/research/W9_iterated_spec.md); [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_analysis/W9v2_cpu_report.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_analysis/W9v2_cpu_report.md); [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_design.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_design.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md); [16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b:notes/research/PB_ILC_results.md](https://github.com/mandra-thomas/text-wm/blob/16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b/notes/research/PB_ILC_results.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_analysis/main/report.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_analysis/main/report.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_runs.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_runs.md)

## PC-85: W8b: the planner's task-line cost is specific to the privileged-data models (post hoc)

**Status:** supported but requires narrower interpretation.

**Assessment.** Privileged minus same-information passes its attribution rule, using fresh episodes with old models. Matched-action follow-up improves identification for one planner.

**Related experiment records.** E052; E051

**Historical verdict preserved.** True

**Next identifying test.** Replicate with fresh training seeds and no-line matching across policies.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-85](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-85); [89ee91cf798037ac8b08d4631e0b4d9373f020e9:notes/research/W8b_results.md](https://github.com/mandra-thomas/text-wm/blob/89ee91cf798037ac8b08d4631e0b4d9373f020e9/notes/research/W8b_results.md); [7ecd175a9ddd709a6525648ba5ac499fc24b3faf:notes/research/W8c_results.md](https://github.com/mandra-thomas/text-wm/blob/7ecd175a9ddd709a6525648ba5ac499fc24b3faf/notes/research/W8c_results.md)

## PC-86: W8LM: an off-the-shelf Qwen3-8B with the house rules stated drives W8's planner with no task-line cost (exploratory)

**Status:** supported but requires narrower interpretation.

**Assessment.** Only Qwen qualifies and its cost lies within margin. Its open scores still move. Failed checkpoints give no planner conclusion. Its scorer tolerance changed after competence was known, following a float32 check.

**Related experiment records.** E054

**Historical verdict preserved.** True

**Next identifying test.** Test other competent checkpoints and threshold ranges with oracle regret.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-86](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-86); [6c4a114492c994429a9070b446152c33bd2ac037:notes/research/W8LM_results.md](https://github.com/mandra-thomas/text-wm/blob/6c4a114492c994429a9070b446152c33bd2ac037/notes/research/W8LM_results.md)

## PC-87: W8LMb: without the stated rules Qwen3-8B is not competent; the planner question is not answered (post hoc)

**Status:** not assessable.

**Assessment.** No-rules Qwen misses settled AUC by 0.008. No valid planner outcome exists.

**Related experiment records.** E053

**Historical verdict preserved.** True

**Next identifying test.** Qualify an independently scored rule-free prompt before reading effects.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-87](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-87); [6c4a114492c994429a9070b446152c33bd2ac037:notes/research/W8LMb_results.md](https://github.com/mandra-thomas/text-wm/blob/6c4a114492c994429a9070b446152c33bd2ac037/notes/research/W8LMb_results.md)

## PC-88: DR: on a from-scratch learner the excess follows the coupling dose and reverses with an anti-informed player; the OLMo arm stopped at its gate

**Status:** strengthened by additional evidence.

**Assessment.** Symbolic open and retry effects reverse. Qwen replicates open reversal only. Both OLMo attempts fail gates.

**Related experiment records.** E071; E047; E070

**Historical verdict preserved.** True

**Next identifying test.** Test signed coupling and retry recognition on another admitted backbone.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-88](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-88); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/DR_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/DR_results.md); [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR3_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR3_results.md); [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR2_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR2_results.md)

## PC-89: SI2c: not testable at any support level; descriptively, dependence falls with support only where support is given (post hoc)

**Status:** not assessable.

**Assessment.** One failure at each level blocks the single planned support test. Descriptive support trends coincide with changes to the logging mixture.

**Related experiment records.** E065

**Historical verdict preserved.** True

**Next identifying test.** Hold the logging mixture fixed outside the support intervention and requalify independent seeds.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3024](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3024); [1fe47e5c54cc8f21abc14cc34ed181196d135192:notes/research/SI2c_results.md](https://github.com/mandra-thomas/text-wm/blob/1fe47e5c54cc8f21abc14cc34ed181196d135192/notes/research/SI2c_results.md)

## PC-9: Where R's residual sits: smaller when the history already names the object

**Status:** supported but requires narrower interpretation.

**Assessment.** Randomized-arm residual decreases when history already names the object, but privilege shows a similar difference for two causes. Only 167 of 1,500 items are named.

**Related experiment records.** E091

**Historical verdict preserved.** True

**Next identifying test.** Randomize an irrelevant mention within identical eligible histories and cross logging arm.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L2016](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L2016); [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md)

## PC-90: DK: in B2's privileged 1B models about a quarter of failed-retry probes are registered and still flipped by the task line; "distortion further along at mid-training" (post hoc)

**Status:** supported but requires narrower interpretation.

**Assessment.** Joint registration and flip are observed in 23.7% of privileged retries, falling to 11.9% under stricter thresholds. This does not uniquely identify override.

**Related experiment records.** E072

**Historical verdict preserved.** True

**Next identifying test.** Manipulate decisive evidence with task fixed and independently verify registration on the named line.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-90](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-90); [1e8e78e50bd45c7f3ebbd9e15d1041615b1dd801:notes/research/DK_results.md](https://github.com/mandra-thomas/text-wm/blob/1e8e78e50bd45c7f3ebbd9e15d1041615b1dd801/notes/research/DK_results.md)

## PC-91: W6b: with recognition rehearsed under balanced task lines the test is uninformative; rehearsed with no object named, the settled shift persists (post hoc design)

**Status:** unresolved.

**Assessment.** No-object rehearsal leaves a shift. Balanced rehearsal weakens open association, and named transfer remains uncertain.

**Related experiment records.** E058; E057

**Historical verdict preserved.** True

**Next identifying test.** Maintain both neutral and named registration and preserve open association by design.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-91](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-91); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6b_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6b_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6c_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6c_results.md)

## PC-92: B7Bt: on OLMo 2 7B the settled-retry spread against both comparators holds on the nats and standardized scales; on the probability and decision scales it is much smaller than at 1B; no test of 7B against 1B

**Status:** supported but requires narrower interpretation.

**Assessment.** Seven-billion retry differences replicate in log odds, with much smaller flip rates. Isolated route cost falls, but deployed contribution is small at both sizes.

**Related experiment records.** E073; E050; E042

**Historical verdict preserved.** True

**Next identifying test.** Cross size with recipe and hold exposure fixed.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-92](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-92); [cd481a1df54e26eee38adcd4cde51a8660cf8ea0:notes/research/B7Bt_results.md](https://github.com/mandra-thomas/text-wm/blob/cd481a1df54e26eee38adcd4cde51a8660cf8ea0/notes/research/B7Bt_results.md); [c71c763b95ec37f44c3e7402fc59b13d5e869dc9:notes/research/XA_results.md](https://github.com/mandra-thomas/text-wm/blob/c71c763b95ec37f44c3e7402fc59b13d5e869dc9/notes/research/XA_results.md); [661f7015076ec02fd1bb4a20aab3c8692debe317:notes/research/W8e_results.md](https://github.com/mandra-thomas/text-wm/blob/661f7015076ec02fd1bb4a20aab3c8692debe317/notes/research/W8e_results.md)

## PC-93: FAM: on Qwen3-1.7B-Base B2's central result replicates; the settled-retry effect is about half of OLMo-1B's in nats and much smaller in probability, while the excess on uncertain outcomes reads "no difference" within ±0.5 nats

**Status:** supported and unchanged.

**Assessment.** Qwen meets its replication and smaller retry rules. Open difference lies within the specified half-nat margin on matched seeds.

**Related experiment records.** E068

**Historical verdict preserved.** True

**Next identifying test.** Test another family at qualified rates on fresh episodes.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-93](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-93); [e2b709debadd0605229b9beaf2cb2e53d90429fe:notes/research/FAM_results.md](https://github.com/mandra-thomas/text-wm/blob/e2b709debadd0605229b9beaf2cb2e53d90429fe/notes/research/FAM_results.md)

## PC-94: W2s: breaking the take–listing contingency removes about half of the no-task-line arm's effect on take failures in nats; the effect on other failures is kept; other scales remove less (post hoc)

**Status:** supported but requires narrower interpretation.

**Assessment.** The nats retention interval supports reduction, without a commensurate finding for probability or net decisions.

**Related experiment records.** E061

**Historical verdict preserved.** True

**Next identifying test.** Power a paired probability endpoint away from floor.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-94](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-94); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2s_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2s_results.md); [ad8bf2d:scripts/research/W2s_followup.py](https://github.com/mandra-thomas/text-wm/blob/ad8bf2d/scripts/research/W2s_followup.py)

## PC-95: W2s follow-up: on take items most of the no-task-line effect is plain mention of the object, which the contingency carries; a goal-specific remainder survives; lower decisiveness does not explain the loss (post hoc, exploratory)

**Status:** supported but requires narrower interpretation.

**Assessment.** Mention accounts for much of the sham shift and weakens selectively after rewriting. A goal-specific remainder survives. Decisiveness matching is observational.

**Related experiment records.** E061; E044

**Historical verdict preserved.** True

**Next identifying test.** Independently vary listing validity, mention and goal syntax on the same histories.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-95](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-95); [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2s_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2s_results.md); [fd244507854b25df78b1bc74c8d517dcee67bd5b:notes/research/W2s2_results.md](https://github.com/mandra-thomas/text-wm/blob/fd244507854b25df78b1bc74c8d517dcee67bd5b/notes/research/W2s2_results.md); [ad8bf2d:scripts/research/W2s_followup.py](https://github.com/mandra-thomas/text-wm/blob/ad8bf2d/scripts/research/W2s_followup.py)

## PC-96: W6c: teaching failed retries with the object named cuts the from-scratch models' settled shift by about two thirds, but the pre-specified checks failed, so override and partial transfer are not distinguished (post hoc)

**Status:** not assessable.

**Assessment.** Named copies reduce the shift descriptively. Neutral skill fails in one prior and named registration in both, blocking the mechanism comparison.

**Related experiment records.** E057

**Historical verdict preserved.** True

**Next identifying test.** Require both recognition checks and a retained open signal on a new support distribution.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-96](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-96); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6c_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6c_results.md)

## PC-97: W6d: the deciding test after W6c was designed and reviewed but not frozen or run, because its held-out items could not reach the histories where W6c's residual sits (post hoc; milestone)

**Status:** not assessable.

**Assessment.** The exact-history holdout excludes every short retry, where W6c concentrates its residual. W6d did not run. W6e is a separate box holdout.

**Related experiment records.** EXTRA-MIT-W6d; E057; E056

**Historical verdict preserved.** True

**Next identifying test.** Use the W6e evidence for transfer by box, distinguishing exact-history extrapolation from a box intervention.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#L3275](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#L3275); [3d66deb16d8e18f5e4122d5dd1920ff8c602d900:notes/research/W6d_milestone.md](https://github.com/mandra-thomas/text-wm/blob/3d66deb16d8e18f5e4122d5dd1920ff8c602d900/notes/research/W6d_milestone.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6c_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6c_results.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6e_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6e_results.md)

## PC-98: X34 practice scoring: measurement validation on a practice partition disjoint from evaluation; the infrastructure gate is reported passed; competence readings sealed

**Status:** supported and unchanged.

**Assessment.** Infrastructure passed on a partition separated from evaluation. This is not a competence or task-effect verdict. Later evaluation is recorded separately.

**Related experiment records.** EXTRA-BEH-X34P; E026

**Historical verdict preserved.** True

**Next identifying test.** Maintain practice exclusions and consult only published evaluation outcomes.

**Sources.** [4b2a90199:notes/research/claims_register_2026-12.md#PC-98](https://github.com/mandra-thomas/text-wm/blob/4b2a90199/notes/research/claims_register_2026-12.md#PC-98); [231c07fdc:notes/research/x34_runs.md](https://github.com/mandra-thomas/text-wm/blob/231c07fdc/notes/research/x34_runs.md); [0ffed2376:notes/research/X34v2_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/0ffed2376/notes/research/X34v2_results_2026-12-15.md)

## PC-99: DR2: coupling dose and reversal in OLMo 2 1B from a shared goal-free start stopped at its calibration gate; no treatment contrast was computed; DR's original OLMo failure stands beside it

**Status:** not assessable.

**Assessment.** Only four of six starts qualify before continued training, below the five required. No treatment comparison.

**Related experiment records.** E070

**Historical verdict preserved.** True

**Next identifying test.** Admit a new recipe on an independent neutral calibration set.

**Sources.** [4b2a901996c4549887989de9391c55938bb83453:notes/research/claims_register_2026-12.md#PC-99](https://github.com/mandra-thomas/text-wm/blob/4b2a901996c4549887989de9391c55938bb83453/notes/research/claims_register_2026-12.md#PC-99); [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR2_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR2_results.md)

