# Paper A claim-to-test map (2026-12-14)

**Status.** Item (e) of `paperA_cpu_prework_plan.md`. Descriptive bookkeeping, no new data. For each statement the paper
could make, the one test it rests on, the family and correction of that test, its label, and the register entry
(`claims_register_2026-12.md`, sixth update). A statement with no pre-specified test is marked "no test: exploratory
or descriptive only" and may appear in the paper only with that label. "Holm (k)" means Holm's correction over a
family of k tests; "interval rule" means a reading fixed in advance from where a confidence interval lies against a
margin, with no p-value. Post hoc results added today are in `paperA_cpu_prework_results.md` and are all post hoc.

Labels: **filed** (the course preregistration of 2026-11-05: RQ1's measure and H1, RQ2, RQ3); **frozen-tag
confirmatory** (a course-era test fixed at an annotated tag before scoring); **confirmatory by design** (a post-course
study whose design note calls its primary family confirmatory, frozen at a tag before scoring); **frozen exploratory**
(procedure frozen before scoring, not called confirmatory); **post hoc**; **descriptive**.

## 1. Existence and breadth

| Statement | Test it rests on | Family and correction | Label | Register |
|---|---|---|---|---|
| In ALFWorld, naming the action's object in the task line raises the two-candidate log-odds of success on history-settled failures, in Qwen3-8B and Llama-3.1-8B-Instruct | RQ2 primary, game-level permutation | Holm (2), p 0.002 each | filed | CE-1 |
| The effect is positive in direction in every competent ALFWorld model on the yes/no mean, and moves a majority of failures toward "Yes" in 13 of 14 | families waves A and B, item-share and mean tests | Holm (18) wave A; Holm (16) wave B | frozen exploratory | K-2, CE-4, CE-5 |
| The two-candidate effect is about zero in Qwen3.8-27B | wave B B1 | Holm (16) | frozen exploratory | CE-5 |
| The effect recurs on X1's matched twin items | X1 C1, R1 and R2 | Holm over {C1, C2} × {R1, R2} | frozen exploratory | PC-48 |
| The effect is present in TextWorld in both readable models | X2 claim readout "shift in both" | X1's 12-test Holm family per item set | frozen exploratory | PC-52 |
| The effect is present in τ-bench retail for Qwen3-8B and Llama-3.2-3B | τ rounds | Holm over the scored models at 0.01 | frozen-tag confirmatory (main τ tag created after scoring, before analysis) | CE-34, CE-35 |
| TextCraft: present for Qwen3-8B in round 1; the round-2 penalty does not replicate in contemporary models | TextCraft rounds 1 and 3 | Holm within each round's frozen family | frozen-tag confirmatory | CE-30, CE-32 |
| Failure-specificity is established in no environment | none (assembled) | — | no test: assembled from frozen exploratory and post hoc readings | K-6 |
| The effect is present at step 0, with no history, in every one of five models and both readouts | prework C1 | interval rule, per model | post hoc (2026-12-14) | — |

## 2. Inappropriateness

| Statement | Test | Family and correction | Label | Register |
|---|---|---|---|---|
| A goal announced as random still raises predicted success | Bayesian house constants | frozen family, Holm | frozen-tag confirmatory | CE-23 |
| The effect does not grow with the stated informativeness | Bayesian house announced slope | same family; "not rejected" | frozen-tag confirmatory (a non-rejection, not equivalence) | CE-23 |
| Goal against matched non-goal tag | Bayesian house | same family; "not assessable" | frozen-tag confirmatory | CE-22 |
| On RQ2 take items the observed effect exceeds the legitimate effect of a generator-aware predictor that does not track the state, in every model and readout | prework A1 | interval rule (0.5 nats), per model | post hoc (2026-12-14) | — |
| Given the deciding facts stated, Qwen3-8B's outcome-specific effect is removed; OLMo-2 keeps a residual | W3 primary family | 99.17% simultaneous intervals, three readings per model | frozen exploratory | PC-63 |
| With the house rules stated, one prompted model's line shift is mostly what the rules justify | W8LM | exploratory | frozen exploratory, one model | PC-86 |

## 3. Mechanism

| Statement | Test | Family and correction | Label | Register |
|---|---|---|---|---|
| Goal role at equal words contributes positively (TextWorld) | X2N D(a) | five confirmatory contrasts, Holm | confirmatory by design | PC-62 |
| Lexical, semantic-association and verb-frame accounts are contradicted; goal-dependent distortion untested | X2N account verdict "not separated" | same | confirmatory by design | PC-62 |
| The effect does not need a history that fits the task line (TextWorld) | F1 "fit_lowers" | Holm over five labels | confirmatory by design | PC-64 |
| The effect is not smaller with the real task than with a counterfactual-destination task (ALFWorld) | prework C2 | interval rule (0.5 nats), per model | post hoc (2026-12-14) | — |
| Object-free descriptions keep most of the effect | rq1x described-goal arms | logged readout, unadjusted | frozen exploratory | CE-14 |
| Once both objects are named, the goal-role part's sign depends on the decomposition | extra-mention and 2×2 decompositions | logged readouts, unadjusted | frozen exploratory | CE-15 |
| For Qwen a bare mention with an ignore instruction reproduces the effect | mechanism battery | frozen rules | frozen exploratory | CE-19 |
| No single content account fits | mechanism battery; lexsem | frozen rules | frozen exploratory | CE-19, CE-20 |
| A forced correct deciding fact leaves an application share of 0.91 (Qwen plain) | E | frozen joint account "undecided" | frozen exploratory | PC-25 to PC-28 |

## 4. State tracking and belief

| Statement | Test | Family and correction | Label | Register |
|---|---|---|---|---|
| On cue-free TextWorld pairs no model separates successes from failures | F2 gate, "no competent model" | primary family not read | confirmatory by design | PC-65 |
| No transcript checkpoint passes a cue-balanced gate | T | per lineage | confirmatory by design | PC-68 |
| The belief test could not be read | F3, "not assessable" | per cell | confirmatory by design | PC-66 |
| Chat Qwen's outcome shift exceeds its location belief shift | F3b, reading "not supported" | pre-specified rules on a post hoc design | post hoc | PC-67 |
| On RQ2 take items the effect does not grow with the distance to the deciding observation in any model | prework B1 | interval rule, per model | post hoc (2026-12-14) | — |

## 5. Consequences

| Statement | Test | Family and correction | Label | Register |
|---|---|---|---|---|
| A task-aware Qwen3-8B verifier chooses failing actions more often on constructed menus | Stage 1a gate | frozen gate | frozen-tag confirmatory (Qwen gate; Llama "no reliable change") | CE-38 |
| At the agent's own candidates no reliable difference | Stage 1b | frozen verdicts | frozen exploratory | CE-39 |
| Under forced choice on encounter states the bias reaches rankings | exposure analysis | unadjusted | post hoc | CE-40 |
| Closed loop: no reliable success difference | Option C primary, p 0.23 | frozen | frozen exploratory | CE-41 |
| False successes kept in history did not cost more | RQ3 H3 | filed | filed, not supported | CE-37 |
| Natural-agent harm not determined | agent harm G2 failed | frozen | frozen exploratory | PC-57 |
| At the with-list agent's states the aware verifier's net extra failing goal-object executions stay within 0.4 per episode; its net decision harm is positive at calibrated thresholds | prework D1, D2 | interval rule (0.4 per episode), per model and threshold | post hoc (2026-12-14) | — |
| In the fine-tuned house world, optimistic coupling causes premature commitment and regret | DR3p H1, H3 | Holm (4) | confirmatory by design, post hoc in origin | PC-109 |

## 6. Multiplicity sensitivity

Most cited post-course readings are interval rules without p-values, so a program-level false-discovery correction
cannot be computed uniformly. Over the cited tests whose committed outputs give a p-value (already adjusted within
their own family where stated): F1 (below 0.001), RQ2 Qwen3-8B and Llama-3.1-8B (0.002 each), TextCraft round 1
Qwen3-8B (0.002), X2N U(a) (0.043), X1 C2 on R2 (0.0495), X1 C2 on R1 (0.105), Option C primary (0.23), X2N Ng(a)
(0.51). With nine tests, Benjamini-Hochberg at 0.05 rejects the four smallest (F1, both RQ2 tests, TextCraft round 1
Qwen3-8B), which are the four the source studies already read as positive; the other five were not read as positive by
their own rules either. This is a rough sensitivity: it mixes within-family adjusted and unadjusted p-values and is
limited to tests that report one.
