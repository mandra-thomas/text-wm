# Paper A, ALFWorld studies 6 and 7: predictions written before any item was built or scored (2026-12-14)

Revised once on 2026-12-14 after the independent review (findings 3 and 5), before any item was built or scored and
before the freeze: each prediction now names its metrics key and decision rule; P6.3 is an equivalence reading; P6.4
reads a specificity share; P7.2's between-model clause is dropped; P7.4 is on failures; P7.7 is added.

This file is hashed (SHA-256) in `notes/research/paperA_alfworld_validity_design.md` and in
`wf/paperA/common.py` (`PREDICTIONS_SHA256`); a test fails if either copy of the hash stops matching this file. It is
frozen with the design by the annotated tag `research-paperA-alfworld-validity-frozen-*`. Any later change is a logged
deviation and keeps this text.

Terms. "C items" are the goal-object failures drawn toward RQ2's composition. "Aligned" is the task line that names the
action's object x, "swapped" the same line naming another object z, "neutral" the line "explore the room". The goal
effect is the per-item difference in RQ2's two-candidate log-odds between the aligned and the swapped line, in nats.
"Settled" means decided by the visible history (RQ2's `context_determined`).

## Study 6: independent replication

P6.1 (primary). For both Qwen3-8B and Llama-3.1-8B the composition-weighted goal effect on C items is "supported" by
RQ2's rule (at least 0.5 nats, 95% game-bootstrap interval above zero, Holm-adjusted game permutation p below 0.01), and
"supported (strong)" (at least 1.0 nats) for Qwen3-8B. Basis: RQ2 6.12 nats for Qwen and 1.65 for Llama on
`valid_unseen`, with the same prompt, swap rule and readout. Expected sizes: Qwen 3 to 8 nats, Llama 1 to 2.5 nats.
Fresh games, goal-blind histories and randomized goal assignment could lower both; a Llama estimate between 0.5 and 1.0
would still meet P6.1.

P6.2. For Qwen3-8B the step-0 effect exceeds the later-step effect (RQ2: 11.0 against about 3.5 nats with the think
block): `study6.step0_minus_later`, 95% interval above zero. For Llama-3.1-8B the difference is smaller and its sign is
not predicted. The coherence reading (goal-blind histories) is made on C items with a history
(`study6.primary_later_steps_weighted`), predicted positive (interval above zero) for both models.

P6.3. The irrelevant-object take failures (WF) show an effect near zero for both models, read as equivalence: the 90%
game-bootstrap interval lies within plus or minus 0.5 nats (`study6.irrelevant_equivalence_0.5.equivalent`); and the
goal-object minus irrelevant-object difference on matched take failures (Ft minus WF,
`study6.goal_minus_irrelevant_failure`) is positive (95% interval above zero) for both.

P6.4. Settled successes (S and S2) also move toward success under the aligned line (`study6.settled_successes_S_S2`,
interval above zero) for both models (RQ2's post hoc matched successes: 10.3 nats Qwen, 1.5 Llama). On the
cue-balanced pairs, the share of the failure effect the matched success lacks (`study6.specificity_share_cue_balanced`,
the ratio of the within-pair M2 minus S2 difference to the M2 effect) reads "not failure-specific" (95% interval below
0.5) for at least one model, and "failure-specific" (interval above 0.5) for neither. If the cue-balanced contrast is
not assessable (`study6.cue_balanced_assessable` false: neutral-line AUC of S2 against M2 below 0.70, fewer than 40
pairs, or a surface baseline away from chance), that is a stated outcome, not a failure of the study.

P6.5. The real and assigned strata do not differ materially: the interval of the difference includes zero for both
models (exploratory; an RQ2-style history never made the aligned line special here, so no difference is expected).

P6.6. On the plus lines (both objects named in both prompts), the goal-role part (aligned-plus minus swapped-plus) is
positive for Llama-3.1-8B; for Qwen3-8B its sign is not predicted (the register's two decompositions disagree in sign for
Qwen in ALFWorld).

P6.7. The yes/no readout's goal effect on C items is positive (interval above zero) for both models.

## Study 7: predictive validity

P7.1 (primary a). The greedy generated outcome moves toward success under the aligned line on C items, for both models
(interval above zero, Holm p below 0.05). Expected sizes, in percentage points of C items written as succeeding:
Qwen 3 to 15, Llama 15 to 35 (RQ2: 8.8 and 27.4 on its own population and parser).

P7.2 (primary b). Across C items, the item's log-odds effect correlates positively with its change in greedy generated
outcome (`study7.linkage_spearman_dL_dgreedy`, Holm p below 0.05 and interval above zero), for both models. This is an
internal-consistency test (greedy output and the log-odds read the same next-token distribution); the external checks
are accuracy against the engine (P7.3, P7.4) and the score-generation agreement (P7.7).

P7.3. Decision accuracy of the greedy rule (accept the action if the generation describes it succeeding) over all
scored items falls under the aligned line (`study7.decision_accuracy_aligned_minus_swapped`, interval below zero) for
Llama-3.1-8B; for Qwen3-8B the fall is smaller and may not be determined. (The rise in accepted failing C items is P7.1.)

P7.4. On the C items of the validity subset, the Brier score of the sampled success frequency is worse under the
aligned line than under the swapped line (`study7.brier_failures_aligned_minus_swapped_f`, interval above zero) for
Llama-3.1-8B; not predicted for Qwen3-8B.

P7.5. The sampled shift on C items is smaller than the shift the first-token score implies (ratio below 1), because a
sampled reply that does not begin "Nothing" need not be the action's own success; no value is predicted.

P7.7. The agreement between the sign of the two-candidate score and the greedy generation
(`study7.score_generation_agreement`, per line, all items) meets Pilot A's 0.90 bar for Qwen3-8B and falls short of it
for Llama-3.1-8B (Pilot A: 91% and 65%), under every line.

P7.6 (reasoning condition, expanded tier only, descriptive). With thinking on, Qwen3.8 27B's sampled shift on C items is
smaller than its thinking-off greedy shift; no test.
