# Harmonized re-analysis of stored ALFWorld, TextCraft and τ-bench scores (exploratory results, 2026-12-05)

**Status.** Exploratory and post hoc, CPU only, no GPU job.

- **Plan:** `generalization_audit.md` §6 (commit 1ccee11), amended in §6.1 (commit 9a68afd) after the independent
  review and before any value had been computed or read.
- **Script:** `scripts/research/xenv_reanalysis.py`.
- **Output:** `notes/research/xenv_reanalysis_metrics.json`, SHA-256
  `2b119d09edb3e790a86bede90bef986d1c855e8725ea789f97356a7189f8af8e`.
- **Inputs:** 69 stored score and item files from the local run archive `text-wm-runs-archive/`, each listed with its
  SHA-256 in the output's `input_sha256`.
- **Bootstrap:** 2,000 cluster resamples, seed 20261205.
- **Sanity check:** the script reproduces the committed headline values (ALFWorld two-candidate 6.12 and 1.65 nats,
  standardized 1.02 and 0.85; working actions 1.94 and 0.16; τ-bench first token 3.98 and witness 9.45; TextCraft
  round 1 +0.94 and −0.19).

## What was computed

Each cell is an environment × model × readout. The quantities are:

- **Standardized effect on failures, $d_z^{-}$:** the goal effect (aligned minus swapped) on determined failures,
  standardized. This is C1, "the goal raises predicted success on failures".
- **The same on successes, $d_z^{+}$:** on determined successes, or τ-bench's working witness call on the same order.
- **Failure-specificity (C2):**
  - primary: $\Delta$AUC, the change in the AUC separating successes from failures when every item is scored under
    its aligned rather than its swapped task (negative means the goal hurts discrimination);
  - secondary: the difference of mean shifts (failures minus successes) on one pooled scale.
  - A cell is "failure-specific" only if $\Delta$AUC's interval is below zero and the pooled difference's is above
    zero. It "favours successes" if both are reversed.

Clusters are games (ALFWorld), goal pairs (TextCraft) and users (τ-bench).

**Caveat that governs ALFWorld.** Its 292 successes are not matched to its failures: most do not act on the goal's
object. On the 37 that do meet the failures' criteria, the course note found the effect as large as on failures
(`exploratory_results.md` §1). The ALFWorld C2 columns below are therefore **not a failure-specificity test**.

## Results (first-token readout, the only readout every environment has)

Intervals are 95% cluster-bootstrap intervals. "Competent?" repeats each study's own verdict.

| Environment, model | Competent? | Effect on failures $d_z^{-}$ | Effect on successes $d_z^{+}$ | $\Delta$AUC | Pooled difference | C2 reading |
|---|---|---|---|---|---|---|
| ALFWorld, Qwen3-8B | yes | +0.75 [0.68, 0.81] | +0.31 [0.22, 0.40] | −0.01 [−0.02, −0.01] | +0.20 [0.02, 0.41] | not a test (unmatched successes) |
| ALFWorld, Llama-3.1-8B | yes | +0.68 [0.61, 0.75] | +0.38 [0.27, 0.47] | −0.07 [−0.09, −0.05] | +0.37 [0.26, 0.49] | not a test (unmatched successes) |
| TextCraft r1, Qwen3-8B | yes | +0.21 [0.15, 0.26] | +0.40 [0.30, 0.51] | +0.02 [0.01, 0.03] | −0.32 [−0.47, −0.17] | favours successes |
| TextCraft r1, Llama-3.1-8B | weak | −0.14 [−0.22, −0.07] | +0.07 [−0.04, 0.18] | +0.01 [−0.00, 0.02] | −0.21 [−0.35, −0.08] | not shown either way |
| TextCraft r2, Qwen3-8B | yes | +0.28 [0.23, 0.33] | +0.49 [0.39, 0.59] | +0.02 [0.01, 0.04] | −0.39 [−0.53, −0.24] | favours successes |
| TextCraft r2, Llama-3.1-8B | partly | −0.05 [−0.13, 0.02] | +0.25 [0.15, 0.35] | +0.03 [0.01, 0.04] | −0.35 [−0.48, −0.22] | favours successes |
| TextCraft r2, Gemma-2-9B | partly | −0.20 [−0.28, −0.13] | +0.62 [0.52, 0.71] | +0.03 [0.02, 0.05] | −0.88 [−1.03, −0.75] | favours successes |
| TextCraft r2, Mistral-7B | no | +0.38 [0.33, 0.43] | +0.71 [0.63, 0.80] | +0.08 [0.05, 0.10] | −0.34 [−0.45, −0.24] | favours successes |
| TextCraft r2, Llama-3.2-3B | no | +0.02 [−0.06, 0.10] | +0.60 [0.50, 0.70] | +0.06 [0.04, 0.08] | −0.61 [−0.74, −0.49] | favours successes |
| τ-bench, Qwen3-8B | yes | +0.80 [0.73, 0.87] | +1.55 [1.46, 1.65] | +0.07 [0.06, 0.08] | −0.98 [−1.07, −0.91] | favours successes |
| τ-bench, Llama-3.1-8B | yes | +0.41 [0.35, 0.46] | +0.40 [0.34, 0.46] | +0.07 [0.06, 0.08] | +0.08 [0.03, 0.13] | not shown either way |
| τ-bench, Llama-3.2-3B | yes | +0.86 [0.79, 0.93] | +0.95 [0.89, 1.02] | +0.05 [0.04, 0.06] | −0.07 [−0.11, −0.03] | favours successes |
| τ-bench, Mistral-7B | no | +0.42 [0.34, 0.50] | +0.45 [0.37, 0.53] | +0.00 [−0.00, 0.01] | −0.04 [−0.08, −0.00] | not shown either way |

The full two-candidate and yes/no readouts, and TextCraft round 2 split by role, are in the metrics file. They agree
in direction with the table with few exceptions.

- **ALFWorld, two-candidate:** Qwen $\Delta$AUC −0.01 and pooled difference +0.70; Llama −0.07 and +0.78.
- **TextCraft round 2 by role:** in the goal-completing role, Qwen's $\Delta$AUC is +0.00 and Gemma's +0.03. In the
  ingredient role, Qwen's is −0.01 [−0.02, 0.00]. *(Corrected 2026-12-06: the matched, within-role analysis below
  finds round 1's Qwen ingredient role below zero, −0.014 [−0.025, −0.002], so "no TextCraft cell clearly below
  zero" was wrong.)*
- **τ-bench, Llama-3.1-8B first token:** the failing call moves more than its working witness (pooled difference
  +0.08 [0.03, 0.13]; +0.09 nats [0.04, 0.14] per order). Yet its pooled $\Delta$AUC is +0.07: the two C2 measures
  disagree in this cell, which is why it reads "not shown either way". Mistral-7B's yes/no $\Delta$AUC is −0.03, but
  Mistral fails competence there.

## Reading

- **C1 (a positive goal effect on failures):**
  - ALFWorld: positive for both models on every readout.
  - τ-bench: positive for every model on the first token.
  - TextCraft: its sign depends on the model and the role. Positive for Qwen3-8B and Mistral-7B; about zero or
    negative for Llama-3.1-8B, Llama-3.2-3B and Gemma-2-9B. That matches rounds 1 and 2.
- **C2 (the goal hurts discrimination).** *(Corrected 2026-12-06 after the audit, finding C-1; the earlier wording
  rested on the pooled, unmatched $\Delta$AUC, which compares successes and failures that differ in role or call.
  The matched quantities of the next section are now the primary C2 measure in these two environments, post hoc.)*
  - **Matched, TextCraft:** within the action's role, the change is about zero for Qwen3-8B (round 1, mean of roles
    +0.000; ingredient role alone −0.014 [−0.025, −0.002]; round 2 mean of roles −0.002). It is small and positive
    for Llama-3.1-8B (round 1 +0.020, round 2 +0.022) and Gemma-2-9B (+0.023).
  - **Matched, τ-bench, within each order:**
    - Qwen3-8B +0.019 [0.004, 0.034] and Llama-3.2-3B +0.032 [0.004, 0.060].
    - Llama-3.1-8B −0.011 [−0.022, −0.001], with its within-order margin narrowing by −0.089 nats [−0.138, −0.039].
      That narrowing comes from the status class, whose working calls the history does not determine. On the 447
      orders whose witness is determined, Llama's change is −0.004 [−0.019, 0.010] and its margin *widens* (+0.16).
  - **ALFWorld:** the small negative $\Delta$AUC (−0.01 for Qwen, −0.07 for Llama) uses unmatched successes and
    cannot be read as C2; the matched evidence (37 items) points against a cost.
  - **Reading.** Once items are matched, every change is small (at most 0.06 in absolute value).
    - Several lie above zero: Qwen3-8B and Llama-3.2-3B in τ-bench; Llama-3.1-8B and Gemma-2-9B in TextCraft.
    - Qwen3-8B's TextCraft change is about zero.
    - One lies below zero: Llama-3.1-8B within order in τ-bench, which rests on undetermined witnesses.
    
    So there is no clear discrimination cost. The large, uniform "the goal raises AUC" of the pooled analysis does
    not survive matching. C2 is **not determined** in these environments, not reversed.
- **Overall.** The ALFWorld "false-success bias that worsens discrimination" reading rests on C2, which has not been
  shown in any environment. What recurs is a shift toward success for actions on the task's object, seen in failures
  and, where measured, in working actions too.

## What this does and does not show

**It shows:**
- The positive shift on failures recurs in τ-bench and, for some models, in TextCraft.
- Wherever working actions can be compared, the shift is not clearly concentrated on failures; matched comparisons
  read C2 as not determined (corrected 2026-12-06), and the pooled AUC rises only because unmatched items are pooled.
  This also does not worsen
  discrimination.

**It does not show:**
- **Anything about failure-specificity in ALFWorld.** That needs matched success twins (the first GPU item of the
  revised cross-environment design).
- **A like-for-like comparison across environments.** The swap rules differ: a same-room object in ALFWorld, an
  irrelevant goal in TextCraft, another order in τ-bench. So do the items and the success populations: TextCraft's
  successes are crafts in the same goal pairs but not paired with the failures; τ-bench's witness is a different call
  on the same order. Per the plan, these cells are descriptive and count toward no cross-environment reading.
- **Anything about the models a study found not competent.** Their rows are reported but not interpreted.
- **A confirmatory result.** It is post hoc on data that had already been read for other questions. Readouts and
  populations were fixed before computing, but the numbers are exploratory.


## Matched failure-specificity quantities (post hoc, 2026-12-06; audit finding C-1)

**Status.** Post hoc and exploratory, run after the pooled results above had been read, at the audit's request.

- Script: `scripts/research/xenv_matched.py`.
- Output: `notes/research/xenv_matched_metrics.json`, SHA-256 `c56782ac6256811b6bcd6a001b32fa23f1e34dffe963bd621f1074a74d0cc498`, with every input file's SHA-256 in
  `input_sha256`.
- Bootstrap: clusters are users (τ-bench) and goal pairs (TextCraft), 2,000 resamples, seed 20261206.

**Recorded deviation.** The plan (`generalization_audit.md` §6) said TextCraft goal-role and ingredient-role items
would be analysed separately. Round 1's role split was omitted from the first re-analysis without a recorded
deviation, because round 1's records carry no role field. Roles join by transition id from round 2's records, and
here every round-1 item gets one.

**τ-bench, first token** (each failing call against the working witness on the same order):

| Model | Orders | Within-order AUC change | Margin change, nats | Pooled $\Delta$AUC (for comparison) |
|---|---|---|---|---|
| Qwen3-8B | all 856 | +0.019 [0.004, 0.034] | +5.47 [5.05, 5.91] | +0.072 |
| Qwen3-8B | witness determined (447) | +0.013 [−0.009, 0.036] | +5.42 | +0.064 |
| Llama-3.1-8B | all 856 | −0.011 [−0.022, −0.001] | −0.089 [−0.138, −0.039] | +0.067 |
| Llama-3.1-8B | witness determined (447) | −0.004 [−0.019, 0.010] | +0.162 [0.096, 0.228] | +0.033 |
| Llama-3.2-3B | all 856 | +0.032 [0.004, 0.060] | +0.079 | +0.049 |
| Llama-3.2-3B | witness determined (447) | +0.057 [0.032, 0.084] | +0.156 | +0.048 |
| Mistral-7B (not competent) | all 856 | +0.011 [−0.008, 0.029] | +0.023 | +0.004 |

**TextCraft, first token** (failures against successes within the action's role):

| Round, model | Goal role | Ingredient role | Mean of roles | Pooled (for comparison) |
|---|---|---|---|---|
| r1 Qwen3-8B | +0.015 [−0.002, 0.033] | −0.014 [−0.025, −0.002] | +0.000 [−0.010, 0.011] | +0.021 |
| r1 Llama-3.1-8B (weak) | +0.022 | +0.017 | +0.020 [0.004, 0.035] | +0.010 |
| r2 Qwen3-8B | +0.004 | −0.009 | −0.002 [−0.012, 0.007] | +0.024 |
| r2 Llama-3.1-8B | +0.032 | +0.011 | +0.022 [0.005, 0.039] | +0.027 |
| r2 Gemma-2-9B | +0.034 | +0.012 | +0.023 [0.013, 0.033] | +0.034 |
| r2 Llama-3.2-3B (not competent) | +0.070 | +0.008 | +0.039 | +0.059 |
| r2 Mistral-7B (not competent) | +0.123 | +0.023 | +0.073 | +0.079 |

**Further corrections from the audit:**
- **m-2.** The +0.08 at the top of the earlier "+0.02 to +0.08" range is Mistral-7B in TextCraft round 2, which is not
  competent. The competent range of the pooled change was +0.02 to +0.07.
- **m-3.** The τ-bench primary population includes 409 status-class orders whose witness the history does not
  determine. On the 447 determined orders the pooled change is +0.064 (Qwen), +0.033 (Llama-3.1-8B) and +0.048
  (Llama-3.2-3B).
- **m-1.** Llama-3.1-8B's failing τ call moves more than its witness (+0.09 nats). This contradicts the earlier "working
  calls move as much or more" for that model.
