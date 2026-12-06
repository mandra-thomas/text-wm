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
  ingredient role, Qwen's is −0.01 [−0.02, 0.00]. No TextCraft cell has $\Delta$AUC clearly below zero.
- **τ-bench, Llama-3.1-8B first token:** the one place where failures move slightly more than working calls (pooled
  +0.08 [0.03, 0.13]). Yet its $\Delta$AUC is +0.07: the two C2 measures disagree in this
  cell, which is why it reads "not shown either way". Mistral-7B's yes/no $\Delta$AUC is −0.03, but Mistral fails competence there.

## Reading

- **C1 (a positive goal effect on failures):**
  - ALFWorld: positive for both models on every readout.
  - τ-bench: positive for every model on the first token.
  - TextCraft: its sign depends on the model and the role. Positive for Qwen3-8B and Mistral-7B; about zero or
    negative for Llama-3.1-8B, Llama-3.2-3B and Gemma-2-9B. That matches rounds 1 and 2.
- **C2 (the goal hurts discrimination):**
  - Not supported anywhere a comparison of successes is available.
  - In TextCraft and τ-bench the goal raises predicted success on working actions at least as much as on failing ones,
    and the AUC under the aligned task is **higher**, not lower: $\Delta$AUC from +0.02 to +0.08 in every competent
    cell.
  - In ALFWorld the small negative $\Delta$AUC (−0.01 for Qwen, −0.07 for Llama) uses unmatched successes and cannot
    be read as C2; the matched evidence (37 items) points against it.
- **Overall.** The ALFWorld "false-success bias that worsens discrimination" reading rests on C2, which has not been
  shown in any environment. What recurs is a shift toward success for actions on the task's object, in failures and
  successes alike (a task-consistency shift). In TextCraft that shift even helps discrimination, because the goal's
  working crafts move most.

## What this does and does not show

**It shows:**
- The positive shift on failures recurs in τ-bench and, for some models, in TextCraft.
- Wherever working actions can be compared, the shift is not concentrated on failures and does not worsen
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
