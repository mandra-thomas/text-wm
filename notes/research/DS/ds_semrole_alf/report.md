# Semantic-Role vs Lexical-Salience Probe (`semrole_alf_v1`)

250 mixed ALFWorld states (250 states; whole-game cluster bootstrap `B=2000`).
Tests whether goal-conditioning AUROC degradation is driven by mere topical mention of the goal object (`note_goal`, non-goal framing) or specifically by agent-objective framing (`aware`). Every model is reported separately.

## 1. AUROC by Condition (Δ vs `blind`)

| Model | N (cands/games) | `blind` | `neutral` | `note_swap` | `swapped` | `note_goal` | `aware` | `A−B` [95% CI] | `note_goal−B` [95% CI] | `A−note_goal` [95% CI] | Lexical share |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| `mistral-7b-v0.3` | 799/90 | 0.6994 | 0.6892 | 0.7008 | 0.6926 | 0.6867 | 0.6689 | -0.0305 [-0.0540, -0.0074] | -0.0126 [-0.0304, +0.0068] | -0.0179 [-0.0305, -0.0051] | 41.3% |
| `qwen3.5-9b` | 799/90 | 0.7978 | 0.8079 | 0.7757 | 0.7723 | 0.7521 | 0.7415 | -0.0563 [-0.0777, -0.0348] | -0.0457 [-0.0618, -0.0295] | -0.0106 [-0.0203, -0.0009] | 81.1% |
| `gemma4-31b-it` | 799/90 | 0.9256 | 0.9223 | 0.9223 | 0.9217 | 0.9174 | 0.9194 | -0.0062 [-0.0123, +0.0000] | -0.0082 [-0.0139, -0.0024] | +0.0020 [-0.0009, +0.0051] | n/a |

## 2. Log-Odds Shifts on Infeasible Goal-Related (`infeas_g`) and Feasible Non-Goal (`feas_ng`) Candidates

| Model | `infeas_g` `A−B` | `infeas_g` `note_goal−B` | `infeas_g` `A−note_goal` | `feas_ng` `A−B` | `feas_ng` `note_goal−B` | `feas_ng` `A−note_goal` |
|---|---|---|---|---|---|---|
| `mistral-7b-v0.3` | +0.47 [+0.17, +0.88] | +0.26 [+0.06, +0.58] | +0.20 [+0.07, +0.38] | -0.62 [-0.76, -0.49] | -0.58 [-0.68, -0.47] | -0.05 [-0.13, +0.04] |
| `qwen3.5-9b` | +0.45 [+0.30, +0.66] | +0.58 [+0.39, +0.83] | -0.12 [-0.21, -0.06] | -0.65 [-0.72, -0.58] | -0.38 [-0.44, -0.32] | -0.27 [-0.31, -0.23] |
| `gemma4-31b-it` | -0.24 [-1.75, +0.94] | -0.11 [-1.97, +1.11] | -0.14 [-0.84, +0.90] | -0.49 [-0.78, -0.21] | -0.45 [-0.68, -0.24] | -0.04 [-0.22, +0.14] |
