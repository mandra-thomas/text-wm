# DS-PA `withlist_fresh` Real ALFWorld Matched-State Counterfactual Replay (`CF1` & `CF5`)

Executed on the real ALFWorld CPU server with full history prefix replay (`100.0% replay_ok=True`). Partial coverage reflects clean wall-time checkpoints (`exit 3`).

## 1. One-Step Counterfactual Execution (`CF1`)

| Model | `n` (`replay_ok`) | `works1` H/B (net) | `progress1` H/B (net) | `won1` H/B |
|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 272/272 | 51/27 (+24) | 21/13 (+8) | 0/2 |
| `qwen3.5-9b` | 251/251 | 62/28 (+34) | 23/14 (+9) | 2/0 |

## 2. Short-Horizon `H=5` Continuation (`CF5`, single divergence + unverified greedy continuation)

| Model | `n` (`replay_ok`) | `works1` H/B | `fails_total` (`B→A`) | `Δ_fails` [95% CI] | `prog_total` (`B→A`, Δ) | `won_H` H/B |
|---|---:|---:|---:|---|---:|---:|
| `mistral-7b-v0.3` | 147/147 | 21/14 | 1.116→1.258 | +0.143 [-0.116, +0.408] | 61→42 (-19) | 6/2 |
| `qwen3.5-9b` | 143/143 | 29/16 | 1.056→1.119 | +0.063 [-0.224, +0.350] | 68→57 (-11) | 5/3 |
