# DS-PA withlist_fresh — Final 4-Model Confirmatory Results

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 140/3211/6325 | 0.811→0.758 (-0.053) | -0.045 | 56.2%→43.6% | 11.3%/10.3% | 7.3%/15.7% |
| `qwen3.5-9b` | 140/3211/6325 | 0.859→0.809 (-0.050) | -0.114 | 79.8%→63.0% | 12.7%/10.7% | 13.2%/24.7% |
| `qwen3-8b` | 140/3211/6325 | 0.865→0.783 (-0.083) | -0.054 | 65.1%→31.9% | 10.7%/10.1% | 14.3%/20.9% |
| `gemma4-31b-it` | 140/3211/6325 | 0.944→0.941 (-0.004) | -0.009 | 92.7%→93.7% | 12.4%/12.8% | 4.2%/3.5% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 5.18/2.08 | 4.22 | +0.257 [+0.093, +0.443] | 0.0055 | 326 (66/30) | +0.279 | +0.229 | +0.014 | +0.171 |
| `qwen3.5-9b` | 5.18/2.08 | 3.49 | +0.629 [+0.336, +0.957] | 0.0001 | 477 (129/41) | +0.271 | +0.507 | +0.157 | +0.007 |
| `qwen3-8b` | 5.18/2.08 | 3.72 | +0.607 [+0.371, +0.857] | 0.0001 | 378 (102/17) | +0.579 | +0.336 | +0.300 | -0.036 |
| `gemma4-31b-it` | 5.18/2.08 | 2.76 | -0.021 [-0.121, +0.064] | 0.7752 | 77 (13/16) | -0.043 | +0.057 | +0.029 | -0.007 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=0.0055 → p_holm=0.0055, `qwen3.5-9b` p_raw=0.0001 → p_holm=0.0002
