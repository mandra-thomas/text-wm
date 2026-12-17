# DS-PA Primary: ALFWorld withlist_fresh (60 dev / 140 conf, uniform replay + alf_oracle)

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 140/3211/6325 | 0.811→0.758 (-0.053) | -0.045 | 56.2%→43.6% | 11.3%/10.3% | 7.3%/15.7% |
| `qwen3.5-9b` | 140/3211/6325 | 0.859→0.809 (-0.050) | -0.114 | 79.8%→63.0% | 12.7%/10.7% | 13.2%/24.7% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 5.18/2.08 | 4.22 | +0.257 [+0.093, +0.443] | 0.0055 | 326 (66/30) | +0.279 | +0.229 | +0.014 | +0.171 |
| `qwen3.5-9b` | 5.18/2.08 | 3.49 | +0.629 [+0.336, +0.957] | 0.0001 | 477 (129/41) | +0.271 | +0.507 | +0.157 | +0.007 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=0.0055 → p_holm=0.0055, `qwen3.5-9b` p_raw=0.0001 → p_holm=0.0002
