# DepDAG outcome format (B1 resume), qwen3.5-9b

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `qwen3.5-9b` | 150/1031/5155 | 0.871→0.823 (-0.048) | -0.043 | 77.3%→59.8% | 9.1%/9.5% | 15.2%/2.7% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | 3.98/0.00 | 1.17 | +0.433 [+0.273, +0.593] | 0.0001 | 303 (119/54) | +0.507 | +0.353 | +0.873 | +0.247 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `qwen3.5-9b` p_raw=0.0001 → p_holm=0.0001
