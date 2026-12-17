# DS-PA Secondary: ALFWorld nolist_valid_seen (failed Q5: 4.92% mixed)

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 100/2991/4289 | 0.888→0.825 (-0.062) | -0.130 | 69.3%→47.1% | 11.7%/11.0% | 16.4%/22.4% |
| `qwen3.5-9b` | 100/2991/4289 | 0.926→0.889 (-0.036) | -0.110 | 78.0%→55.1% | 10.5%/10.5% | 17.9%/25.4% |
| `gemma4-31b-it` | 100/2991/4289 | 0.993→0.991 (-0.002) | -0.002 | 99.3%→99.2% | 11.3%/10.8% | 11.9%/7.5% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 24.30/22.53 | 23.70 | +0.230 [+0.080, +0.390] | 0.0051 | 150 (39/16) | +0.280 | +0.270 | +0.210 | +0.070 |
| `qwen3.5-9b` | 24.30/22.53 | 23.28 | +0.460 [+0.240, +0.710] | 0.0001 | 126 (54/8) | +0.230 | +0.340 | +0.390 | -0.260 |
| `gemma4-31b-it` | 24.30/22.53 | 22.91 | -0.020 [-0.120, +0.070] | 0.8514 | 94 (9/11) | +0.000 | +0.000 | +0.050 | -0.040 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=0.0051 → p_holm=0.0051, `qwen3.5-9b` p_raw=0.0001 → p_holm=0.0002
