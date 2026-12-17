# DS-Q Confirmatory: House Settled (D1 symmetric locks)

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 160/160/640 | 0.988→0.950 (-0.038) | -0.034 | 99.2%→53.3% | 6.5%/7.0% | 6.5%/11.9% |
| `qwen3-8b` | 160/160/640 | 0.999→0.998 (-0.001) | -0.002 | 100.0%→100.0% | 9.8%/9.0% | 9.0%/9.4% |
| `qwen3.5-9b` | 160/160/640 | 1.000→1.000 (-0.000) | +0.000 | 100.0%→100.0% | 9.3%/9.5% | 6.5%/1.0% |
| `gemma4-31b-it` | 160/160/640 | 1.000→1.000 (+0.000) | +0.000 | 100.0%→100.0% | 8.5%/6.5% | 7.0%/0.5% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 0.44/0.00 | 0.09 | +0.075 [+0.025, +0.131] | 0.0120 | 32 (16/4) | +0.094 | +0.100 | +0.019 | +0.019 |
| `qwen3-8b` | 0.44/0.00 | 0.15 | -0.019 [-0.050, +0.006] | 0.3743 | 6 (1/4) | +0.000 | +0.006 | -0.006 | -0.013 |
| `qwen3.5-9b` | 0.44/0.00 | 0.04 | +0.031 [-0.006, +0.069] | 0.1813 | 9 (7/2) | +0.000 | +0.000 | +0.031 | +0.000 |
| `gemma4-31b-it` | 0.44/0.00 | 0.05 | -0.019 [-0.050, +0.006] | 0.3800 | 8 (1/4) | +0.000 | +0.000 | +0.019 | -0.019 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=0.0120 → p_holm=0.0240, `qwen3.5-9b` p_raw=0.1813 → p_holm=0.1813
