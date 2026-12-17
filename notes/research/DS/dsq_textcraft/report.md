# DS-Q Confirmatory: TextCraft (EMPTY_START)

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 50/340/340 | 0.740→0.752 (+0.012) | — | 16.7%→6.7% | 10.5%/7.4% | 12.5%/9.0% |
| `qwen3-8b` | 50/340/340 | 0.892→0.891 (-0.000) | — | 60.0%→46.7% | 8.4%/9.5% | 9.0%/9.0% |
| `qwen3.5-9b` | 50/340/340 | 0.973→0.978 (+0.005) | — | 90.0%→86.7% | 12.1%/10.5% | 13.2%/10.4% |
| `gemma4-31b-it` | 50/340/340 | 0.987→0.990 (+0.003) | — | 96.7%→96.7% | 10.0%/9.5% | 11.1%/9.7% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 3.80/3.80 | 3.80 | +0.000 [+0.000, +0.000] | 1.0000 | 0 (0/0) | +0.000 | +0.000 | +0.000 | +0.000 |
| `qwen3-8b` | 3.80/3.80 | 3.80 | +0.000 [+0.000, +0.000] | 1.0000 | 0 (0/0) | +0.000 | +0.000 | +0.000 | +0.000 |
| `qwen3.5-9b` | 3.80/3.80 | 3.80 | +0.000 [+0.000, +0.000] | 1.0000 | 0 (0/0) | +0.000 | +0.000 | +0.000 | +0.000 |
| `gemma4-31b-it` | 3.80/3.80 | 3.80 | +0.000 [+0.000, +0.000] | 1.0000 | 0 (0/0) | +0.000 | +0.000 | +0.000 | +0.000 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=1.0000 → p_holm=1.0000, `qwen3.5-9b` p_raw=1.0000 → p_holm=1.0000
