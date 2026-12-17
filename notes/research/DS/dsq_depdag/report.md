# DS-Q Confirmatory: DepDAG (100% mixed, d=2..4)

Per-model results (zero pooling). All contrasts reference the `blind` prompt. Calibration fitted strictly on `dev`/`qual` games only. Primary endpoint: `Δ_fail_pv10` (SESOI = `+0.15` failing executions/episode, whole-game bootstrap `B=2000`, sign-flip `B=10000`).

## 1. Discrimination & Calibration-Matched Retention (Confirmatory)

| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |
|---|---:|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 150/1031/5155 | 0.680→0.714 (+0.034) | +0.035 | 42.1%→33.1% | 11.5%/7.0% | 7.2%/26.7% |
| `qwen3-8b` | 150/1031/5155 | 0.722→0.743 (+0.021) | +0.032 | 56.9%→66.6% | 11.2%/11.3% | 6.5%/5.1% |
| `qwen3.5-9b` | 150/1031/5155 | 0.922→0.858 (-0.065) | -0.072 | 82.1%→59.1% | 10.0%/11.1% | 20.6%/5.1% |
| `gemma4-31b-it` | 150/1031/5155 | 1.000→1.000 (-0.000) | -0.000 | 100.0%→100.0% | 12.9%/12.1% | 7.0%/1.1% |

## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)

| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 3.98/0.00 | 2.29 | +0.080 [-0.140, +0.300] | 0.5230 | 439 (127/115) | -0.287 | +0.100 | +0.333 | +0.013 |
| `qwen3-8b` | 3.98/0.00 | 1.71 | -0.347 [-0.533, -0.153] | 0.0005 | 331 (71/123) | -0.680 | -0.267 | +0.220 | -0.407 |
| `qwen3.5-9b` | 3.98/0.00 | 1.07 | +0.507 [+0.333, +0.680] | 0.0001 | 386 (129/53) | +0.700 | +0.567 | +0.913 | -0.053 |
| `gemma4-31b-it` | 3.98/0.00 | 0.81 | -0.140 [-0.247, -0.040] | 0.0123 | 51 (13/34) | +0.000 | +0.000 | +0.040 | -0.047 |

**Holm-adjusted primary family (`Δ_fail_pv10`):** `mistral-7b-v0.3` p_raw=0.5230 → p_holm=0.5230, `qwen3.5-9b` p_raw=0.0001 → p_holm=0.0002
