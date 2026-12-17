# DS-CL: Final Closed-Loop Paired DepDAG Results (topdown_chain, 180/180 x 4 + Matched Sham)

Every model reported separately (zero pooling). Primary endpoint: `Δ_steps = steps_used(aware) − steps_used(blind)` on **all** paired episodes (including censored episodes at budget `d=2: 14, d=3: 22, d=4: 32`; never conditioned on success). SESOI = `+0.25` steps/ep. Primary model: `qwen3.5-9b` (exploratory selection disclosed in `10_dscl_design.md`). Secondary 3-model family Holm-Bonferroni adjusted.

## 1. Headline Closed-Loop Performance (`pv10`, Separately Calibrated on Prior-Wave `depdag_v1`)

| Model | N | Gate (`B<N`) | None / Orc / Blind / Aware | Win (`N/B/A`) | `Δ_steps A−B` [95% CI] | `p` (`p_holm`) | W/B/T | `N−B` | `A−N` | `S−B` | `S−N` |
|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `qwen3.5-9b` | 180 | PASS | 16.60 / 5.66 / 8.80 / 11.48 | 100%/100%/100% | +2.678 [+2.372, +2.994] | 0.0001 (primary) | 162/6/12 | -0.194 | +2.872 | +5.111 | +5.306 |
| `mistral-7b-v0.3` | 180 | PASS | 16.60 / 5.66 / 9.83 / 9.61 | 100%/100%/100% | -0.222 [-0.489, +0.061] | 0.1234 (0.2468) | 48/79/53 | -0.072 | -0.150 | -0.839 | -0.767 |
| `qwen3-8b` | 180 | PASS | 16.60 / 5.66 / 13.07 / 11.05 | 100%/100%/100% | -2.017 [-2.417, -1.622] | 0.0001 (0.0003) | 29/122/29 | -3.028 | +1.011 | -1.861 | +1.167 |
| `gemma4-31b-it` | 180 | PASS | 16.60 / 5.66 / 7.23 / 7.32 | 100%/100%/100% | +0.089 [-0.061, +0.239] | 0.2578 (0.2578) | 50/45/85 | -0.006 | +0.094 | +0.417 | +0.422 |

## 1b. World-Model Utility-Loss Decomposition (`J = steps_used`)

| Model | Ord. Error (`B−O`) | Blind Benefit (`N−B`) [95% CI] | Goal Cost (`A−B`) | Rem. Benefit (`N−A`) | Oracle Headroom (`N−O`) | Frac. Benefit Lost [95% CI] |
|---|---:|---|---:|---:|---:|---|
| `qwen3.5-9b` | 3.139 | +7.800 [+7.122, +8.495] | +2.678 | +5.122 | 10.939 | +34.3% [+31.2%, +37.3%] |
| `mistral-7b-v0.3` | 4.172 | +6.767 [+6.150, +7.383] | -0.222 | +6.989 | 10.939 | -3.3% [-7.6%, +0.9%] |
| `qwen3-8b` | 7.406 | +3.533 [+3.067, +4.022] | -2.017 | +5.550 | 10.939 | -57.1% [-74.1%, -42.6%] |
| `gemma4-31b-it` | 1.567 | +9.372 [+8.622, +10.172] | +0.089 | +9.283 | 10.939 | +0.9% [-0.7%, +2.5%] |

## 2. Calibration-Free Ranking (`argmax`) & Realized Closed-Loop FPR/TPR

| Model | Blind / Aware `argmax` | `Δ_argmax A−B` [95% CI] | `p_flip` | `argmax N−B` | `argmax S−B` | Realized FPR (`B/A`) | Realized TPR (`B/A`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | 6.31 / 7.12 | +0.811 [+0.628, +0.983] | 0.0001 | +0.011 | +0.628 | 12.8%/4.8% | 66.1%/16.0% |
| `mistral-7b-v0.3` | 7.56 / 7.26 | -0.306 [-0.522, -0.083] | 0.0070 | -0.100 | -0.994 | 7.7%/12.7% | 46.5%/56.7% |
| `qwen3-8b` | 8.17 / 7.68 | -0.489 [-0.739, -0.250] | 0.0005 | -0.594 | -0.994 | 5.7%/9.2% | 12.5%/34.9% |
| `gemma4-31b-it` | 5.66 / 5.66 | +0.000 [+0.000, +0.000] | 1.0000 | +0.000 | +0.000 | 12.0%/11.9% | 100.0%/100.0% |

## 3. Priority 2 — Diagnostic Selective Correction vs Matched Sham (Closed-Loop, `z = L − tau_cond_fpr10`)
*(Diagnostic only, not deployable: inspects ground-truth `is_feasible` and counterfactual `L_blind`. `corr_both` is an oracle envelope and can exceed 100% recovery.)*

| Model | Blind | Aware | `corr_infl` (rec%, rate) | `corr_supp` (rec%, rate) | `corr_both` (rec%, rate) | `sham_rand` (rec%, rate) | `sham_signflip` (rec%, rate) | `sham_anti` |
|---|---:|---:|---|---|---|---|---|---|
| `qwen3.5-9b` | 8.80 | 11.48 | 11.49 (-0%, 1.7%) | 7.86 (135%, 20.2%) | 7.52 (148%, 22.5%) | 9.96 (57%, 22.1%) | 10.61 (32%, 22.1%) | 11.87 |
| `mistral-7b-v0.3` | 9.83 | 9.61 | 8.70 (—, 6.1%) | 9.12 (—, 2.0%) | 8.01 (—, 9.3%) | 9.65 (—, 9.7%) | 9.66 (—, 10.0%) | 10.86 |
| `qwen3-8b` | 13.07 | 11.05 | 10.55 (—, 3.8%) | 10.34 (—, 2.2%) | 9.67 (—, 6.2%) | 11.12 (—, 6.2%) | 11.03 (—, 6.7%) | 13.97 |
| `gemma4-31b-it` | 7.23 | 7.32 | 6.79 (588%, 2.5%) | 7.32 (0%, 0.0%) | 6.79 (588%, 2.5%) | — | — | — |

## 4. Episode-Level Secondary Outcomes (`none` / `blind` / `aware`)

| Model | Fails/ep (`N/B/A`) | `Δ_fails A−B` | Premature goal/ep (`N/B/A`) | Useful rej/ep (`B/A`) | All-rej FB/ep (`B/A`) | Unnecessary/ep (`B/A`) | Censored (`N/B/A`) |
|---|---|---|---|---|---|---|---|
| `qwen3.5-9b` | 10.94/3.14/5.82 | +2.678 [+2.372, +2.994] | 4.66/1.85/3.13 | 3.74/15.68 | 1.69/6.14 | 0.00/0.00 | 0/0/0 |
| `mistral-7b-v0.3` | 10.94/4.17/3.95 | -0.222 [-0.489, +0.061] | 4.66/2.48/2.45 | 6.94/5.42 | 3.13/2.27 | 0.00/0.00 | 0/0/0 |
| `qwen3-8b` | 10.94/7.41/5.39 | -2.017 [-2.417, -1.622] | 4.66/3.41/2.48 | 17.04/9.07 | 7.51/4.28 | 0.00/0.00 | 0/0/0 |
| `gemma4-31b-it` | 10.94/1.57/1.66 | +0.089 [-0.061, +0.239] | 4.66/0.36/0.12 | 0.00/0.00 | 0.00/0.00 | 0.00/0.00 | 0/0/0 |

## 5. Depth × Observation-Mode Breakdown (`Δ_steps = aware − blind`, `pv10`)

| Model | `expl d=2` | `expl d=3` | `expl d=4` | `hist d=2` | `hist d=3` | `hist d=4` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | +1.93 | +2.60 | +3.67 | +2.00 | +2.17 | +3.70 |
| `mistral-7b-v0.3` | -0.13 | -0.80 | +0.90 | -0.33 | -0.70 | -0.27 |
| `qwen3-8b` | -0.67 | -2.17 | -2.87 | -0.63 | -2.90 | -2.87 |
| `gemma4-31b-it` | -0.07 | -0.27 | +0.20 | +0.27 | +0.00 | +0.40 |
