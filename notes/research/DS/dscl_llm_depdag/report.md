# DS-CL-LLM: Frozen LLM Self-Proposer Closed-Loop DepDAG (qwen3.5-9b, N=120, zero oracle)

Every model reported separately (zero pooling). Primary endpoint: `Δ_steps = steps_used(aware) − steps_used(blind)` on **all** paired episodes (including censored episodes at budget `d=2: 14, d=3: 22, d=4: 32`; never conditioned on success). SESOI = `+0.25` steps/ep. Primary model: `qwen3.5-9b` (exploratory selection disclosed in `10_dscl_design.md`). Secondary 3-model family Holm-Bonferroni adjusted.

## 1. Headline Closed-Loop Performance (`pv10`, Separately Calibrated on Prior-Wave `depdag_v1`)

| Model | N | Gate (`B<N`) | None / Orc / Blind / Aware | Win (`N/B/A`) | `Δ_steps A−B` [95% CI] | `p` (`p_holm`) | W/B/T | `N−B` | `A−N` | `S−B` | `S−N` |
|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `qwen3.5-9b` | 120 | **FAIL — not assessable** | 13.28 / 11.19 / 13.36 / 13.22 | 80%/88%/83% | -0.133 [-1.133, +0.859] | 0.8124 (primary) | 41/46/33 | -0.625 | +0.492 | -0.075 | +0.550 |

## 1b. World-Model Utility-Loss Decomposition (`J = steps_used`)

| Model | Ord. Error (`B−O`) | Blind Benefit (`N−B`) [95% CI] | Goal Cost (`A−B`) | Rem. Benefit (`N−A`) | Oracle Headroom (`N−O`) | Frac. Benefit Lost [95% CI] |
|---|---:|---|---:|---:|---:|---|
| `qwen3.5-9b` | 2.167 | -0.075 [-1.058, +0.908] | -0.133 | +0.058 | 2.092 | n/a (unstable denom) |

## 2. Calibration-Free Ranking (`argmax`) & Realized Closed-Loop FPR/TPR

| Model | Blind / Aware `argmax` | `Δ_argmax A−B` [95% CI] | `p_flip` | `argmax N−B` | `argmax S−B` | Realized FPR (`B/A`) | Realized TPR (`B/A`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | 12.80 / 12.70 | -0.100 [-1.217, +0.942] | 0.8729 | +0.367 | +0.742 | 15.4%/9.5% | 74.3%/43.2% |

## 3. Priority 2 — Diagnostic Selective Correction vs Matched Sham (Closed-Loop, `z = L − tau_cond_fpr10`)
*(Diagnostic only, not deployable: inspects ground-truth `is_feasible` and counterfactual `L_blind`. `corr_both` is an oracle envelope and can exceed 100% recovery.)*

| Model | Blind | Aware | `corr_infl` (rec%, rate) | `corr_supp` (rec%, rate) | `corr_both` (rec%, rate) | `sham_rand` (rec%, rate) | `sham_signflip` (rec%, rate) | `sham_anti` |
|---|---:|---:|---|---|---|---|---|---|
| `qwen3.5-9b` | 13.36 | 13.22 | 13.27 (—, 1.1%) | 12.88 (—, 19.7%) | 12.78 (—, 21.8%) | — | — | — |

## 4. Episode-Level Secondary Outcomes (`none` / `blind` / `aware`)

| Model | Fails/ep (`N/B/A`) | `Δ_fails A−B` | Premature goal/ep (`N/B/A`) | Useful rej/ep (`B/A`) | All-rej FB/ep (`B/A`) | Unnecessary/ep (`B/A`) | Censored (`N/B/A`) |
|---|---|---|---|---|---|---|---|
| `qwen3.5-9b` | 4.77/2.60/3.56 | +0.958 [+0.242, +1.734] | 0.62/0.72/0.78 | 1.76/3.68 | 1.32/3.73 | 5.49/4.50 | 24/15/20 |

## 5. Depth × Observation-Mode Breakdown (`Δ_steps = aware − blind`, `pv10`)

| Model | `expl d=2` | `expl d=3` | `expl d=4` | `hist d=2` | `hist d=3` | `hist d=4` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | +0.10 | +1.00 | -1.20 | -1.05 | +1.10 | -0.75 |
