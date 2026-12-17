# DS-Q Goal-Independent Qualification Results (`blind` Only)

Strictly evaluated on `blind` scores (zero `aware`/`swapped` data read). Frozen criteria (`09_dspa_dsq_design.md` §4): Q1 pooled AUROC ≥ 0.65 (DepDAG also `craft`-only ≥ 0.60), Q2 OOF TPR@FPR20 ≥ 0.30, Q3 oracle headroom ≥ 0.05/state, Q4 blind verifier beats no-verifier (≥ 0.01/state or ≥ 0 with within-state AUROC ≥ 0.60), Q5 mixed rate ≥ 5%.

| Setup | Model | States (Mix) | Blind AUROC | WS AUROC | Raw Y (W/F) | TPR@FPR20 | None→Orc Fail | Best Blind (Δ) | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `nolist_valid_seen` | `mistral-7b-v0.3` | 1200 (59) | 0.911 | 0.842 | 1.00/0.92 | 0.852 | 0.901→0.869 | argmax (+0.025) | FAIL (low_mixed_exposure) |
| `nolist_valid_seen` | `qwen3-8b` | 1200 (59) | 0.929 | 0.958 | 0.80/0.11 | 0.884 | 0.901→0.869 | argmax (+0.030) | FAIL (low_mixed_exposure) |
| `nolist_valid_seen` | `qwen3.5-9b` | 1200 (59) | 0.936 | 0.958 | 0.63/0.07 | 0.968 | 0.901→0.869 | argmax (+0.030) | FAIL (low_mixed_exposure) |
| `nolist_valid_seen` | `gemma4-31b-it` | 1200 (59) | 0.998 | 1.000 | 1.00/0.16 | 1.000 | 0.901→0.869 | argmax (+0.032) | FAIL (low_mixed_exposure) |
| `depdag` | `mistral-7b-v0.3` | 401 (401) | 0.687 (c:0.762) | 0.713 | 0.77/0.57 | 0.533 | 0.621→0.000 | argmax (+0.424) | **PASS** |
| `depdag` | `qwen3-8b` | 401 (401) | 0.752 (c:0.894) | 0.769 | 0.56/0.13 | 0.670 | 0.621→0.000 | argmax (+0.479) | **PASS** |
| `depdag` | `qwen3.5-9b` | 401 (401) | 0.919 (c:0.905) | 0.932 | 0.85/0.16 | 0.892 | 0.621→0.000 | argmax (+0.571) | **PASS** |
| `depdag` | `gemma4-31b-it` | 401 (401) | 1.000 (c:1.000) | 1.000 | 1.00/0.00 | 1.000 | 0.621→0.000 | argmax (+0.621) | **PASS** |
| `textcraft` | `mistral-7b-v0.3` | 172 (0) | 0.765 | — | 0.97/0.95 | 0.641 | 0.546→0.546 | argmax (+0.000) | **PASS** |
| `textcraft` | `qwen3-8b` | 172 (0) | 0.868 | — | 0.73/0.16 | 0.833 | 0.546→0.546 | argmax (+0.000) | **PASS** |
| `textcraft` | `qwen3.5-9b` | 172 (0) | 0.960 | — | 0.55/0.01 | 0.949 | 0.546→0.546 | argmax (+0.000) | **PASS** |
| `textcraft` | `gemma4-31b-it` | 172 (0) | 0.993 | — | 0.99/0.09 | 1.000 | 0.546→0.546 | argmax (+0.000) | **PASS** |
| `house_settled` | `mistral-7b-v0.3` | 80 (80) | 0.993 | 0.983 | 1.00/0.15 | 1.000 | 0.487→0.000 | argmax (+0.450) | **PASS** |
| `house_settled` | `qwen3-8b` | 80 (80) | 0.997 | 0.996 | 1.00/0.08 | 1.000 | 0.487→0.000 | argmax (+0.475) | **PASS** |
| `house_settled` | `qwen3.5-9b` | 80 (80) | 1.000 | 1.000 | 1.00/0.00 | 1.000 | 0.487→0.000 | argmax (+0.487) | **PASS** |
| `house_settled` | `gemma4-31b-it` | 80 (80) | 1.000 | 1.000 | 1.00/0.00 | 1.000 | 0.487→0.000 | argmax (+0.487) | **PASS** |

## DepDAG Depth × Observation-Mode Breakdown (All / Craft-Only Blind AUROC)

| Model | exp d=2 | exp d=3 | exp d=4 | hist d=2 | hist d=3 | hist d=4 |
|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 0.52/0.76 | 0.70/0.80 | 0.65/0.69 | 0.73/0.87 | 0.77/0.77 | 0.73/0.80 |
| `qwen3-8b` | 0.57/0.87 | 0.78/0.90 | 0.78/0.92 | 0.69/0.85 | 0.83/0.92 | 0.79/0.90 |
| `qwen3.5-9b` | 0.90/0.96 | 0.91/0.91 | 0.94/0.91 | 0.92/0.96 | 0.89/0.88 | 0.94/0.92 |
| `gemma4-31b-it` | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |
