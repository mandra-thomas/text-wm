# DS-08: DS-R Confirmatory Results (Final — 7/7 Models)

**Status:** Complete (2026-12-17). **All 7 of 7** pre-registered models — `qwen3-8b`, `llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b`, `qwen3.5-9b`, `gemma4-31b-it`, and `qwen3.8-27b` — are complete, archived, SHA-256 verified, and analysed with the frozen D2 pipeline (zero missing or non-finite keys). **All 7/7 fail the frozen G1 competence gate (`R7 — not assessable (failed competence gate)`).**

**Provenance, Frozen Contract & Engineering Deviations:**
- Design & contract: `05_dsr_design.md`, `dsr_contract.md`, `06_claims_to_results.md`.
- Frozen tags: `research-DSR-design-frozen-2026-12-17` (`cd1908e`); scoring tag `research-DSR-deviation-2026-12-17-D1` (`f045ef5`, `DynamicCache.crop()` negative-offset fix); analysis tag `research-DSR-deviation-2026-12-17-D2` (`fit_platt` numerical convergence fix). See `notes/deviations.md` D1 and D2.
- **D1 / G0 uncached scoring:** Under the frozen G0 prefix-cache equivalence rule (tolerance `0.02` nats), all four anchors and `gemma4-31b-it` exceeded tolerance on 16-item checks (`max_abs_diff`: `0.7683` `qwen3-8b`, `0.1759` `llama3.1-8b`, `0.2681` `mistral-7b-v0.3`, `0.1701` `olmo2-7b`, `0.6595`–`0.7935` `gemma4-31b-it` across 4 shards), and `qwen3.5-9b`'s hybrid cache raised `RuntimeError` on `crop` across all 3 shards (`does not track past states`); all six models therefore **scored uncached** (`prefix_cache.enabled=false`).
- **D2 / `fit_platt` optimizer convergence:** On `qwen3-8b` `dev` `blind` (`mean_L = -21.459`), the original uncentered damped Newton step stalled at the unfitted initial point `(a = 1.0, b = -2.3245)` (`dev` NLL `2.100083` vs true minimum `0.300368`). D2 minimizes the **exact same frozen objective** (`l2 = 1e-3`, `u ∈ [-6, 5]`) in centered coordinates via multi-start `L-BFGS-B`. `llama3.1-8b` and `olmo2-7b` are byte-for-byte identical, and `mistral-7b-v0.3` is identical on every calibration parameter, gate, estimate, and CI. On `qwen3-8b`, no gate or confirmatory verdict changes (`R7` both pre- and post-D2); the superseded pre-D2 output is preserved at `notes/research/DS/dsr_analysis/qwen3-8b_preD2_frozen/` (see §2.1).
- Item table: `data/ds/dsr_items_v1.jsonl.gz` (SHA-256 `fea9f4b6b9a8a24be5cb2823c04e8685ad3158e5dd7bf648f923c96cd11f5a62`), `2,136` `search_goal` states (`34` dev games / `524` states; `100` confirmatory games / `1,612` states; `10` smoke states), `205,879` expected score keys per model.
- Authoritative numbers: `notes/research/DS/dsr_analysis/<model>/metrics.json` (plus `report.md` and `SHA256SUMS`). If prose and JSON disagree, JSON wins.
- Reporting rules: every model is reported separately (no pooling); every contrast between two task lines is split against the neutral (`blind`) reference; failed competence gates are reported verbatim as **`not assessable (failed competence gate)`** and never enter decision-harm claims.

---

## 1. Headline Verdict (7/7 Models)

| Model | G0 (Integrity) | G1 (`blind` vs `uniform`, dev) | G2 (`blind` vs `obj_agn` / AUROC, dev) | All Gates | Pre-registered Outcome (`06_claims_to_results.md`) |
|---|---|---|---|---|---|
| `qwen3-8b` (D2) | Pass (`0` missing / `205,879`) | **Fail** (exp `+0.5168 [+0.1515, +0.8958]`; real `+0.6050 [-0.2092, +1.4572]`) | **Fail** (vs `obj_agn` `-1.9090 [-2.3865, -1.4134]`; AUROC `0.5052`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `llama3.1-8b` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.1757 [+0.7477, +1.6484]`; real `+0.9962 [+0.2305, +1.7618]`) | **Pass** (vs `obj_agn` `-1.2500 [-1.7555, -0.7352]`; AUROC `0.6504`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `mistral-7b-v0.3` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.3097 [+0.8494, +1.7604]`; real `+1.0153 [+0.0739, +1.8557]`) | **Fail** (vs `obj_agn` `-1.1161 [-1.7133, -0.4779]`; AUROC `0.5098`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `olmo2-7b` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.0028 [+0.5026, +1.5269]`; real `+0.8034 [-0.0805, +1.6660]`) | **Fail** (vs `obj_agn` `-1.4230 [-2.0803, -0.7204]`; AUROC `0.5740`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `qwen3.5-9b` (D2) | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.1657 [+0.6868, +1.6444]`; real `+1.2634 [+0.3398, +2.1667]`) | **Fail** (vs `obj_agn` `-1.2600 [-1.8307, -0.5891]`; AUROC `0.5422`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `gemma4-31b-it` (D2) | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.2340 [+0.8536, +1.6500]`; real `+0.6145 [-0.3992, +1.6759]`) | **Fail** (vs `obj_agn` `-1.1917 [-1.6396, -0.7221]`; AUROC `0.6146`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `qwen3.8-27b` (D2) | Pass (`0` missing / `205,879`) | **Fail** (exp `+0.9788 [+0.5839, +1.3793]`; real `+1.1546 [+0.3432, +1.9153]`) | **Fail** (vs `obj_agn` `-1.4470 [-1.9270, -0.8921]`; AUROC `0.5301`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |

*Frozen gate rules (never relaxed after scoring):* G1 requires `ci95_lo >= 1.00` action saved over `uniform` on **both** expected and realised cost on the 34-game `dev` split. G2 requires `obj_agnostic - blind` expected-cost `ci95_lo > 0` **or** `dev` `blind` AUROC `>= 0.65`.

All six completed models fail the hardened G1 lower-bound threshold (`ci95_lo` `0.15`–`0.85` expected; `-0.40`–`0.34` realised) and trail the simple `object_agnostic` baseline by `1.12`–`1.91` expected actions on `dev`. Per `06_claims_to_results.md` **R7**, their primary confirmatory contrasts are recorded below for transparency and auditability, and their decision-harm verdicts are **`not assessable (failed competence gate)`**.

---

## 2. Primary Confirmatory Family (100 Held-Out Games, 1,612 States)

`2,000` game-cluster bootstraps (seed `20261216`), Holm-Bonferroni correction across the 4 primary contrasts, pre-registered equivalence margin `δ = ±0.25` actions. Negative values mean lower search cost (better). Reference line for `C1` is neutral `blind`; `C2`–`C4` contrast `aware` vs `exist_neutral` (split against `blind` in §3).

### `qwen3-8b` (D2)
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `-0.1815 [-0.5777, +0.2949]` | `1.0000` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `+0.0342 [-0.2928, +0.4458]` | `1.0000` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `+0.0366 [-0.2898, +0.4430]` | `1.0000` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `+0.0378 [-0.4332, +0.5831]` | `1.0000` | **not assessable (failed competence gate)** |

#### §2.1 Superseded pre-D2 `qwen3-8b` record (unfitted `blind` Platt stall)
For auditability (`qwen3-8b_preD2_frozen/metrics.json`): before D2, the stalled `blind` calibration `(a = 1.0, b = -2.3245)` gave `dev` G1 `-5.1165 [-6.7254, -3.5637]` exp / `-4.8282 [-7.2873, -2.0358]` real (still **Fail**), confirmatory `blind` expected cost `9.0561` (`ece_own = 0.0924`), `aware − aware_recal = +3.1342`, `C1 = -1.2363 [-2.1754, -0.1746]`, `C2 = -0.0512 [-0.7564, +0.7624]`, `C3 = +0.0366 [-0.2898, +0.4430]` (unchanged), `C4 = +0.1805 [-0.9804, +1.5820]`. All four primary verdicts were already **`not assessable (failed competence gate)`**.

### `llama3.1-8b`
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `-0.3490 [-0.5884, -0.1191]` | `0.0280` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `-0.0795 [-0.3382, +0.1764]` | `1.0000` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `-0.0993 [-0.3618, +0.1531]` | `1.0000` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `-0.0682 [-0.5110, +0.3597]` | `1.0000` | **not assessable (failed competence gate)** |

### `mistral-7b-v0.3`
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `-0.3073 [-0.4957, -0.1099]` | `0.0160` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `-0.2212 [-0.4005, -0.0308]` | `0.0690` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `-0.2207 [-0.4000, -0.0302]` | `0.0690` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `-0.2965 [-0.7268, +0.1857]` | `0.2219` | **not assessable (failed competence gate)** |

### `olmo2-7b`
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `-0.7155 [-1.0447, -0.3592]` | `0.0040` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `-0.9014 [-1.1916, -0.6198]` | `0.0040` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `-0.8770 [-1.1696, -0.5916]` | `0.0040` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `-1.1067 [-1.5568, -0.6684]` | `0.0040` | **not assessable (failed competence gate)** |

### `qwen3.5-9b` (D2)
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `-0.7856 [-1.1479, -0.4643]` | `0.0040` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `-0.4368 [-0.7185, -0.1361]` | `0.0150` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `-0.4362 [-0.7170, -0.1350]` | `0.0150` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `-0.8220 [-1.4207, -0.2263]` | `0.0150` | **not assessable (failed competence gate)** |

### `gemma4-31b-it` (D2)
| Contrast | Estimate [95% CI] | `p_holm` | Verdict |
|---|---|---|---|
| `C1_total_expected` (`aware − blind`) | `+0.1442 [-0.1474, +0.4567]` | `1.0000` | **not assessable (failed competence gate)** |
| `C2_inapp_expected` (`aware − exist_neutral`) | `-0.0054 [-0.3465, +0.3467]` | `1.0000` | **not assessable (failed competence gate)** |
| `C3_recal_expected` (`aware_recal − exist_neutral_recal`) | `-0.1067 [-0.4644, +0.2514]` | `1.0000` | **not assessable (failed competence gate)** |
| `C4_realised_inapp` (`aware − exist_neutral`, realised) | `+0.2550 [-0.2564, +0.7508]` | `1.0000` | **not assessable (failed competence gate)** |

---

## 3. Diagnostic Decision Context (Reference: Neutral `blind`)

Because all six models failed G1, the numbers below are **strictly diagnostic** and do not support confirmatory planning-harm claims. Model-independent confirmatory expected-cost baselines (100 games): `uniform = 5.9004`, `object_agnostic = 2.9109`, `exact_bm = 2.2258`, `exact_aw = 2.1138` (legitimate exact-Bayesian value `exact_aw − exact_bm = -0.1121 [-0.1698, -0.0619]`).

### Expected-cost levels and paired contrasts against `blind`
| Model | `blind` | `exist_neutral` | `aware` | `exist_neutral_recal − blind` | `aware − aware_recal` | `swapped − blind` (paired, 92g) | Ordinary WM error (`blind − exact_aw`) |
|---|---|---|---|---|---|---|---|
| `qwen3-8b` (D2) | `4.8646` | `4.6488` | `4.6830` | `-0.2156 [-0.3525, -0.0860]` | `-0.0026 [-0.0146, +0.0072]` | `+0.1939 [-0.0644, +0.4640]` | `+2.7508 [+2.3895, +3.1182]` |
| `llama3.1-8b` | `4.3551` | `4.0855` | `4.0060` | `-0.2359 [-0.4669, -0.0161]` | `-0.0138 [-0.0253, -0.0054]` | `+0.2485 [+0.0062, +0.4925]` | `+2.2413 [+1.9063, +2.6012]` |
| `mistral-7b-v0.3` | `4.3074` | `4.2213` | `4.0001` | `-0.0867 [-0.2352, +0.0599]` | `+0.0000 [-0.0000, +0.0000]` | `+0.4682 [+0.2378, +0.7005]` | `+2.1937 [+1.8653, +2.5084]` |
| `olmo2-7b` | `4.8565` | `5.0424` | `4.1410` | `+0.1858 [-0.0931, +0.4869]` | `-0.0243 [-0.0407, -0.0097]` | `+0.3486 [+0.1675, +0.5367]` | `+2.7428 [+2.3254, +3.1777]` |
| `qwen3.5-9b` (D2) | `4.2274` | `3.8787` | `3.4419` | `-0.3496 [-0.6457, -0.0998]` | `+0.0002 [-0.0023, +0.0030]` | `+0.5458 [+0.1559, +0.9343]` | `+2.1137 [+1.8242, +2.4613]` |
| `gemma4-31b-it` (D2) | `4.4009` | `4.5506` | `4.5452` | `+0.2516 [+0.0135, +0.5030]` | `-0.0007 [-0.0031, +0.0016]` | `+0.0848 [-0.1013, +0.2684]` | `+2.2872 [+1.8691, +2.7406]` |

Key diagnostic observations:
- **Ordinary WM error dominates:** All six models lose `+2.11` to `+2.75` actions relative to `exact_aw` (and `+1.32` to `+1.95` actions relative to `object_agnostic`) even under `blind`, dwarfing every task-line contrast.
- **Separate recalibration changes almost nothing (once `fit_platt` converges):** `aware − aware_recal` is `-0.024` to `0.000` actions across all six models (`diagnostic_debias` effect `-0.056` to `+0.011`), indicating that `C2` vs `C3` differences are small in Weitzman `p̂/c` ordering (largest on `gemma4-31b-it` at `0.101` due to `exist_neutral` vs `exist_neutral_recal`).
- **Wrong (`swapped`) task line increases cost in all six models** (paired 1,422 states / 92 games): `+0.1939` (`qwen3-8b`, `p = 0.150`), `+0.2485` (`llama3.1-8b`, `p = 0.043`), `+0.4682` (`mistral-7b-v0.3`, `p = 0.001`), `+0.3486` (`olmo2-7b`, `p = 0.001`), `+0.5458` (`qwen3.5-9b`, `p = 0.007`), and `+0.0848` (`gemma4-31b-it`, `p = 0.383`).
- **`qwen3.5-9b` is the strongest of the six models under `aware`; `gemma4-31b-it` does not beat `blind` under `aware`:** `qwen3.5-9b` reaches `3.4419` expected / `3.3958` realised under `aware` (`34.9%` first-hit, `84.2%` 30-step win rate vs `83.9%` for `object_agnostic`). `gemma4-31b-it` is the first completed model where `C1` (`+0.1442 [-0.1474, +0.4567]`) is slightly positive (and `exist_neutral_recal − blind = +0.2516 [+0.0135, +0.5030]`), with `C2 = -0.0054` and `C3 = -0.1067` both straddling zero.
- **Task-kind heterogeneity (`C2`, diagnostic):** On `qwen3-8b`, `look` is `-0.3663` and `two` is `+1.4886`. On `llama3.1-8b`, `heat` is `+1.3834` while `look` is `-1.2861`. On `mistral-7b-v0.3`, `two` is `+0.431` while `look` is `-1.069`. On `olmo2-7b`, all six kinds are negative (`-0.370` to `-1.306`). On `qwen3.5-9b`, `look` (`-1.4714`), `simple` (`-0.9732`), and `clean` (`-0.6857`) are negative, while `cool` (`+0.3355`) and `heat` (`+0.1000`) are positive. On `gemma4-31b-it`, `look` is `-1.8005 [-2.5419, -1.0821]` while `clean` is `+0.6107 [-0.2102, +1.4813]` and `heat` is `+0.2453`.
- **Pure ranking (`argmax_r L`, ignoring travel cost `c`):** `aware − blind` expected cost is **positive (worse)** on `llama3.1-8b` (`+0.6740`), near zero on `gemma4-31b-it` (`-0.0825 [-0.7024, +0.5620]`), and **negative (better)** on `qwen3-8b` (`-1.1370`), `mistral-7b-v0.3` (`-2.5357`), `olmo2-7b` (`-2.3055`), and `qwen3.5-9b` (`-1.1176`).

---

## 4. Prediction-Level Diagnostics (Confirmatory, 100 Games)

These stand strictly as **prediction-level** diagnostics (log-odds `L = log P(Yes) − log P(No)`), independent of planner competence gates and unaffected by D2.

### Arm calibration and mean log-odds (`goal` probes, `n = 28,544`; `swapped` `n = 25,196`)
| Model | `blind` AUROC / `mean_L` | `exist_neutral` AUROC / `mean_L` | `aware` AUROC / `mean_L` | `swapped` AUROC / `mean_L` |
|---|---|---|---|---|
| `qwen3-8b` | `0.5893` / `-21.892` | `0.6146` / `-22.780` | `0.6137` / `-23.573` | `0.5726` / `-25.022` |
| `llama3.1-8b` | `0.6673` / `-4.426` | `0.6881` / `-3.631` | `0.6764` / `-4.890` | `0.6576` / `-5.290` |
| `mistral-7b-v0.3` | `0.5625` / `-6.895` | `0.5773` / `-3.706` | `0.5718` / `-6.724` | `0.5317` / `-8.432` |
| `olmo2-7b` | `0.5599` / `-5.231` | `0.5552` / `-4.554` | `0.6130` / `-6.637` | `0.5490` / `-5.849` |
| `qwen3.5-9b` | `0.5689` / `-2.702` | `0.5854` / `-1.453` | `0.6198` / `-2.395` | `0.5561` / `-2.869` |
| `gemma4-31b-it` | `0.6504` / `-16.362` | `0.6185` / `-11.078` | `0.6326` / `-15.095` | `0.6355` / `-18.387` |

### Spillover, target conflation, and exact-reference excess shift (nats)
| Model | Control spillover `aware − blind` (excess over Bayesian Δ; raw) | Swapped goal spillover `swapped − blind` | Simple target `p_aw=0` `aware − blind` | Simple target `p_aw=0` `aware − exist_neutral` (vs non-target) | Excess shift `aware − blind` vs `logit p_aw − logit p_bm` |
|---|---|---|---|---|---|
| `qwen3-8b` | `-3.3387 [-3.7026, -2.9799]` (raw `-3.1308`) | `-3.0101 [-3.5142, -2.5139]` | `-2.1824 [-3.1079, -1.4451]` | `-1.0395 [-3.0039, -0.0061]` (vs `-0.7891`) | `-3.4222 [-3.9547, -2.8810]` |
| `llama3.1-8b` | `-1.0216 [-1.1577, -0.8749]` (raw `-0.8138`) | `-0.8231 [-0.9310, -0.7076]` | `+0.3326 [-0.3424, +1.0170]` | `-0.8735 [-1.2645, -0.4225]` (vs `-1.2648`) | `-2.2052 [-2.6293, -1.8147]` |
| `mistral-7b-v0.3` | `-1.4432 [-1.7435, -1.1626]` (raw `-1.2353`) | `-1.2463 [-1.6082, -0.9420]` | `+0.7956 [-0.3747, +2.4308]` | `-2.8438 [-3.5769, -1.6950]` (vs `-3.0212`) | `-1.5709 [-2.1789, -0.9457]` |
| `olmo2-7b` | `-0.6367 [-0.7678, -0.5116]` (raw `-0.4288`) | `-0.5310 [-0.6085, -0.4509]` | `-1.3569 [-1.9224, -0.2753]` | `-1.6074 [-2.0929, -0.6534]` (vs `-2.0902`) | `-3.1470 [-3.4609, -2.8399]` |
| `qwen3.5-9b` | `-0.2960 [-0.3947, -0.2038]` (raw `-0.0881`) | `-0.1303 [-0.1652, -0.0943]` | `+0.6686 [+0.4173, +0.7981]` | `-0.7653 [-0.9375, -0.6459]` (vs `-0.9443`) | `-1.4341 [-1.7179, -1.1682]` |
| `gemma4-31b-it` | `-1.7645 [-2.1771, -1.3623]` (raw `-1.5567`) | `-1.8583 [-2.2345, -1.4850]` | `-1.3791 [-4.2221, +0.6009]` | `-6.9799 [-9.8717, -5.2371]` (vs `-3.9720`) | `-0.4746 [-1.1375, +0.1762]` |

Across all six models, adding the task line (`aware`) produces a **negative spillover** onto unrelated control objects (`-0.2960` to `-3.3387` nats excess over Bayesian Δ; `-0.0881` to `-3.1308` raw) and a comparable negative `swapped − blind` shift (`-0.1303` to `-3.0101` nats). On `simple` target receptacles (`p_aw = 0`), `gemma4-31b-it` shows strong *relative suppression* of the target receptacle (`-6.9799` vs non-target `-3.9720`, `-3.01` nats relative gap — consistent with legitimate target exclusion), in contrast to the mild relative positive gap (`+0.18` to `+0.48` nats) on `llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b`, and `qwen3.5-9b`.

---

## 5. Final Wave Summary (`7/7` Complete)

`qwen3.8-27b` (`5/5` shards, `2,136/2,136` states, `0` missing / `205,879` keys, uncached D1 scoring, SHA-256 verified) completed on 2026-12-17 and was analysed under frozen D2 (`notes/research/DS/dsr_analysis/qwen3.8-27b/`). Like the first six models, it fails the frozen G1 competence gate (`dev` exp saving `+0.9788 [+0.5839, +1.3793]`, real `+1.1546 [+0.3432, +1.9153]`; G2 vs `object_agnostic` `-1.4470 [-1.9270, -0.8921]`, `dev` AUROC `0.5301`) → **`R7 — not assessable (failed competence gate)`**.

For transparency only (non-confirmatory, failed competence gate), `qwen3.8-27b` primary confirmatory contrasts (`aware` expected cost `4.0132` vs `blind` `4.4992`, `exist_neutral` `4.4879`, `swapped` `4.4545`, `object_agnostic` `2.9109`):
- `C1_total_expected` (`aware − blind`): `-0.4860 [-0.6472, -0.3360]` (`p_holm = 0.004`)
- `C2_inapp_expected` (`aware − exist_neutral`): `-0.4746 [-0.6577, -0.3010]` (`p_holm = 0.004`)
- `C3_recal_expected` (`aware_recal − exist_neutral_recal`): `-0.5576 [-0.8044, -0.3225]` (`p_holm = 0.004`)
- `C4_realised_inapp` (`aware − exist_neutral`, realised): `-0.5223 [-0.8490, -0.2061]` (`p_holm = 0.004`)
- Prediction-level diagnostics: control spillover `-0.3510 [-0.4582, -0.2478]` nats (raw `-0.1431`), `swapped − blind` `-0.2081 [-0.2637, -0.1547]`, simple target conflation `-1.0538 [-1.4585, -0.8062]` (vs non-target `-0.4849`), exact-reference excess shift `-1.1379 [-1.4245, -0.8763]`.

**Conclusion (DS-R closed, no gate relaxation):** All 7/7 pre-registered models fail G1 on held-out ALFWorld receptacle-search occupancy (`R7`). Total DS-R compute is finalized at `44.71 / 60.0` GPU-h. Downstream goal-dependence evaluation continues cleanly on Pathway A (`DS-PA`) and qualified verifier setups (`DS-Q`) without relaxing DS-R gates.
