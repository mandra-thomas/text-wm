# DS-08: DS-R Confirmatory Results (Interim Wave 1 — 3/7 Models)

**Status:** Interim wave (2026-12-17). **3 of 7** pre-registered models are complete, archived, SHA-256 verified, and analysed with the frozen pipeline (zero missing or non-finite keys). Four models remain scoring and are not yet included: `qwen3-8b`, `qwen3.5-9b`, `gemma4-31b-it`, and `qwen3.8-27b`.

**Provenance & Frozen Contract:**
- Design & contract: `05_dsr_design.md`, `dsr_contract.md`, `06_claims_to_results.md`.
- Frozen tags: `research-DSR-design-frozen-2026-12-17` (`cd1908e`); execution tag `research-DSR-deviation-2026-12-17-D1` (`f045ef5`, `DynamicCache.crop()` negative-offset fix; see `notes/deviations.md` D1).
- Under the frozen G0 prefix-cache equivalence rule (tolerance `0.02` nats), all three models exceeded tolerance on 16-item checks (`max_abs_diff`: `0.1759` `llama3.1-8b`, `0.2681` `mistral-7b-v0.3`, `0.1701` `olmo2-7b`) and therefore **scored uncached** (`prefix_cache.enabled=false`).
- Item table: `data/ds/dsr_items_v1.jsonl.gz` (SHA-256 `fea9f4b6b9a8a24be5cb2823c04e8685ad3158e5dd7bf648f923c96cd11f5a62`), `2,136` `search_goal` states (`34` dev games / `524` states; `100` confirmatory games / `1,612` states; `10` smoke states), `205,879` expected score keys per model.
- Authoritative numbers: `notes/research/DS/dsr_analysis/<model>/metrics.json` (plus `report.md` and `SHA256SUMS`). If prose and JSON disagree, JSON wins.
- Reporting rules: every model is reported separately (no pooling); every contrast between two task lines is split against the neutral (`blind`) reference; failed competence gates are reported verbatim as **`not assessable (failed competence gate)`** and never enter decision-harm claims.

---

## 1. Headline Verdict (Wave 1)

| Model | G0 (Integrity) | G1 (`blind` vs `uniform`, dev) | G2 (`blind` vs `obj_agn` / AUROC, dev) | All Gates | Pre-registered Outcome (`06_claims_to_results.md`) |
|---|---|---|---|---|---|
| `llama3.1-8b` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.1757 [+0.7477, +1.6484]`; real `+0.9962 [+0.2305, +1.7618]`) | **Pass** (vs `obj_agn` `-1.2500 [-1.7555, -0.7352]`; AUROC `0.6504`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `mistral-7b-v0.3` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.3097 [+0.8494, +1.7604]`; real `+1.0153 [+0.0739, +1.8557]`) | **Fail** (vs `obj_agn` `-1.1161 [-1.7133, -0.4779]`; AUROC `0.5098`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |
| `olmo2-7b` | Pass (`0` missing / `205,879`) | **Fail** (exp `+1.0028 [+0.5026, +1.5269]`; real `+0.8034 [-0.0805, +1.6660]`) | **Fail** (vs `obj_agn` `-1.4230 [-2.0803, -0.7204]`; AUROC `0.5740`) | **Fail** | **R7 — `not assessable (failed competence gate)`** |

*Frozen gate rules (never relaxed after scoring):* G1 requires `ci95_lo >= 1.00` action saved over `uniform` on **both** expected and realised cost on the 34-game `dev` split. G2 requires `obj_agnostic - blind` expected-cost `ci95_lo > 0` **or** `dev` `blind` AUROC `>= 0.65`.

All three 7–8B anchor models clear `uniform` in expected-cost point estimates (`+1.00` to `+1.31` actions), fail the hardened G1 lower-bound threshold (`ci95_lo` `0.50`–`0.85` expected; `-0.08`–`0.23` realised), and trail the simple `object_agnostic` baseline by `1.12`–`1.42` expected actions on `dev`. Per `06_claims_to_results.md` **R7**, their primary confirmatory contrasts are recorded below for transparency and auditability, and their decision-harm verdicts are **`not assessable (failed competence gate)`**.

---

## 2. Primary Confirmatory Family (100 Held-Out Games, 1,612 States)

`2,000` game-cluster bootstraps (seed `20261216`), Holm-Bonferroni correction across the 4 primary contrasts, pre-registered equivalence margin `δ = ±0.25` actions. Negative values mean lower search cost (better). Reference line for `C1` is neutral `blind`; `C2`–`C4` contrast `aware` vs `exist_neutral` (split against `blind` in §3).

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

---

## 3. Diagnostic Decision Context (Reference: Neutral `blind`)

Because all three models failed G1, the numbers below are **strictly diagnostic** and do not support confirmatory planning-harm claims. Model-independent confirmatory expected-cost baselines (100 games): `uniform = 5.9004`, `object_agnostic = 2.9109`, `exact_bm = 2.2258`, `exact_aw = 2.1138` (legitimate exact-Bayesian value `exact_aw − exact_bm = -0.1121 [-0.1698, -0.0619]`).

### Expected-cost levels and paired contrasts against `blind`
| Model | `blind` | `exist_neutral` | `aware` | `exist_neutral_recal − blind` | `aware − aware_recal` | `swapped − blind` (paired, 92g) | Ordinary WM error (`blind − exact_aw`) |
|---|---|---|---|---|---|---|---|
| `llama3.1-8b` | `4.3551` | `4.0855` | `4.0060` | `-0.2359 [-0.4669, -0.0161]` | `-0.0138 [-0.0253, -0.0054]` | `+0.2485 [+0.0062, +0.4925]` | `+2.2413 [+1.9063, +2.6012]` |
| `mistral-7b-v0.3` | `4.3074` | `4.2213` | `4.0001` | `-0.0867 [-0.2352, +0.0599]` | `+0.0000 [-0.0000, +0.0000]` | `+0.4682 [+0.2378, +0.7005]` | `+2.1937 [+1.8653, +2.5084]` |
| `olmo2-7b` | `4.8565` | `5.0424` | `4.1410` | `+0.1858 [-0.0931, +0.4869]` | `-0.0243 [-0.0407, -0.0097]` | `+0.3486 [+0.1675, +0.5367]` | `+2.7428 [+2.3254, +3.1777]` |

Key diagnostic observations:
- **Ordinary WM error dominates:** All three models lose `+2.19` to `+2.74` actions relative to `exact_aw` (and `+1.40` to `+1.95` actions relative to `object_agnostic`) even under `blind`, dwarfing every task-line contrast.
- **Separate recalibration changes almost nothing:** `aware − aware_recal` is `-0.024` to `0.000` actions (`diagnostic_debias` effect `+0.004` to `+0.011`), indicating that `C2` vs `C3` differences are negligible in Weitzman `p̂/c` ordering.
- **Wrong (`swapped`) task line increases cost in all three models** (paired 1,422 states / 92 games): `+0.2485` (`llama3.1-8b`, `p = 0.043`), `+0.4682` (`mistral-7b-v0.3`, `p = 0.001`), and `+0.3486` (`olmo2-7b`, `p = 0.001`).
- **Task-kind heterogeneity (`C2`, diagnostic):** On `llama3.1-8b`, `heat` tasks are worse under `aware` (`+1.3834 [+0.9002, +1.9464]`) while `look` tasks are better (`-1.2861 [-1.7615, -0.7562]`). On `mistral-7b-v0.3`, `two` is `+0.431` while `look` is `-1.069`. On `olmo2-7b`, all six kinds are negative (`-0.370` to `-1.306`).
- **Pure ranking (`argmax_r L`, ignoring travel cost `c`):** `aware − blind` expected cost is **positive (worse)** on `llama3.1-8b` (`+0.6740 [+0.2641, +1.0838]`) and **negative (better)** on `mistral-7b-v0.3` (`-2.5357 [-3.3460, -1.6792]`) and `olmo2-7b` (`-2.3055 [-3.1922, -1.3377]`), where uncalibrated pure ranking is much worse than `p̂/c` (`rank_blind` = `11.2274` and `9.1418`, vs `4.5530` for `llama3.1-8b`).

---

## 4. Prediction-Level Diagnostics (Confirmatory, 100 Games)

These stand strictly as **prediction-level** diagnostics (log-odds `L = log P(Yes) − log P(No)`), independent of planner competence gates.

### Arm calibration and mean log-odds (`goal` probes, `n = 28,544`; `swapped` `n = 25,196`)
| Model | `blind` AUROC / `mean_L` | `exist_neutral` AUROC / `mean_L` | `aware` AUROC / `mean_L` | `swapped` AUROC / `mean_L` |
|---|---|---|---|---|
| `llama3.1-8b` | `0.6673` / `-4.426` | `0.6881` / `-3.631` | `0.6764` / `-4.890` | `0.6576` / `-5.290` |
| `mistral-7b-v0.3` | `0.5625` / `-6.895` | `0.5773` / `-3.706` | `0.5718` / `-6.724` | `0.5317` / `-8.432` |
| `olmo2-7b` | `0.5599` / `-5.231` | `0.5552` / `-4.554` | `0.6130` / `-6.637` | `0.5490` / `-5.849` |

### Spillover, target conflation, and exact-reference excess shift (nats)
| Model | Control spillover `aware − blind` (excess over Bayesian Δ; raw) | Swapped goal spillover `swapped − blind` | Simple target `p_aw=0` `aware − blind` | Simple target `p_aw=0` `aware − exist_neutral` (vs non-target) | Excess shift `aware − blind` vs `logit p_aw − logit p_bm` |
|---|---|---|---|---|---|
| `llama3.1-8b` | `-1.0216 [-1.1577, -0.8749]` (raw `-0.8138`) | `-0.8231 [-0.9310, -0.7076]` | `+0.3326 [-0.3424, +1.0170]` | `-0.8735 [-1.2645, -0.4225]` (vs `-1.2648`) | `-2.2052 [-2.6293, -1.8147]` |
| `mistral-7b-v0.3` | `-1.4432 [-1.7435, -1.1626]` (raw `-1.2353`) | `-1.2463 [-1.6082, -0.9420]` | `+0.7956 [-0.3747, +2.4308]` | `-2.8438 [-3.5769, -1.6950]` (vs `-3.0212`) | `-1.5709 [-2.1789, -0.9457]` |
| `olmo2-7b` | `-0.6367 [-0.7678, -0.5116]` (raw `-0.4288`) | `-0.5310 [-0.6085, -0.4509]` | `-1.3569 [-1.9224, -0.2753]` | `-1.6074 [-2.0929, -0.6534]` (vs `-2.0902`) | `-3.1470 [-3.4609, -2.8399]` |

Across all three models, `exist_neutral` raises mean `goal` log-odds above `blind` (`+0.68` to `+3.19` nats), whereas adding the task line (`aware`) produces a **large negative spillover** onto unrelated control objects (`-0.64` to `-1.44` nats excess over the Bayesian logit shift; `-0.43` to `-1.24` nats raw) and `swapped` produces a comparable negative shift (`-0.53` to `-1.25` nats). On `simple` target receptacles where `p_aw = 0`, `aware − exist_neutral` is negative in absolute terms (`-0.87` to `-2.84` nats) but *less* negative than on non-target receptacles (`-1.26` to `-3.02` nats), a relative positive gap of `+0.18` to `+0.48` nats.

---

## 5. Remaining Models & Next Update

Four models are currently running (`qwen3-8b`, `qwen3.5-9b`, `gemma4-31b-it`, `qwen3.8-27b`). Because all three completed 7–8B anchors fell below the G1 competence gate (**R7**), whether any off-the-shelf prompted model qualifies for confirmatory DS-R decision assessment depends on `qwen3-8b` and especially the three stronger models (`9B`–`31B`). This note will be updated as subsequent waves complete and pass SHA-256 verification.
