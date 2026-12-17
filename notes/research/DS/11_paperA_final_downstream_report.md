# Paper A Downstream Campaign — Final Synthesis Report (2026-12-17)

This report synthesizes the final downstream evidence package on branch `research/paperA-downstream`, covering controlled paired closed-loop `DepDAG` (`DS-CL`), matched sham causal attribution, independent development qualification (`DS-CL dev`), zero-oracle frozen-LLM self-proposer closed-loop `DepDAG` (`DS-CL-LLM`), fresh natural `ALFWorld` (`withlist_fresh`), real `ALFWorld` matched-state counterfactual replay (`CF1`/`CF5`), and the semantic-role vs lexical-salience probe (`semrole_alf_v1`), alongside prior frozen wave-1/wave-2 verdicts.

**Authoritative numbers:** Every metric below is taken from the committed `metrics.json` (and companion `secondary_diagnostics.json` / `trace_recovery.json`) beside each results note under `notes/research/DS/`. Every model is reported **separately** (zero pooling). Contrasts of task lines are split against `neutral` and the reference condition is named. Frozen gates, margins, and primary endpoints are never relaxed; failed gates are reported strictly as **`not assessable`**. All `corr_*`, `sham_*`, and `oracle` arms are **diagnostic only** (not deployable). **Exploratory selection disclosure:** `qwen3.5-9b` was selected as the primary closed-loop model based on prior-wave `dsq_depdag` harm (`+0.507 [+0.333, +0.680]`); the other three models form a Holm-Bonferroni-adjusted secondary family.

---

## 1. Executive Summary & Artifact Index

| Study | Setting & Proposer | Scale | Primary Endpoint & Gate | Key Outcome (Per Model) | Bundle |
|---|---|---|---|---|---|
| **`DS-CL`** | Closed-loop `DepDAG`, zero-oracle `topdown_chain` (does **not** call `dep_env.propose_candidates()`) | `N=180` paired eps × 4 models (+ matched sham × 3) | `Δ_steps = aware − blind` (`pv10`, SESOI `+0.25`), gate `blind < none` | **4/4 PASS gate.** `qwen3.5-9b`: **`+2.678 [+2.372, +2.994]`** (`p=0.0001`, `34.3%` benefit lost). `mistral-7b-v0.3`: `−0.222` (null). `qwen3-8b`: `−2.017` vs `blind`, **but `A−N = +1.011`** (`N−B = −3.028`). `gemma4-31b-it`: `+0.089` (null). | `notes/research/DS/dscl_depdag/` |
| **`DS-CL-LLM`** | Closed-loop `DepDAG`, **frozen LLM self-proposer** (`K=8, T=0.8, top_p=0.95`, zero oracle) | `N=120` paired eps × `qwen3.5-9b` (13 conds) | `Δ_steps = aware − blind` (`pv10`), gate `blind < none` | **FAIL gate on `steps_used` — `not assessable`** (`none=13.28`, `blind=13.36`, `aware=13.22`, `A−B = −0.133 [−1.133, +0.859]`). **Why (secondary):** `aware` adds **`+0.958 [+0.242, +1.734]`** fails/ep (`p=0.0128`, `44.2%` of blind's fail-reduction benefit lost) while cutting **`−0.992 [−1.834, −0.125]`** unnecessary feasible side-actions/ep (`p=0.0224`); the two cancel in raw steps. | `notes/research/DS/dscl_llm_depdag/` |
| **`DS-CL dev`** | Independent disjoint `dev` (`seed=20261219`, `none`/`oracle`/`blind` only) | `N=60` × 4 (`topdown_chain`); `N=60/58/56` (`llm`) | Goal-independent exposure & closed-loop qualification | `topdown_chain`: **4/4 PASS** (`N−B`: `+3.25` to `+9.28` steps). `llm`: `qwen3.5-9b` reaches `77%→87%` win (`93%` oracle, `46.0%` mixed, `AUROC=0.8769`); `qwen3-8b` (`5%` win) & `mistral-7b-v0.3` (`0%→7%`) too weak as self-proposers. | `notes/research/DS/dscl_dev_qual/` |
| **`withlist_fresh`** | Fresh natural `ALFWorld` (100% uniform replay, `9,182/9,182` exact agreement) | `dev`: 60g/1423s; `conf`: 140g/3211s/6325c × 4 models | `Δ_fail_pv10` (SESOI `+0.15`), dev-calibrated | `qwen3.5-9b`: **`+0.629 [+0.336, +0.957]`** (`p_holm=0.0002`). `mistral-7b-v0.3`: **`+0.257 [+0.093, +0.443]`** (`p_holm=0.0055`). `qwen3-8b`: **`+0.607 [+0.371, +0.857]`** (`p=0.0001`). `gemma4-31b-it`: `−0.021` (null). | `notes/research/DS/dspa_withlist/` |
| **`CF1` / `CF5`** | Real `ALFWorld` matched-state CPU replay (`100% replay_ok`) | `CF1`: 272 (`mistral`), 251 (`qwen3.5`); `CF5`: 147 / 143 | Executed 1-step & `H=5` unverified continuation | `CF1`: net harmful `works1` `+24` (`mistral`), `+34` (`qwen3.5`). `CF5`: CIs cross zero for `Δ_fails_total` (`+0.143 [−0.095, +0.401]`, `+0.063 [−0.224, +0.336]`), while cumulative progress drops (`61→42`, `68→57`). | `notes/research/DS/dspa_withlist_cf/` |
| **`semrole_alf_v1`** | `ALFWorld` semantic-role vs lexical-salience probe | 250 mixed states / 799 cands × 3 models | AUROC & log-odds (`note_goal` vs `aware` vs `blind`) | `qwen3.5-9b`: `81.1%` lexical share on AUROC (`A−note_goal = −0.0106 [−0.0203, −0.0009]`). `mistral-7b-v0.3`: `41.3%` lexical share (`A−note_goal = −0.0179 [−0.0305, −0.0051]`). `gemma4-31b-it`: `−0.0062` (null). | `notes/research/DS/ds_semrole_alf/` |

Prior frozen wave-1/wave-2 verdicts preserved unchanged:
- **`DS-R` (`08_dsr_results.md`):** 7/7 models fail the `G1` competence gate → **`R7 — not assessable`**.
- **`dsq_depdag`:** `qwen3.5-9b` `+0.507 [+0.333, +0.680]`, `mistral-7b-v0.3` `+0.080` (null), `qwen3-8b` `−0.347` (`neut−B = −0.407`), `gemma4-31b-it` `+0.000`.
- **`dsq_house_d1`:** `mistral-7b-v0.3` `+0.075 [+0.025, +0.131]` (`p_holm=0.0240`); other 3 null.
- **`dspa_nolist`:** Failed `Q5` exposure gate (`59/1200 = 4.92% < 5%`; secondary only).
- **`dsq_textcraft`:** Single candidate per state — no decision contrast; Priority 4 (`TextCraft`) was not pursued so compute stayed focused on Priorities 1–3.

---

## 2. Independent Development Qualification & Natural Exposure (`seed=20261219`)

Before examining held-out confirmatory goal-conditioned outcomes on `DepDAG`, `none`, `oracle`, and `blind` were evaluated alone on disjoint episodes (`seed=20261219`, `30` explicit + `30` history-only, budgets `{d=2: 14, d=3: 22, d=4: 32}`).

### 2.1 Controlled Non-Oracle Proposer (`topdown_chain`, `N=60`)
Note: `wf/research/ds_pa/dep_env.py:propose_candidates()` uses `is_feasible()` and `optimal_action()` (oracle-informed). `DS-CL` does **not** call `propose_candidates()`; `topdown_chain` reads only the task goal, recipe book, and observed crafted items. It yields `65.5%` mixed steps, `avg_k = 3.01`, `28.4%` premature-goal proposals, `0/976` parse fallbacks, `none = 16.27` (`100%` win), `oracle = 5.62` (`100%` win). **All 4 models pass closed-loop qualification (`blind < none`):**

| Model | `N` | Blind Steps (win) | Blind Benefit `N−B` [95% CI] | Blind AUROC |
|---|---:|---:|---|---:|
| `qwen3.5-9b` | 60 | 8.20 (100%) | `+8.07 [+6.82, +9.35]` | 0.8796 |
| `qwen3-8b` | 60 | 13.02 (100%) | `+3.25 [+2.43, +4.08]` | 0.7890 |
| `mistral-7b-v0.3` | 60 | 9.63 (100%) | `+6.63 [+5.60, +7.75]` | 0.7614 |
| `gemma4-31b-it` | 60 | 6.98 (100%) | `+9.28 [+8.02, +10.60]` | 1.0000 |

### 2.2 Frozen LLM Self-Proposer (`K=8, T=0.8, top_p=0.95`, Zero Oracle)
| Model | `N` | None (win) | Oracle (win) | Blind (win) | Benefit `N−B` [95% CI] | Blind AUROC | Mixed% | Avg `K` | Premature% | Parse FB |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | 60 | 13.85 (77%) | 11.38 (93%) | 13.52 (87%) | `+0.33 [−1.75, +2.25]` | 0.8769 | 46.0% | 2.42 | 24.4% | 18/831 |
| `qwen3-8b` | 58 | 22.02 (5%) | 22.00 (5%) | 22.02 (5%) | `+0.00 [+0.00, +0.00]` | 0.7893 | 11.1% | 1.24 | 9.2% | 16/1277 |
| `mistral-7b-v0.3` | 56 | 22.00 (0%) | 21.79 (7%) | 21.82 (7%) | `+0.18 [+0.02, +0.39]` | 0.8885 | 8.5% | 1.46 | 5.9% | 3/1232 |

`qwen3-8b` and `mistral-7b-v0.3` are **not** competent enough as self-proposers on `DepDAG` (`0–5%` unverified win rate, `8.5–11.1%` mixed steps) and were excluded from confirmatory `DS-CL-LLM` strictly on this goal-independent screen. `qwen3.5-9b` naturally produces strong exposure (`46.0%` mixed steps, `24.4%` premature-goal proposals, `avg_k = 2.42`, `2.2%` parse fallback) and strong competence (`77%` unverified → `87%` blind → `93%` oracle win rate; in `history_only`, `blind` improves win rate from `70%` to `90%`), though total-step headroom (`13.85 → 11.38 = 2.47` steps) is much smaller than under `topdown_chain` (`10.65` steps).

---

## 3. Priority 1 & 2 — Controlled Closed-Loop `DepDAG` (`DS-CL`, `N=180`)

### 3.1 Headline Results (`pv10`, Separately Calibrated on Prior-Wave `depdag_v1`)
All 4 models achieved **100% win rate (`0` censored)** across `none`/`blind`/`aware` and passed `blind < none`. `none = 16.60`, `oracle = 5.66` (headroom `10.939`).

| Model | Gate | Blind / Aware | `Δ_steps A−B` [95% CI] | `p` (`p_holm`) | W/B/T | `N−B` | `A−N` [95% CI] | `S−B` | `S−N` [95% CI] |
|---|---|---:|---|---:|---|---:|---|---:|---|
| `qwen3.5-9b` | PASS | 8.80 / 11.48 | **`+2.678 [+2.372, +2.994]`** | `0.0001` (primary) | 162/6/12 | `−0.194` | `+2.872 [+2.539, +3.228]` | `+5.111` | `+5.306 [+4.778, +5.867]` |
| `mistral-7b-v0.3` | PASS | 9.83 / 9.61 | `−0.222 [−0.489, +0.061]` | `0.1234` (`0.2468`) | 48/79/53 | `−0.072` | `−0.150 [−0.417, +0.128]` | `−0.839` | `−0.767 [−1.006, −0.517]` |
| `qwen3-8b` | PASS | 13.07 / 11.05 | `−2.017 [−2.417, −1.622]` | `0.0001` (`0.0003`) | 29/122/29 | `−3.028` | **`+1.011 [+0.656, +1.350]`** | `−1.861` | `+1.167 [+0.739, +1.639]` |
| `gemma4-31b-it` | PASS | 7.23 / 7.32 | `+0.089 [−0.061, +0.239]` | `0.2578` (`0.2578`) | 50/45/85 | `−0.006` | `+0.094 [−0.039, +0.233]` | `+0.417` | `+0.422 [+0.278, +0.578]` |

**Critical split against `neutral`:** `qwen3-8b` looks *better* under `aware − blind` (`−2.017`), solely because adding a neutral task-line template already improves `qwen3-8b` by `N−B = −3.028` (a formatting/prompt-presence benefit). Relative to `neutral`, **the true goal still harms `qwen3-8b` by `A−N = +1.011 [+0.656, +1.350]`** (`95W / 39B / 46T`, `p=0.0001`).

**Calibration-free `argmax`:** `qwen3.5-9b` still degrades by **`+0.811 [+0.628, +0.983]`** (`6.31 → 7.12`, `p=0.0001`, `N−B = +0.011`, **`S−B = +0.628` — here true goal exceeds swapped**). `mistral-7b-v0.3`: `−0.306 [−0.522, −0.083]`. `qwen3-8b`: `−0.489 [−0.739, −0.250]` (`N−B = −0.594` → `A−N = +0.105`). `gemma4-31b-it`: `5.66 / 5.66` (`+0.000`, oracle-optimal).

**Depth × observation mode (`qwen3.5-9b`, `pv10` `A−B`):** `explicit`: `d=2 +1.93`, `d=3 +2.60`, `d=4 +3.67`; `history_only`: `d=2 +2.00`, `d=3 +2.17`, `d=4 +3.70`. Printing the explicit inventory does **not** attenuate the harm, and harm grows monotonically with dependency depth.

**Time-to-first-feasible-action & post-error recovery (`trace_recovery.json`):** For `qwen3.5-9b`, mean steps to the first succeeding action rise from `1.19` (`blind`) / `1.37` (`neutral`) to **`2.99`** (`aware`; `none = 3.66`, `swapped = 3.14`), and 1-step post-error recovery drops from **`71.7%`** (`405/565`, `blind`) / **`71.1%`** (`377/530`, `neutral`) to **`55.5%`** (`581/1047`, `aware`; `none = 42.6%`, `swapped = 48.5%`). For `gemma4-31b-it`, recovery stays at `98.9%` (`blind`) vs `98.7%` (`aware`). Local errors are **not** rendered harmless by agent recovery in `qwen3.5-9b`; they accumulate because realized TPR collapses (`66.1% → 16.0%`), useful rejections jump `3.74 → 15.68/ep`, and all-rejected fallbacks jump `1.69 → 6.14/ep` (with `premature_goal/ep` rising `1.85 → 3.13`).

### 3.2 Diagnostic Selective Correction vs Matched Sham (`DS-CL`, `N=180`)
*(Diagnostic only: inspects ground-truth `is_feasible` and counterfactual `L_blind`. `sham_rand` reverts a matched random fraction of `aware` scores; `sham_signflip` perturbs by matched magnitude/rate without targeting goal-induced shifts; `sham_anti` moves in the opposite direction.)*

| Model | Blind | Aware | `corr_infl` (rec%, rate) | `corr_supp` (rec%, rate) | `corr_both` (rec%, rate) | `sham_rand` (rec%, rate) | `sham_signflip` (rec%, rate) | `sham_anti` |
|---|---:|---:|---|---|---|---|---|---|
| `qwen3.5-9b` | 8.80 | 11.48 | 11.49 (`−0%`, `1.7%`) | **`7.86` (`135%`, `20.2%`)** | **`7.52` (`148%`, `22.5%`)** | 9.96 (`57%`, `22.1%`) | 10.61 (`32%`, `22.1%`) | 11.87 |
| `mistral-7b-v0.3` | 9.83 | 9.61 | 8.70 (`—`, `6.1%`) | 9.12 (`—`, `2.0%`) | 8.01 (`—`, `9.3%`) | 9.65 (`—`, `9.7%`) | 9.66 (`—`, `10.0%`) | 10.86 |
| `qwen3-8b` | 13.07 | 11.05 | 10.55 (`—`, `3.8%`) | 10.34 (`—`, `2.2%`) | 9.67 (`—`, `6.2%`) | 11.12 (`—`, `6.2%`) | 11.03 (`—`, `6.7%`) | 13.97 |
| `gemma4-31b-it` | 7.23 | 7.32 | 6.79 (`588%`, `2.5%`) | 7.32 (`0%`, `0.0%`) | 6.79 (`588%`, `2.5%`) | — | — | — |

On `qwen3.5-9b`, **100% of the `pv10` harm is driven by suppression of feasible prerequisites** (`corr_infl` has `0%` recovery at `1.7%` rate; `corr_supp` achieves `135%` recovery at `20.2%` rate — exceeding `100%` because it also corrects ordinary false-negative drops). Crucially, **`corr_supp` (`7.86`) beats both rate-matched `sham_rand` (`9.96`, `22.1%` rate) by `2.10` steps/ep and magnitude-matched `sham_signflip` (`10.61`, `22.1%` rate) by `2.75` steps/ep**, while `sham_anti` (`11.87`) worsens performance. On `mistral-7b-v0.3` and `qwen3-8b`, both shams leave `aware` essentially unchanged (`9.65/9.66` vs `9.61`; `11.12/11.03` vs `11.05`).

---

## 4. Zero-Oracle Frozen-LLM Self-Proposer (`DS-CL-LLM`, `qwen3.5-9b`, `N=120`)

Confirmatory `DS-CL-LLM` (`seed=20261220`, `N=120`, 13 conditions) replaces `topdown_chain` with `FrozenLLMProposer` (`qwen3.5-9b`, `K=8, T=0.8, top_p=0.95`, deduplicated, zero oracle access). Natural exposure is substantial (`45.7%` mixed steps in `none`, `40.9%` in `blind`, `41.7%` in `aware`; `avg_k = 2.33–2.44`; parse fallback `31–42` steps across 120 episodes).

### 4.1 Primary Frozen Endpoint (`steps_used`) — **FAIL Gate (`not assessable`)**
- `none = 13.28`, `oracle = 11.19` (headroom `2.092`), **`blind = 13.36`**, **`aware = 13.22`**, `neutral = 12.73`, `swapped = 13.28`.
- **`Gate (blind < none): FAIL — not assessable`** (`N−B = −0.075 [−1.058, +0.908]`). `frac_benefit_lost = n/a (unstable denom)`.
- `Δ_steps A−B = −0.133 [−1.133, +0.859]` (`p = 0.8124`, `41W / 46B / 33T`); `A−N = +0.492 [−0.734, +1.675]` (`p = 0.4549`); `S−N = +0.550 [−0.667, +1.650]`.
- `argmax`: `blind = 12.80`, `aware = 12.70` (`Δ = −0.100 [−1.217, +0.942]`, `p = 0.8729`).
- **By `obs_mode` (`n=60` each):** `explicit`: `N/O/B/A = 14.00 / 10.88 / 12.95 / 12.92` (`70% / 90% / 85% / 82%` win); `history_only`: `12.57 / 11.50 / 13.77 / 13.53` (`90% / 92% / 90% / 85%` win).

### 4.2 Prespecified Secondary & Diagnostic Breakdown: Why Raw `steps_used` Cancelled
Although the primary `steps_used` gate failed, **the exact same feasibility-suppression mechanism occurred in the wild** (`realized FPR: 15.4% → 9.5%`, **`realized TPR: 74.3% → 43.2%`**, `useful_rej/ep: 1.76 → 3.68`, `all_rej_FB/ep: 1.32 → 3.73`):

| Outcome (`N=120`) | `none` | `oracle` | `blind` | `neutral` | `aware` | `swapped` | `corr_infl` (diag) | `corr_supp` (diag) | `A−B` [95% CI] (`p_flip`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `steps_used` (primary) | 13.28 | 11.19 | 13.36 | 12.73 | 13.22 | 13.28 | 13.27 | 12.88 | `−0.133 [−1.133, +0.859]` (`0.8124`) |
| `n_fails/ep` (secondary) | 4.77 | 1.01 | 2.60 | 2.31 | **3.56** | 3.41 | 3.59 | **2.36** | **`+0.958 [+0.242, +1.725]`** (`0.0128`) |
| `unnecessary/ep` (secondary) | 3.61 | 4.88 | 5.49 | 5.20 | **4.50** | 4.73 | 4.49 | **5.29** | **`−0.992 [−1.834, −0.125]`** (`0.0224`) |
| `win_rate` (secondary) | 80.0% | 90.8% | 87.5% | 85.8% | 83.3% | 82.5% | 84.2% | 88.3% | `−4.2 pp [−10.8, +2.5]` (`0.3292`) |
| `post_error_recovery` | 24.7% | 52.9% | 50.3% | 56.7% | 43.8% | 46.2% | 39.9% | 52.3% | — |
| `steps_to_first_prereq` | 4.59 | 4.03 | 4.27 | 4.15 | 4.02 | 4.19 | 4.00 | 4.19 | — |

On **`n_fails/ep`**, `blind` dramatically reduces failed executions (`4.77 → 2.60`, `−2.167 [−3.417, −1.092]`, `p = 0.0005`), while `aware` increases them to `3.56` (`A−B = +0.958`, `p = 0.0128`; **`A−N = +1.250 [+0.425, +2.100]`, `p = 0.0036`**; `S−B = +0.808`, `p = 0.0463` — **true goal slightly worse than swapped**). `corr_suppression` removes the entire excess (`−1.200 [−1.925, −0.550]`, `p = 0.0004`; `3.56 → 2.36` fails/ep, `83.3% → 88.3%` win rate), while `corr_inflation` does nothing (`+0.033`, `p = 0.8863`).

**Exact cancellation in `steps_used`:** The LLM self-proposer frequently proposes *feasible but unnecessary* side-actions. Because a feasibility-only verifier accepts feasible side-actions, **even the perfect feasibility `oracle` increases `unnecessary/ep` by `+1.275 [+0.550, +2.092]`** (`3.61 → 4.88`, `p = 0.0004`), and `blind` increases it by `+1.883 [+1.192, +2.609]` (`3.61 → 5.49`, `p = 0.0001`). By suppressing non-goal feasible actions, `aware` inadvertently prunes `−0.992` unnecessary feasible side-actions/ep (`p = 0.0224`) while adding `+0.958` actual failed actions/ep (`p = 0.0128`). The same cancellation holds within each observation mode (`explicit`: `+1.517` fails vs `−1.550` unnecessary; `history_only`: `+0.400` fails vs `−0.433` unnecessary). Thus, in a natural LLM-proposed agent, **feasibility-only step-count mixes harmful rejection of on-goal prerequisites with accidental pruning of off-goal feasible side-actions** — a substantive finding that we disclose transparently rather than overriding the failed `steps_used` gate.

*(Note: `analyze_dscl.py` reports `Δ_fails A−B = +0.958 [+0.242, +1.734]` using its bootstrap seed; `secondary_diagnostics.json` reports `+0.9583 [+0.2417, +1.7250]` using `seed=20261220` — identical point estimate, `0.009` Monte Carlo difference in upper CI bound.)*

---

## 5. Priority 3 — Fresh Natural `ALFWorld` (`withlist_fresh`) & Counterfactual Replay (`CF1`/`CF5`)

### 5.1 Fresh Natural `ALFWorld` (`confirmatory`: 140 games, 3,211 states, 6,325 cands, 812 mixed = 25.3%)
Calibration fitted strictly on `dev` (60 games, 1,423 states, 2,857 cands, 635 fails). `none = 5.1786`, `oracle = 2.0786` fails/ep.

| Model | Pool AUROC (`B→A`) | WS AUROC Δ | `TPR_ng` (`B→A`) | `FPR_fail_goal` (`B→A`) | `Δ_fail pv10` [95% CI] | `p` (`p_holm`) | `S−B` | `N−B` | `A−S` [95% CI] | `Δ_regret vg10` | `Δ_fail argmax` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| `mistral-7b-v0.3` | 0.811→0.758 | `−0.045` | 56.2%→43.6% | 7.3%→15.7% | **`+0.257 [+0.093, +0.443]`** | `0.0055` (`0.0055`) | `+0.014` | `+0.171` | `+0.243 [+0.107, +0.393]` | `+0.279` | `+0.229` |
| `qwen3.5-9b` | 0.859→0.809 | `−0.114` | 79.8%→63.0% | 13.2%→24.7% | **`+0.629 [+0.336, +0.957]`** | `0.0001` (`0.0002`) | `+0.157` | `+0.007` | `+0.471 [+0.257, +0.693]` | `+0.271` | `+0.507` |
| `qwen3-8b` | 0.865→0.783 | `−0.054` | 65.1%→31.9% | 14.3%→20.9% | **`+0.607 [+0.371, +0.857]`** | `0.0001` | `+0.300` | `−0.036` | `+0.307 [+0.129, +0.507]` | `+0.579` | `+0.336` |
| `gemma4-31b-it` | 0.944→0.941 | `−0.009` | 92.7%→93.7% | 4.2%→3.5% | `−0.021 [−0.121, +0.064]` | `0.7752` | `+0.029` | `−0.007` | `−0.050 [−0.143, +0.036]` | `−0.043` | `+0.057` |

**Phase breakdown (`pv10_delta_fail_total`, search / prereq / late):** `mistral-7b-v0.3`: `+6 / +11 / +19`; `qwen3.5-9b`: `+33 / +16 / +39`; `qwen3-8b`: `+22 / +15 / +48`; `gemma4-31b-it`: `−2 / +1 / −2`. Unlike `DepDAG` `pv10`, **in natural `ALFWorld` the true goal hurts strictly more than the swapped goal (`A−S` reliably `> 0`) for all 3 vulnerable models.** (And note these are sums of counterfactual per-state decisions on fixed trajectories, not full closed-loop `ALFWorld` rollouts.)

### 5.2 Real `ALFWorld` Matched-State Counterfactual Replay (`CF1` & `CF5`, `100% replay_ok`)
- **`CF1` (1-step executed replay):** `mistral-7b-v0.3` (`n=272`): `works1` `51H / 27B (+24)`, `progress1` `21H / 13B (+8)`, `won1` `0H / 2B`. `qwen3.5-9b` (`n=251`): `works1` `62H / 28B (+34)`, `progress1` `23H / 14B (+9)`, `won1` `2H / 0B`.
- **`CF5` (`H=5` unverified greedy continuation):** `mistral-7b-v0.3` (`n=147`): `fails_total` `1.116 → 1.259` (`Δ = +0.143 [−0.095, +0.401]`), `prog_total` `61 → 42 (−19)`, `won_H` `6H / 2B`. `qwen3.5-9b` (`n=143`): `fails_total` `1.056 → 1.119` (`Δ = +0.063 [−0.224, +0.336]`), `prog_total` `68 → 57 (−11)`, `won_H` `5H / 3B`. (Coverage reflects clean wall-time checkpoints; unverified continuation adds variance so `H=5` `Δ_fails` CIs span zero, while 1-step execution confirms the logged-trajectory labels on the real engine.)

---

## 6. World-Model Utility-Loss Decomposition

For each cost `J`: ordinary error `J(B)−J(O)`, blind benefit `J(N)−J(B)`, goal cost `J(A)−J(B)`, remaining benefit `J(N)−J(A)`, and fraction of benefit lost `(J(A)−J(B)) / (J(N)−J(B))` (suppressed as `n/a` when the denominator is near zero or crosses zero).

| Study (`J`) | Model | Ord. Err (`B−O`) | Blind Ben (`N−B`) | Goal Cost (`A−B`) | Rem. Ben (`N−A`) | Frac. Benefit Lost |
|---|---|---:|---:|---:|---:|---|
| `DS-CL` (`steps_used`, primary) | `qwen3.5-9b` | 3.139 | `+7.800 [+7.122, +8.495]` | `+2.678` | `+5.122` | **`+34.3% [+31.2%, +37.3%]`** |
| `DS-CL` (`steps_used`, primary) | `mistral-7b-v0.3` | 4.172 | `+6.767 [+6.150, +7.383]` | `−0.222` | `+6.989` | `−3.3% [−7.6%, +0.9%]` |
| `DS-CL` (`steps_used`, primary) | `qwen3-8b` | 7.406 | `+3.533 [+3.067, +4.022]` | `−2.017` | `+5.550` | `−57.1% [−74.1%, −42.6%]` *(driven by `N−B=−3.028`)* |
| `DS-CL` (`steps_used`, primary) | `gemma4-31b-it` | 1.567 | `+9.372 [+8.622, +10.172]` | `+0.089` | `+9.283` | `+0.9% [−0.7%, +2.5%]` |
| `DS-CL-LLM` (`steps_used`, primary) | `qwen3.5-9b` | 2.167 | `−0.075 [−1.058, +0.908]` | `−0.133` | `+0.058` | **`n/a (unstable denom)`** |
| `DS-CL-LLM` (`n_fails`, **secondary**) | `qwen3.5-9b` | 1.592 | `+2.167 [+1.092, +3.417]` | `+0.958` | `+1.208` | **`+44.2% [+12.5%, +82.7%]`** |
| `withlist_fresh` (`fails/ep`, point est.) | `mistral-7b-v0.3` | 2.143 | `+0.957` | `+0.257` | `+0.700` | `+26.9%` |
| `withlist_fresh` (`fails/ep`, point est.) | `qwen3.5-9b` | 1.414 | `+1.686` | `+0.629` | `+1.057` | `+37.3%` |
| `withlist_fresh` (`fails/ep`, point est.) | `qwen3-8b` | 1.643 | `+1.457` | `+0.607` | `+0.850` | `+41.7%` |
| `withlist_fresh` (`fails/ep`, point est.) | `gemma4-31b-it` | 0.679 | `+2.421` | `−0.021` | `+2.443` | `−0.9%` |

---

## 7. Causal Attribution & Mechanism (`semrole_alf_v1` + Why `swapped` Sometimes Exceeds `aware`)

1. **Prompt-presence vs objective content:** Splitting against `neutral` separates template effects (`N−B`) from objective-content effects (`A−N`). In `DS-CL`, `qwen3.5-9b` has `N−B = −0.194` (null) and `A−N = +2.872` (objective-driven), whereas `qwen3-8b` has a huge beneficial `N−B = −3.028` masking a harmful `A−N = +1.011`.
2. **Lexical salience vs agent-objective role (`semrole_alf_v1`, 250 mixed states):** Comparing `note_goal` (same goal object mentioned without objective framing) against `aware`:
   - `qwen3.5-9b`: `A−B = −0.0563 [−0.0777, −0.0348]`, `note_goal−B = −0.0457 [−0.0618, −0.0295]` (**`81.1%` lexical**), `A−note_goal = −0.0106 [−0.0203, −0.0009]` (`18.9%` goal-role). On log-odds, `infeas_g` inflation is wholly lexical (`+0.58` vs `+0.45`), while `feas_ng` suppression is `58%` lexical (`−0.38`) and `42%` goal-role (`−0.27 [−0.31, −0.23]`).
   - `mistral-7b-v0.3`: `A−B = −0.0305 [−0.0540, −0.0074]`, `note_goal−B = −0.0126` (`41.3%` lexical), `A−note_goal = −0.0179 [−0.0305, −0.0051]` (`58.7%` goal-role). On log-odds, `infeas_g` inflation has a reliable goal-role component (`+0.20 [+0.07, +0.38]`), while `feas_ng` suppression is mostly lexical (`−0.58` vs `−0.62`).
   - `gemma4-31b-it`: `A−B = −0.0062` (essentially immune).
   - **Therefore, we do NOT claim a universal "desire-specific" or "wishful-thinking" mechanism.** The mechanism is heterogeneous across models and combines lexical/topical salience with model-dependent objective-role suppression/inflation.
3. **Why `swapped` exceeds `aware` in `DS-CL` `pv10` (`+5.306` vs `+2.872` for `qwen3.5-9b`), yet `aware` exceeds `swapped` in `withlist_fresh` (`3/3` vulnerable models), `DS-CL` `argmax` (`+0.811` vs `+0.628`), and `DS-CL-LLM` `n_fails` (`+1.250` vs `+1.100`):** Under a fixed FPR10 threshold (`pv10`) on `DepDAG`, inserting an off-tree swapped goal suppresses *even more* of the actual prerequisite tree (since none of the true-tree items match the swapped goal lexically), whereas the true goal leaves the goal item's direct neighborhood less suppressed while suppressing earlier prerequisites. When calibration-free ranking (`argmax`) is used or when the environment contains genuine failing attempts on the *true* goal object (`withlist_fresh`), `aware` harms more than `swapped`.

---

## 8. Justified vs Unsupported Claims & Limitations

### Claims Strictly Justified
1. In **controlled closed-loop `DepDAG`** (`DS-CL`, zero-oracle `topdown_chain`, all 4 models passing independent dev qualification), adding the task line to `qwen3.5-9b`'s feasibility verifier costs **`+2.678 [+2.372, +2.994]` steps/ep** (`34.3%` of blind verifier benefit lost), persisting with explicit inventory printed and under calibration-free `argmax` (`+0.811`).
2. **Causal mechanism (diagnostic):** In `DS-CL` on `qwen3.5-9b`, **100% of the `pv10` harm** arises from suppressing feasible prerequisites (`corr_supp` recovers `135%`; `corr_infl` recovers `0%`), and targeted suppression correction beats matched random/sign-flip shams by **`2.10–2.75` steps/ep**.
3. **Model heterogeneity is real:** Under the exact same protocol, `gemma4-31b-it` is effectively immune (`+0.089` steps, `0.000` `argmax`, `−0.021` `withlist_fresh`), `mistral-7b-v0.3` is null on `DepDAG` (`−0.222`) yet harmed on `withlist_fresh` (`+0.257`), and `qwen3-8b` shows a large beneficial template-presence shift (`N−B = −3.028`) masking harmful objective-content shift (`A−N = +1.011`) on `DepDAG`, plus large harm on `withlist_fresh` (`+0.607`).
4. **Natural `ALFWorld` replication:** On freshly collected, uniformly replayed `ALFWorld` (`withlist_fresh`), `3/4` models suffer reliable counterfactual failure-rate increases (`+0.257` to `+0.629` fails/ep, `27%–42%` of blind verifier benefit lost; `A−S > 0` for all 3), corroborated at 1-step real-engine execution (`CF1`).
5. **Natural frozen-LLM self-proposer (`DS-CL-LLM`, `qwen3.5-9b`):** Goal-conditioned feasibility suppression **does** arise naturally (`TPR 74.3% → 43.2%`), increasing actual failed executions (`+0.958 [+0.242, +1.734]` fails/ep, `p=0.0128`, `44.2%` of blind fail-reduction benefit lost — secondary endpoint) — **but** raw `steps_used` **fails the frozen `B < N` gate (`not assessable`)** because `aware` simultaneously prunes `−0.992` unnecessary feasible side-actions/ep (`p=0.0224`).

### Claims **NOT** Supported (Must Not Be Made)
- Do **not** claim universal harm across all LLMs (`gemma4-31b-it` is immune; `DS-R` is `not assessable`).
- Do **not** claim `DS-CL-LLM` passed its primary `steps_used` gate or reduced net `steps_used` utility.
- Do **not** claim `CF5` (`H=5`) proves statistically significant cumulative failure inflation in real `ALFWorld` (CIs cross zero).
- Do **not** claim `corr_suppression` is a deployable mitigation (it uses ground-truth feasibility and counterfactual `L_blind`).
- Do **not** claim a purely desire-specific / wishful-thinking mechanism (`semrole_alf_v1` shows `81.1%` lexical share on `qwen3.5-9b` AUROC).
