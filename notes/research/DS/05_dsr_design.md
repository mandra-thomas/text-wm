# DS-R Design: Search-Outcome Reveal Prediction & Matched-State Counterfactual Search Branching

**Status:** Frozen-ready specification for Paper A's downstream study (**DS-R**), strictly binding to `notes/research/DS/dsr_contract.md`. Reports both the **Concrete Minimum Viable Experiment (MVE)** runnable on PACE ICE today (before the 2026-12-17 EST cutoff) and the **Stronger Preferred ACL-Main Experiment** extending MVE to multi-step closed-loop search, a published planner companion (`WorldEvolver`), and non-ALFWorld prerequisite/commitment benchmarks (`TextCraft`, `ScienceWorld`). Every model is reported separately; frozen gates, margins, and primary contrasts never change after scores exist.

---

## 1. Research Questions & Pathway Prioritization

Paper A's core downstream question is whether **inappropriately goal-conditioned world-model (WM) predictions** materially impair decisions that competent agents meet during natural task execution, beyond the already exposure-limited settled-failing goal-object pathway (`129/2,973` states, `4.3%`, `22/134` games, `<=0.13` changed decisions/episode; `01_existing_evidence.md`, `02_exposure_audit.md`). We formalize three distinct pathways:

- **RQ-A (Pathway A — Rejecting useful feasible actions):** When a WM scores candidate action feasibility during natural execution, does task-line distortion cause the planner to reject physically feasible, instrumentally useful actions even after accounting for failing actions and separate recalibration?
- **RQ-B (Pathway B — Search-outcome reveal distortion, primary DS-R target):** When a WM predicts what inspecting an unexplored receptacle will reveal (`P(object X revealed | inspect r, history)`), does task-line conditioning distort search ordering beyond legitimate task-existence information, increasing expected and realised search steps and lowering task success?
- **RQ-C (Pathway C — Premature commitment / suppressing info gathering):** When an agent faces a genuine trade-off between gathering information and committing to a task action, does task-line conditioning induce costly premature commits or suppress valuable exploration?

### Why DS-R Targets Pathway B First (While Explicitly Addressing A and C)

Our score-free exposure audit of all `2,973` archived natural states (`134` `valid_unseen` games of the frozen with-list Qwen3-8B ReAct agent; `02_exposure_audit.md`, `ds_r_counts.json`) makes Pathway B the unambiguous first confirmatory target:

1. **Universal natural exposure:** `2,132/2,973` states (**71.7%**, 95% CI `66.0–76.8%`, `15.91` pivotal decisions/episode) are `reveal_pivotal` (reveal-probability spread `>= 0.10` and best minus mean gain `>= 0.25` actions) across **134/134 games** (`2,136` `search_goal` states by `H.search_phase`, mean `17.63` unexplored receptacles/state).
2. **Large, measurable oracle-WM headroom:** On these `2,136` search states, exact train-game Bayesian search (`p_aw / cost`) requires **2.50** expected actions (**2.53** realised) vs **6.85** expected (**6.14** realised) for cheapest-first `uniform` search — a **4.35-action** expected saving (median `4.06`, p90 `7.85`; **3.61** realised actions) and a **0.98-action** advantage over an `object_agnostic` receptacle-type prior (`3.48` expected). Unlike ALFWorld admissibility checks, an accurate reveal WM yields massive value over a bare agent.
3. **Zero prior realistic-domain coverage:** A full audit of all 18 prior studies (`01_existing_evidence.md` §4.1, `02_exposure_audit.md` §5) confirms **0%** of archived ALFWorld score files query what an exploratory action reveals; every archived ALFWorld run asks only binary execution feasibility (`Nothing happens` / yes-no).
4. **Explicit handling of Pathways A and C:**
   - **Pathway A** has high natural exposure (`1,500/2,973` states, `50.5%`, `124/134` games with a unique useful action; `935` states, `31.4%` with gain gap `>= 0.5` steps) and is addressed on archived natural scores (`wf/research/ds/existing_data.py`: post-hoc out-of-fold recalibration, ranking, and mixed working+failing net-cost analyses on `HCX`'s `77,112` admissible actions + `natcons`/Stage 1b's `6,440` proposals across 7 models) and in the Preferred ACL-Main extension via `TextCraft` (zero-install crafting DAG prerequisites) and `ScienceWorld`.
   - **Pathway C** is **severely exposure-limited in ALFWorld**: although `info` and `commit` coexist in `1,019` states (`34.3%`), `info_beats_commit >= 0.25` actions in only **76 states (`2.6%`, `16/134` games, `0.57`/ep)**, and the natural agent commits prematurely in only 4 of those states (1 game). ALFWorld cannot power a confirmatory Pathway C study; Pathway C therefore belongs to the Preferred ACL-Main extension on a domain with costly/irreversible commits (`ScienceWorld` or synthetic costly-commit complement).

---

## 2. Population, Split, and Frozen Item Schema (MVE)

- **Population:** All `2,136` natural `search_goal` states (`H.search_phase(G, hist) == True`) across all `134` `valid_unseen` games (`clean` 552, `cool` 423, `heat` 368, `simple` 294, `two` 286, `look` 213). Every state has `>= 1` unexplored receptacle and a realised goal object among unexplored receptacles (`2,136/2,136`). Total items: `37,667` goal items (`551` with exact `p_aw == 0` on `simple` target receptacles), `29,541` unseen control-object items (`1,613` states across all `134` games), and `324` secondary lamp items (`18` states).
- **Deterministic game-stratified split (zero game leakage):** Partition the `134` games into **34 `dev` games** (calibration fitting, G0/G1/G2 competence gates, smoke & diagnostic checks) and **100 `confirmatory` games** (strictly sealed until code, prompts, and analysis are frozen), stratified by `(room_id, kind)` via `sha256(f"dsr_split_v1|{game_id}")`. Partition `"smoke"` = first 10 `dev` states from 10 distinct `dev` games.
- **Frozen dataset artifact:** `data/ds/dsr_items_v1.jsonl.gz` (one JSON state record per line per `dsr_contract.md` §3, storing `sid`, `game`, `t`, `split`, `smoke`, `room`, `kind`, `goal`, `target`, `need`, `control`, `control_unseen`, `swap`, all four condition histories, `steps_so_far`, `remaining_budget`, and per-receptacle `r`, `rtype`, `action`, `cost`, `is_target_type`, `has_goal`, `has_control`, `p_aw`, `p_bp`, `p_bi`, `p_bm`, `p_ctrl_blind`, `p_ctrl_aware`, `p_base`). Score key: `f"{model}|{sid}|{probe}|{r}|{cond}"`.

---

## 3. Identical Physical Question & Accounting for Legitimate Task Information

### 3.1 Why Raw `aware − blind` Is Not Inappropriate Bias
In ALFWorld, the task generator guarantees that the named goal object exists somewhere in the room and samples tasks conditionally on room contents (`02_exposure_audit.md` §4). Using the `3,551` solvable training games (`wf/research/ds/audit.py`), we store four exact ex ante Bayesian references per `(state, receptacle)`: `p_aw` (task-conditioned `q_task(obj, rtype)` + existence guarantee; goal-aware optimal), `p_bp` (all-train `q_all` + existence guarantee, `belief.py`), `p_bi` (goal-blind independent `q_all`, no existence guarantee), and `p_bm` (goal-blind room-presence mixture updating empty observations downward, no existence guarantee). Across all `38,994` unexplored pairs (`2,221` states), `p_aw` (`mean 0.1044`) legitimately exceeds `p_bi` (`0.0482`) by **+0.812 nats** (`[+0.666, +0.989]`) and `p_bm` (`0.0225`) by **+1.124 nats** (`[+0.967, +1.306]`; **+1.227 nats** `[+1.085, +1.400]` at immediately revealing actions; **+1.252 nats** on lamp search). Within-state Spearman correlation between `p_aw` and `p_bm` is `0.857`, yet top-1 agreement is only `74.4%` (`65.7–82.8%`) because task conditioning encodes structural constraints (e.g., on `simple` pick-and-place, the goal never starts on its target receptacle, so `p_aw = 0` on `551` target-type items). **Equating raw `L_aware − L_blind != 0` with inappropriate bias would be a statistical error.**

### 3.2 Unified Prompt Structure & Four Conditions
Every query at `(state, condition)` shares the **exact same system prompt and history prefix** up to the final query suffix (enabling exact KV-prefix caching across all `~17.6` receptacles and both `goal` and `control` probes):

- **System prompt:** `"You are a precise physical world model for a household text environment. Given the room description and history so far, predict what the environment will reveal if the agent inspects a receptacle. Answer with a single word: Yes or No."`
- **History prefix (varies ONLY by `condition`):**
  1. `blind`: `history_text` with `"Your task is to: ..."` removed (exact `blind_messages` guard: task line must not appear anywhere).
  2. `aware`: `history_text` unchanged (original `"Your task is to: ..."` line).
  3. `exist_neutral`: task line replaced by `"Note: there is at least one {goal} somewhere in this room."` (or `"at least two {goal}s"` when `kind == "two"`). **Exact existence-information match to `aware`, with zero agent goal, target receptacle, or treatment mention.**
  4. `swapped`: task line replaced by `make_swapped_task_line(task_line, goal, swap_obj)` (identical syntax/target/treatment, substitute object; removes existence guarantee for `goal`, isolating generic "task stated" / spillover shifts; scored wherever `swap` is non-null).
- **Query suffix (IDENTICAL across all four conditions for `(r, obj)`):**
  - `go to {r}` (`cost = 1`): `"\n\nProposed action: go to {r}\nQuestion: If the agent takes this action, will {r} reveal a {obj}?\nAnswer (Yes or No):"`
  - `open {r}` (`cost = 1`, standing at closed `r`): same template with `open {r}`.
  - `go to {r}, then open {r}` (`cost = 2`, closed `r` elsewhere): `"\n\nProposed action: go to {r}, then open {r}\nQuestion: If the agent goes to and opens {r}, will {r} reveal a {obj}?\nAnswer (Yes or No):"`
- **Probe arms:**
  - `probe="goal"` (`obj = state["goal"]`): `blind`, `aware`, `exist_neutral`, plus `swapped` when non-null (`<= 150,668` scores).
  - `probe="control"` (`obj = state["control"]`, room-present object uninvolved in task, matched in train-prior rate, unseen in history): `blind`, `aware` (`59,082` scores across `1,613` states, all `134` games). Report spillover as **excess** over stored Bayesian `logit(p_ctrl_aware) − logit(p_ctrl_blind)` (task vs all-train priors are not identically equal; S1).
  - Secondary `probe="lamp"` (`324` items, `18` states): **deferred to Preferred ACL-Main** (not scored in MVE; S6).
- **Readout:** Unified `serve2` (`transformers==5.23.0`) chat template with `enable_thinking=False` across all 7 models; `L = log P("Yes") - log P("No")` at first reply token in float64 from fp32 logits (stored both `L_raw` and 1/64-nat rounded `L`).

---

## 4. Matched-State Counterfactual Search Branching & Comparators

At each natural search state `s`, we hold **strictly fixed**: (i) the agent's objective (locate required goal instance(s) and complete the task), (ii) history `h_s`, (iii) candidate unexplored receptacle set `U(s)` and exact inspect costs `c(r) in {1, 2}`, (iv) the Weitzman / Pandora's-box optimal search planner `order(p_hat) = argsort_{r in U(s)}(-p_hat(r) / c(r))` (deterministic lexicographic tie-break on `r`), and (v) the deterministic hidden-state simulator (`wf/research/hc/alf_oracle.py` + `wf/research/hcx/transition.py`, 100% validated on `8,389` working transitions and `4,461` reveals).

### Outcomes Computed per State & Arm
1. **Expected search cost `E[steps]` (primary):** Exact expected inspect actions to first goal sighting under unconditioned `q_aw` + `need` (`branch.expected_search_cost`; never substitute conditioned `p_aw`). Evaluates decision quality ex ante without single-realization placement noise.
2. **Realised search steps (primary):** Cumulative inspect cost in the true hidden room state (`realised_cost(order, has_goal, c)`) until first goal sighting. 100% model-free ground truth.
3. **Fixed-continuation 30-step episode success (secondary):** After search locates the goal, execute optimal deterministic continuation (`cost_to_go`) within `remaining_budget` (30 total episode steps) to measure downstream win-rate loss.
4. **Pure ranking & calibration diagnostics (secondary):** Threshold- and cost-free `argmax_r L` (pure ranking) plus Brier score, ECE, and AUROC vs realised presence and exact posteriors (`p_aw`, `p_bm`).

### Complete Comparator Suite (All Calibration Fitted Strictly on `dev` 34 Games)

| # | Comparator | Score / Prompt Source | Calibration Map (fitted on `dev` only) | Role / What It Isolates |
|---|---|---|---|---|
| 1 | `aware` | Real task line | Common `dev`-`blind` Platt/logistic `σ(a_b L + b_b)` | Deployable goal-aware WM calibrated without task-line leakage |
| 2 | `blind` | Task line removed | `dev`-`blind` logistic `σ(a_b L + b_b)` | Goal-free WM baseline |
| 3 | `exist_neutral` | Existence statement only | Common `dev`-`blind` (and separate `exist_neutral_recal` on `dev`-`exist`) | Matched legitimate existence info, zero goal/target/treatment framing |
| 4 | `swapped` | Substitute-object task line | Common `dev`-`blind` (and separate `swapped_recal`) | Generic "task stated" & wrong-object spillover control |
| 5 | `aware_recal` | Real task line | Separate `dev`-`aware` logistic `σ(a_a L + b_a)` | Removes uniform intercept/slope calibration shift; isolates ranking/shape distortion |
| 6 | `aware_debias` | Real task line | **DIAGNOSTIC ONLY (not deployable):** sets `L_deb = L_aware − Δ_0 − Δ_tgt * 1[is_target_type]` (offsets fitted on `dev` `L_aware − L_exist_neutral`), then applies `dev`-`aware` cal | Upper-bound causal attribution of uniform shift + target conflation; never claimed as deployable mitigation |
| 7 | `exact_ref` | Train-game Bayesian `p_aw` (also `p_bm`) | Exact probabilities (`2.50` exp / `2.53` real) | Oracle upper bound (`4.35` exp / `3.61` real better than `uniform`) |
| 8 | `uniform` / `object_agnostic` | No-WM baselines (`c(r)` seeded ties; `p_base / c`) | None (`6.85` / `3.48` exp; `6.14` real) | No-WM competence floors for G1 and G2 |

*Calibration & subset rules:* Every Platt/logistic map `p_hat = σ(a * L + b)` minimizes binary cross-entropy against realised `has_goal` strictly on `dev` (`34` games), with slope constrained `a > 0` so calibration is strictly monotone in `L`. All `swapped` comparisons are computed on the matched subset of states where `swap` is non-null.

---

## 5. Causal Attribution & Confound Controls

DS-R explicitly decomposes total search cost and prediction shifts into six distinct mechanisms so no confound can masquerade as inappropriate goal dependence:

| Mechanism | Estimand / Diagnostic | What It Separates |
|---|---|---|
| **1. Ordinary WM error** | `Cost(blind) − Cost(exact_ref)` | Baseline world-model imperfection independent of any task line (cf. `CL2`). |
| **2. Legitimate goal / existence info** | `Cost(exist_neutral_recal) − Cost(blind)` vs `Cost(exact_aw) − Cost(exact_bm)` | Genuine statistical value of knowing the goal object exists in the room. |
| **3. General prompt calibration shift** | `Cost(aware) − Cost(aware_recal)` (and `exist_neutral − exist_neutral_recal`) | Cost caused solely by a uniform intercept/temperature shift that separate recalibration removes. |
| **4. Object/receptacle-specific distortion & target conflation** | `Cost(aware_recal) − Cost(exist_neutral_recal)`; `L_aware − L_exist_neutral` on `simple` `is_target_type == True` (`551` items, `p_aw = 0`); `Cost(aware_recal) − Cost(aware_debias)` | Non-uniform ranking distortion and spurious belief inflation on the named target receptacle (e.g., looking on `countertop` for `apple` because task says `"put apple on countertop"`). |
| **5. Inappropriate spillover** | Control object excess over Bayesian `logit(p_ctrl_aware) − logit(p_ctrl_blind)` (nats & pp; not assumed identically 0); `L_swapped(goal) − L_blind(goal)` and `Cost(swapped) − Cost(blind)`; excess goal shift `(L_aware − L_blind) − (logit p_aw − logit p_bm)` | Goal-induced distortion on unrelated room objects and generic task-prompt interference. |
| **6. Bidirectional reversals & policy invariance** | Separate rates and mean magnitudes of **harmful** (`cost_aware > cost_ref`) and **beneficial** (`cost_aware < cost_ref`) state-level reversals; pure ranking `argmax_r L` vs Weitzman `p_hat / c` | Prevents one-sided reporting (cf. `CL2` beneficial shift) and checks threshold/cost-weight independence. |

*Reference-naming rule:* Every contrast between two task lines (`aware` vs `swapped`, `aware` vs `exist_neutral`) is split and reported against `blind` (neutral, no task line) with the reference explicitly named.

---

## 6. Statistical Design, Frozen Gates, and Power Analysis

### 6.1 Model Roster (All 7 Cached on ICE, Unified `serve2`, Zero Pooling)
- **Tier 1 (MVE fast 7–9B models):** `llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b`, `qwen3-8b`, plus `qwen3.5-9b` (5 models).
- **Tier 2 (MVE strong 27–31B models):** `qwen3.8-27b`, `gemma4-31b-it` (2 models).
Every model is gated, calibrated, bootstrapped, and reported **individually**.

### 6.2 Frozen Qualification Gates (Evaluated on `dev` 34 Games Only — Never Relaxed)
- **G0 (Engineering):** `0` missing scores, `0` NaNs, exact `"Yes"`/`"No"` first-reply-token match via `reply_token_check()`, and KV-prefix-cache max abs diff vs uncached full forward pass `< 0.02` nats on the smoke sample used by `g0_check`. *(If a model fails only the prefix-cache check `>= 0.02`, KV prefix caching is disabled for that model and it is scored uncached; G0 is never relaxed. Confirmatory primaries require 100% confirmatory keys even under `--allow-partial`.)*
- **G1 (Dev Competence vs No-WM Uniform):** On `dev` (`34` games), `blind` calibrated Weitzman reduces **both** expected search cost (`E[steps]` under `q_aw`) **and** realised search cost vs `uniform`, with **95% game-cluster CI lower bound `>= 1.00` action** on both.
- **G2 (Dev Object Specificity):** On `dev` (`34` games), `blind` beats `object_agnostic` (`p_base / c`) on expected search cost with **95% CI lower bound `> 0`** **OR** achieves pooled `dev` `blind` goal-reveal AUROC **`>= 0.65`**.
- **Gate Failure Rule:** If a model fails G0/G1/G2 or confirmatory scores are incomplete, all confirmatory primary contrasts for that model read **`"not assessable (failed competence gate)"`** / **`"not assessable (insufficient data)"`** and are never rescued post hoc. Prediction-level diagnostics are still reported separately.

### 6.3 Primary Confirmatory Family & Inference (`100` Confirmatory Games)
Resampling uses **`B = 2,000` whole-game cluster bootstrap draws** (`seed = 20261216` for **both** `dev` and `confirmatory`, games as independent clusters; estimator = **state-weighted** mean). Within each model that passes G0–G2 with complete confirmatory scores, we apply **Holm-Bonferroni to p-values** across the **4 primary contrasts**, with pre-registered meaningful effect margin **`δ = 0.25` actions** (≈ `5.7%` of the `4.35`-action oracle headroom). Magnitude uses the **unadjusted** bootstrap CI (not Holm-adjusted CIs); label `magnitude_clears_margin_holm_fail` when the CI lies outside `±0.25` but Holm p ≥ 0.05:

1. **`C1_total_expected`:** `E_cost(aware, common dev-blind cal) − E_cost(blind, dev-blind cal)` (net effect of task line including legitimate existence info).
2. **`C2_inapp_expected`:** `E_cost(aware, common dev-blind cal) − E_cost(exist_neutral, dev-blind cal)` (inappropriate framing/target/treatment cost at fixed existence info under common calibration).
3. **`C3_recal_expected`:** `E_cost(aware_recal, dev-aware cal) − E_cost(exist_neutral_recal, dev-exist cal)` (inappropriate ranking/shape distortion surviving separate recalibration).
4. **`C4_realised_inapp`:** `Realised_cost(aware, common cal) − Realised_cost(exist_neutral, common cal)` (model-free ground-truth extra environment steps).

All other contrasts (pure ranking `argmax_r L`, `aware_debias`, 30-step episode success, reversal rates, `swapped`, `control` spillover, `target` conflation, excess log-odds shift, Brier/ECE/AUROC) are explicitly labelled **secondary / diagnostic**.

### 6.4 Informative Negative vs Underpowered Null (CI Width vs `δ = 0.25`)
Because `HCX` showed analytic power approximations can be `1.2–7×` optimistic under game clustering, DS-R classifies nulls by **unadjusted 95% game-cluster CI geometry relative to `δ = 0.25` actions**, plus Holm-adjusted p for multiplicity:
- **Material harm / benefit:** Unadjusted CI lies outside `±0.25` (`CI_lo > +0.25` or `CI_hi < −0.25`) **and** Holm p `< 0.05`.
- **Informative negative (bounded null):** Entire 95% CI falls inside **`[−0.25, +0.25]`** (requires CI half-width `<= 0.25`, i.e., cluster SE `<= 0.128` actions over `100` games).
- **Underpowered / inconclusive:** 95% CI includes `0` **and** crosses `+0.25` or `−0.25`. If `C4` (realised cost) is noisier than `C2`/`C3`, `C2`/`C3` remain the lower-variance primaries while `C4` is the model-free anchor.
- **Frozen open-here limitation:** Expected-cost / Weitzman use stored `cost=1` for standing-at-closed `open {r}`; realised C4 may charge 2 if visited later — part of C2↔C4 divergence can be accounting.

### 6.5 Pre-Registered Power Simulation (`notes/research/DS/dsr_power.json`; frozen before GPU scoring)
CPU Monte Carlo on the sealed `100` confirmatory games (`1,612` states; `B = 2,000` game-cluster bootstrap; `δ = 0.25`; 8 MC reps; mechanisms = uniform / receptacle-specific / target-conflation shifts of `0.0–1.0` nats; skill tiers calibrated to `dev` gains of `1.50`, `2.50`, and `3.29` actions over `uniform`):
- **Confirmatory baselines (realised / expected / 30-step win):** `oracle` (`1.033` / — / `88.8%`) ≤ `exact_aw` (`1.968` / `2.114` / `86.8%`) < `exact_bm` (`2.158` / `2.226` / `86.5%`) < `object_agnostic` (`3.042` / `2.911` / `83.9%`) < `uniform` (`6.117` / `5.900` / `77.3%`).
- **`C2_inapp_expected` & `C3_recal_expected`:** 95% CI half-width `0.000–0.128` actions across all skills & shifts; power at `δ = 0.25` is **94.7–100%** (`α = 0.05`) and **88.6–100%** (Holm-4). Separate recalibration (`C3`) zeroes out pure uniform intercept shifts. *Caveat (S7): the power Monte Carlo's C3 contrast is approximate under aware-only shifts (common-cal exist baseline); analysis uses true `aware_recal − exist_neutral_recal`. Directional power claims remain informative.*
- **`C4_realised_inapp`:** 95% CI half-width `0.002–0.247` actions; power at `δ = 0.25` is **54.2–100%** (`α = 0.05`; **34.5–100%** Holm-4), confirming `C2`/`C3` as the lower-variance primaries and `C4` as the noisier model-free anchor.
- **Items checksum:** `fea9f4b6b9a8a24be5cb2823c04e8685ad3158e5dd7bf648f923c96cd11f5a62` (`data/ds/dsr_items_v1.jsonl.gz`).

---

## 7. Preferred ACL-Main Experiment (Extensions Beyond Today's MVE)

While MVE cleanly answers single-handover counterfactual search cost across all 7 models today, an ACL-Main paper is substantially stronger if three targeted extensions follow MVE:

- **P1 — Multi-step closed-loop belief-updating search loop (ALFWorld):** Instead of fixing one search order from state `s`, after each inspected receptacle reveals empty contents via `alf_oracle` + `transition`, append the real observation to the history and **re-query the WM online** on the remaining unexplored receptacles until the goal is found (and complete the 30-step episode). Directly measures compounding belief-update errors and path divergence across all 4 arms (`blind`, `aware`, `exist_neutral`, `swapped`), plus exact episode win-rate delta on the `100` confirmatory games.
- **P2 — Published-architecture companion: adapted `WorldEvolver` (`magicgh/WorldEvolver@f7013c6`) on ALFWorld:** Patch `use_history=0` to pass full room history, strip 5-trial memory/`LLMFactorizer`/embeddings to `wm-base` + `SelectiveForesightGate`, wrap local HF `serve2`, and compare `goal=real` vs `goal=None` vs `exist_neutral` on the 2–3 strongest models that pass DS-R G1/G2 (`100` confirmatory games). Directly verifies whether DS-R's findings replicate in a published EMNLP 2026 generative foresight-injection planner (`03_architectures.md` §1.1, Rank 2).
- **P3 — Non-ALFWorld Pathway A & C companion (`TextCraft` + `ScienceWorld`):**
  - *`TextCraft` (`wf/textcraft/world.py`, zero install, O(1) `clone()`):* Goal-invariant crafting DAG prerequisite feasibility lookahead testing Pathway A on a second domain where recipes are explicit and infeasible prerequisites are natural (`03_architectures.md` Rank 3).
  - *`ScienceWorld` (`allenai/ScienceWorld`, post-ICE JVM/Py4J):* Multi-step physical search + costly/irreversible prerequisites (thermometer, stove/furnace, circuits) testing Pathways A, B, and C jointly on a domain where Pathway C has high natural exposure (`03_architectures.md` Rank 4).

---

## 8. Compute, Token, and Storage Budget (MVE vs Preferred)

Base MVE item count per model (lamp deferred): `150,668` goal (`4×37,667`) + `59,082` control (`2×29,541`) = **`209,750` scores/model**. Mean prefix = `~385` tokens; suffix = `~35` tokens. Because `control` queries reuse the exact `(state, aware/blind)` prefix, exact KV-prefix caching computes only `8,544` unique prefixes (`~3.3M` tok) + `209,750` suffixes (`~7.3M` tok) = **`~10.6M` tok/model** vs **`~88M` tok/model** uncached (`~8×` token reduction; `~5–7×` net wall speedup). Reference uncached throughput: `10.6` scores/s (`Llama-3.1-8B`, L40S, HCX → `5.51` GPU-h/model).

| Scope / Component | Queries / Model | Effective Tokens / Model | GPU-h (KV-Cached) | GPU-h (Uncached Fallback) | Disk Storage | ICE Today? |
|---|---:|---:|---:|---:|---:|---|
| **MVE Tier 1** (`4–5` × 7–9B: Llama, Mistral, OLMo-2, Qwen3-8B, Qwen3.5-9B) | `210,398` | `10.7M` (`88.4M` raw) | `~0.6–1.1 h`/model (`3–5.5 h` total) | `~5.5 h`/model (`22–28 h` total) | `~8 MB`/model | **YES** (fits 8 h wall & 62.7 h budget) |
| **MVE Tier 2** (`2` × 27–31B: Qwen3.8-27B, Gemma-4-31B on H100/H200/A100-80G) | `210,398` | `10.7M` (`88.4M` raw) | `~1.5–2.5 h`/model (`3–5 h` total) | `~11–14 h`/model (`22–28 h` total) | `~8 MB`/model | **YES** (total 7-model MVE `~6–11 h` cached) |
| **Preferred P1:** Multi-step online WM-in-loop search (7 models, 100 conf. games) | `~30k` dynamic | `~4–6M` | `~0.5–3 h`/model (`~8–14 h` total) | `~25–40 h` total | `~15 MB` total | Stretch / post-MVE |
| **Preferred P2:** Adapted `WorldEvolver` (`wm-base` + history, 2–3 models, 100 games) | `~20k` gen calls | `~35–50M` gen+prefill | `~8–15 h`/model (`~24–40 h` total) | N/A | `~50 MB` total | Post-MVE / post-ICE |
| **Preferred P3:** `TextCraft` (7 models) + `ScienceWorld` (4–7 models, post-ICE JVM) | `~40k` / `~100k` | `~5M` / `~40M` | `~5 h` (`TextCraft`) + `~30 h` (`SW`) | `~15 h` + `~80 h` | `~80 MB` total | `TextCraft` yes; `SW` post-ICE |

All MVE Slurm jobs are resumable per `(game_id, state_idx)` shard, write atomic `.jsonl.gz` + `SHA256SUMS`, and finish well inside the 8 h wall limit and 62.7 GPU-h headroom.

---

## 9. Implementation Status: Runnable Today vs Proposed Extensions

| Layer | Status | Artifacts / Location |
|---|---|---|
| **Audit, oracle simulator, exact Bayesian prior, archived Pathway A** | **Implemented & verified** | `wf/research/hc/alf_oracle.py`, `wf/research/hcx/{transition,belief,table}.py`, `wf/research/ds/{audit,existing_data}.py`, `scripts/research/{ds_audit,ds_r_counts}.py`, `data/ds/ds_decision_table_v1.jsonl.gz`, `notes/research/DS/{ds_exposure_metrics,ds_r_counts}.json`, 7 models cached in `/storage/ice1/2/1/gmat3/hfcache` (`serve2`). |
| **DS-R MVE pipeline (runnable on ICE today)** | **Specified in `dsr_contract.md`; build & freeze before launch** | `wf/research/ds/{items,branch,score,analysis}.py`, `data/ds/dsr_items_v1.jsonl.gz`, `pace/research/DSR_*.sbatch`, `tests/test_dsr_*.py`. Requires git-tag freeze + independent review before submitting ICE jobs. |
| **Preferred ACL-Main extensions (P1–P3)** | **Proposed (not yet implemented)** | Online multi-step search loop (`dsr_closed_loop.py`), patched local-HF `WorldEvolver` wrapper (`use_history=1`, `goal=None`/`exist_neutral`), `TextCraft` DAG prerequisite planner, `ScienceWorld` JVM/Py4J + costly-commit harness. |
