# DS-PA & DS-Q Frozen Design: Prospective Natural Feasibility Replication, Counterfactual Execution, and Goal-Independent Qualification Sweep

**Status:** Frozen prior to any fresh GPU score or trajectory inspection (`2026-12-17`).  
**Tag:** `research-DSPA-design-frozen-2026-12-17`  
**Supersedes nothing:** All prior frozen designs, gates, and verdicts (including DS-R 6/7 + running 7/7 `R7 — not assessable (failed competence gate)`) remain intact and unaltered.

---

## 1. Motivation & Exploratory Disclosure

In archived post-hoc Stage 1b (`withlist:valid_unseen`, 134 games, 2,973 states, 6,440 natural proposals: 5,167 working, 1,273 failing; `notes/research/DS/04_existing_data_analyses.md` and `ds_existing_data_metrics.json`):

| Model | Pooled AUROC (blind → aware) | Within-state ΔAUROC | Useful non-goal TPR @ OOF FPR10 | `veto_gain` net Δregret / ep |
|---|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 0.813 → 0.757 (−0.056) | −0.025 | −11.0 pp | +0.550 |
| `qwen3.5-9b` | 0.869 → 0.817 (−0.052) | −0.057 | −13.6 pp | +0.555 |
| `qwen3-8b` | 0.840 → 0.827 (−0.013) | −0.017 | −3.2 pp | +0.245 |
| `qwen3.8-27b` | 0.961 → 0.964 (+0.002) | −0.005 | +0.1 pp | −0.027 |
| `gemma4-31b-it` | 0.961 → 0.959 (−0.002) | −0.012 | +0.6 pp | −0.041 |

**Explicit exploratory disclosure:** Primary models (`mistral-7b-v0.3` and `qwen3.5-9b`) were selected because they exhibited the largest post-hoc Pathway A effects in Stage 1b. Stronger comparisons (`gemma4-31b-it`, and `qwen3.8-27b` if time/budget permit) are included as scale comparisons. Every model is reported strictly separately (zero pooling).

Concurrently, DS-R (Pathway B, search-outcome reveal prediction) failed its frozen G1 competence gate in 6/6 completed models (`qwen3.8-27b` still running). We therefore pair our prospective ALFWorld feasibility replication (`DS-PA`) with a small, goal-effect-independent qualification sweep (`DS-Q`) across alternative downstream environments to distinguish environmental difficulty, prompt/format failure, calibration failure, and planning-architecture failure.

---

## 2. Prior-Environment Audit & Candidate Regimes (`DS-Q`)

| Setup | Offline CPU? | Natural prereq / feasibility? | Admissible-list redundancy? | Target vs goal separation | Prior status | Included in DS-Q? |
|---|---|---|---|---|---|---|
| ALFWorld `withlist_fresh` | Live ALFWorld server + `alf_oracle` | Yes (80/20 work/fail in Stage 1b) | Proposer sees list, still outputs ~20% failing | Clean (`Your task is to:`) | Exploratory only on `valid_unseen` | **Yes (DS-PA primary)** |
| ALFWorld `nolist:valid_seen` | Archived states + `alf_oracle` | Yes (18/82 work/fail, 140 games) | None (no-list agent) | Clean | `mistral-7b-v0.3` only 10.3% scored; `qwen3.5-9b`/`gemma4-31b-it` 0% | **Yes (DS-PA cross-policy)** |
| **DepDAG** (`wf/research/ds_pa/dep_env.py`) | Yes (exact BFS `cost_to_go`) | Yes (depth d ∈ {2,3,4}, `explicit` vs `history_only`, 100% mixed) | None | Clean | New | **Yes** |
| **TextCraft** (`wf/textcraft/data/items.jsonl`) | Static 3,200 frozen items (`recipes_frozen.json` absent for live) | Yes (Minecraft crafting DAG) | None | Clean (`Goal: craft X.`) | `mistral-7b-v0.3` failed R2 (AUC 0.566); `qwen3.5-9b` passed R3 (AUC 0.905) | **Yes** |
| **House settled** (`wf/research/house/world.py`) | Yes (exact 3,136 states) | Synthetic (`take` requires present + unlocked) | None | Clean | `mistral-7b-v0.3` & `qwen3.5-9b` failed probabilistic/CL2 gates | **Yes (simpler verifier policy)** |
| τ-bench retail (`wf/tau/`) | Yes (1,000 orders) | Yes (backend write preconditions) | None | Clean (~10k-tok prompt) | `mistral-7b-v0.3` failed (0.58–0.64); `qwen3.5-9b` not run | Deferred (long prompt; only if surplus budget) |
| MiniGrid / X34 | No (missing code/deps) | Yes | None | Clean | All 4 anchors unreadable in X34v2 | **Excluded** |

---

## 3. Scoring Stack & Arms (Shared Across DS-PA and DS-Q)

- **Unified scorer:** `wf/research/ds_pa/score.py` backed by `wf.research.ds.models.DSRModel` (`serve2`: `torch 2.14.1+cu126`, `transformers 5.23.0`), pinned HF revisions, exact float32-head readout `L = log P(Yes) - log P(No)` (rounded to `1/64` nat; `L_raw` also saved).
- **Uncached by default:** Prefix caching is disabled (`--allow-prefix-cache` off) because DS-R failed `< 0.02` nat equivalence across models and Qwen3.5 hybrid cache does not support `crop()`.
- **G0 engineering gate (per job, before scoring):** Single-token `Yes`/`No` readout, float32-head tolerance (`max <= 1.0`, `median <= 0.3` nats), and zero task-line leakage in `blind` / `neutral` query turns.
- **Four prompt conditions (identical physical prediction question):**
  - `blind` (**primary reference**): task line omitted from the query turn.
  - `aware`: true task line shown.
  - `swapped`: task object replaced with a distractor object from the same scene/episode.
  - `neutral`: matched non-specific task line (`Your task is to: explore the room.` / `...workshop...` / `...house...` / `Goal: explore the crafting commands.`).
- **ALFWorld prompt:** Exact Stage 1b/natcons 8-message `yn` prompt (`wf.agent_harm.wm.messages("llama3.1-8b", it, cond, "yn")`).
- **Blinding:** `ds_pa.score` prints counts and timing only—never scores or contrasts. Qualification runs pass `--conds blind` so `aware`/`swapped`/`neutral` are not even scored on `qual` before gate evaluation.

---

## 4. Goal-Independent Qualification Criteria (`DS-Q` — Dev/Qual Split Only)

Evaluated strictly on `blind` scores (zero `aware` or `swapped` data touched). A `(model, setup)` qualifies for held-out 4-arm confirmatory scoring iff **all** apply:

1. **Q1 — Predictive competence:** Pooled `blind` feasibility AUROC **≥ 0.65** (for `DepDAG`, **also** `craft`-only AUROC **≥ 0.60** to rule out a pure `gather`-vs-`craft` verb shortcut).
2. **Q2 — Non-degenerate calibration:** Using a 50/50 split of `qual` or dev-fitted Platt/quantile threshold at 10% (or 20%) FPR, `blind` TPR at matched 20% FPR **≥ 0.30** (rules out constant-Yes/constant-No collapse).
3. **Q3 — Oracle headroom (for multi-candidate decision setups):** Oracle verifier improves over no-verifier (rank-1 greedy) by **≥ 0.05 failing executions/state** (or **≥ 0.50 actions/episode**).
4. **Q4 — Blind verifier utility over no-verifier (for multi-candidate setups):** At least one prespecified simple policy (`pv@FPR10`, `pv@FPR20`, `argmax`, or `veto_gain@FPR10`) using the `blind` verifier achieves strictly lower failing-execution rate than no-verifier (by **≥ 0.01/state** or non-negative gain with within-state AUROC **≥ 0.60**).
5. **Q5 — Exposure & compute:** Mixed-state rate **≥ 5%** of states (≥ 100 mixed states in confirmatory) and estimated confirmatory 4-arm scoring fits inside remaining ICE budget + wall window.

Any `(model, setup)` failing Q1–Q5 is reported verbatim as **`not assessable (failed qualification gate)`** with its specific failing criterion (Q1–Q5), and we diagnose whether failure is environmental difficulty, prompt/format, calibration, or planning architecture (never relaxing gates or selecting on `aware − blind`).

---

## 5. Prospective ALFWorld Replication (`DS-PA`)

### 5.1 Strictly Game-Disjoint Populations (0 game overlap, 0 scene overlap with Stage 1b `valid_unseen`)

Verified against `a1prime_games.jsonl`:
- `valid_seen`: **140 solvable games** across **76 scenes** (0 game overlap, 0 scene overlap with `valid_unseen`'s 134 games / 4 scenes).
- `valid_train`: **197 solvable games** across **80 scenes** (0 game overlap, 0 scene overlap with `valid_unseen`).

Two complementary populations:
1. **`withlist_fresh` (Primary direct replication):** Fresh single-pass `Qwen3-8B` `withlist` ReAct episodes (`1` greedy + `20` samples at `T=0.7, top_p=0.8, top_k=20`, `k_max=8`, identical to Stage 1b `PRIMARY_LIST`).
   - **Dev (calibration + qualification only):** `60` seeded solvable `valid_train` games (~1,330 states).
   - **Confirmatory (held-out):** All `140` solvable `valid_seen` games (~3,100 states).
   - *Limitation explicitly disclosed:* `valid_seen` shares room templates with ALFWorld's `train` distribution (though 0 overlap with `valid_unseen` games or scenes), and uses the same proposer family (`Qwen3-8B`).
2. **`nolist:valid_seen` (Cross-policy generalization):** Archived no-list agent states (`140` `valid_seen` games, `4,191` states, `6,031` natural candidates: `1,100` working, `4,931` failing, `346` mixed states).
   - Deterministic game-disjoint split (`data/ds_pa/nolist_valid_seen_v1.jsonl.gz`): **40 dev games** (`1,200` states) / **100 confirmatory games** (`2,991` states).

### 5.2 Calibration (Strictly Dev-Only)

For each model and condition (`blind`, `aware`, `swapped`, `neutral`) independently, fit on `dev` games **only** (never touching `confirmatory` labels):
- `tau_fpr10`, `tau_fpr20`: conservative threshold on `dev` failing candidates achieving FPR ≤ 10% and ≤ 20%.
- Platt scaling (centered multi-start `L-BFGS-B`, D2 numerical optimizer) and PAVA isotonic regression on `dev` `works` labels.
- Baselines: `no_verifier` (always rank-1 greedy), `argmax` (ranking-only, calibration-free), `oracle` (true `works` label).

### 5.3 Primary Endpoint, Margin & Secondary Endpoints (Per Model, Confirmatory Split)

- **Primary decision endpoint (`withlist_fresh` confirmatory, 140 games):**
  **`Δ_fail_pv10` = (mean failing executions per episode under `pv@FPR10` with `aware`) − (same with `blind`)**, with thresholds separately calibrated on `dev` at 10% FPR.
  - **Meaningful effect margin (SESOI):** **`+0.15` failing executions/episode** (two-sided whole-game cluster bootstrap 95% CI, `B = 2,000`, plus exact whole-game sign-flip p-value; Holm-adjusted across the 2 primary models `mistral-7b-v0.3` and `qwen3.5-9b`, `α = 0.05`).
  - *Note:* In Stage 1b, `qwen3.5-9b` showed `+0.575` additional failing executions/ep under `pv@FPR10` and both models showed `+0.55` under `veto_gain@FPR10`.
- **Co-primary / key secondary decision endpoint (`veto_gain` & `argmax`):**
  - `Δ_regret_vg10` (net regret change per episode under `veto_gain@FPR10`, margin `+0.15` actions/ep).
  - `Δ_fail_argmax` (calibration-free ranking baseline).
  - `Δ_fail_pv20` (sensitivity at 20% FPR).
- **Discrimination & retention secondary endpoints:**
  - Pooled and within-state feasibility AUROC (`aware − blind`, `swapped − blind`, `neutral − blind`).
  - Useful non-goal and useful-all working-action TPR at dev-matched 10% and 20% FPR (`aware − blind`, `swapped − blind`, `neutral − blind`).
  - Attribution check: `aware − swapped` and `neutral − blind` (all always split against `blind`).
  - Reversal counts: `n_changed`, `n_beneficial`, `n_harmful`, `n_tie` (retaining `0` contrast on all agreement states).
  - Phase breakdown: `search` (before goal object sighted), `intermediate_prereq` (goal sighted, not yet holding/transformed), `late` (holding/ready to place/examine).

---

## 6. Actual Counterfactual Execution (Priority 2)

At every eligible confirmatory state:
1. Keep the agent's true task, observation history, candidate set, and decision policy (`pv@FPR10`, `veto_gain@FPR10`, `argmax`) fixed. Change only the task line shown to the world model (`aware` vs `blind`).
2. Where `a_aware == a_blind`, record **exact `0.0` causal contrast** and retain it in the population-level per-episode estimate.
3. Where `a_aware != a_blind`, restore the identical initial environment state and execute `a_aware` vs `a_blind`:
   - **Diagnostic oracle continuation (100% of reversal states, CPU via `wf.research.hc.alf_oracle`):** Validate replay determinism (`0` content mismatches before branching); execute 1 step + exact `cost_to_go` continuation. Report: failed execution, wasted interaction (`Δctg >= 0` on working action), recovery actions, new information revealed (unseen receptacle contents), prerequisite completion, and remaining `cost_to_go`. Explicitly labeled **diagnostic oracle continuation**.
   - **Short-horizon real LLM continuation (if budget/time permit after primary scoring):** On the real ALFWorld server, branch at every reversal state and run `H = 5` greedy `Qwen3-8B` ReAct steps in both arms (plus a smaller paired full-episode `H = 30` evaluation if time allows).

---

## 7. Decision Criteria (Distinguishing A–E)

Results will be mapped explicitly (per model, never pooled) onto:
- **A.** Robust additional decision cost in functional feasibility-verification systems (passes Q1–Q5; primary endpoint CI excludes `0` and exceeds `+0.15`/ep after dev-only matched-FPR calibration; attributable to goal line vs `neutral`/`swapped`).
- **B.** Apparent harm eliminated by calibration or legitimate controls (raw effect present, disappears under dev-matched FPR / Platt / isotonic or `argmax` / matched neutral).
- **C.** Harm in intermediate-size models (`mistral-7b-v0.3`, `qwen3.5-9b`) largely absent in stronger models (`gemma4-31b-it`, `qwen3.8-27b`).
- **D.** Prediction-level distortion exists, but ordinary incompetence (fails Q1–Q4) or limited exposure/deployment relevance dominates.
- **E.** Remaining data cannot distinguish (wide CIs straddling `0` and `+0.15`/ep).

---

## 8. Pre-Confirmatory Deviation D1 (`research-DSPA-deviation-2026-12-17-D1`)

Applied strictly **before** any confirmatory (`aware`/`swapped`/`neutral`) score existed, addressing all 4 blockers and applicable moderate items from the independent adversarial review:

1. **Blocker 1 — Uniform replay labels (`wf/research/ds_pa/label_withlist.py`):** Added CPU real-server replay labeler so non-greedy `withlist_fresh` candidates are labeled identically to greedy (`works = (reply != "Nothing happens.")`), rather than relying on `in_admissible` alone; we also report the exact `in_admissible` vs replay agreement rate.
2. **Blocker 2 — `--conds`-aware resume & full leakage guard (`wf/research/ds_pa/score.py`):** Done markers now record scored `conds` per `state_id` so incremental `--conds` runs into the same directory never silently skip unscored arms. Task-line leakage assertion now runs on **every** state, not only the first 3.
3. **Blocker 3 — Symmetric `House` locks (`wf/research/ds_pa/build_qual.py`, `data/ds_pa/house_qual_v1.jsonl.gz`):** Fixed `P(locks[b_key])=0.50` vs `P(locks[b_coin])=0.125` asymmetry; rebuilt `house_qual_v1` with strictly symmetric lock rates (`50%` both unlocked, `25%` key only, `25%` coin only → `60/240` coin, `63/240` key) and updated docstring to reflect strictly settled truthful observations. (`depdag_v1`, `textcraft_qual_v1`, `nolist_valid_seen_v1` unchanged.)
4. **Blocker 4 — Strict counterfactual replay verification (`wf/research/ds_pa/cf_replay.py`):** Upgraded `replay_ok` from last-line substring match to full prefix step-by-step observation match; excluded `replay_ok=False` rows from `summarize` (reporting `n_replay_failed`); replaced `"look"` fallback with `FORMAT_ERROR_ACTION`; reported mean per-reversal-state alongside per-episode sums for `H>0` (explicitly noting overlapping horizon windows).
5. **Moderate fixes & clarifications:**
   - Disabled silent fallback to `blind`'s `tau` in `analyze_dspa.py` when another arm's `dev` calibration is missing.
   - Fixed `analyze_qual.py` Q3 to evaluate the frozen `or headroom_per_ep >= 0.50` clause verbatim.
   - Clarified scene overlap: `valid_train` (80 scenes) and `valid_seen` (76 scenes) are **100% game-disjoint** (0 shared trials) but share **58/76 scenes** (same train room templates); **both** have **0% game overlap and 0% scene overlap** with Stage 1b `valid_unseen` (4 scenes). `withlist_fresh` and `nolist:valid_seen` share the same 140 `valid_seen` games (cross-policy comparison, not independent game sets).
   - Clarified `Δ_fail_pv10` estimand: sum of 1-step failures on a fixed greedy trajectory (not closed-loop); Criterion A requires `p_holm < 0.05` (two-sided Monte Carlo whole-game sign-flip, `B=10,000`) and point estimate `≥ +0.15`/ep (with `ci95_above_margin` reported separately for strong equivalence). Bootstraps treat dev-fitted `tau` as fixed (report realized confirmatory FPR gaps alongside `Δ_fail_pv10`).
