# DS-10: Closed-Loop DepDAG Design (`DS-CL`, Priority 1 + Priority 2)

**Status:** Frozen prior to any `DS-CL` held-out episode execution (`seed = 20261218`, strictly disjoint from `depdag_v1` `seed = 20261217`).
**Tag:** `research-DSPA-deviation-2026-12-17-D3`.

## 1. Research Question & Exploratory Selection Disclosure
> **Does inappropriate task-conditioned feasibility prediction increase actual closed-loop task-execution cost when the world model provides demonstrably useful information to the agent?**

**Exploratory selection disclosure:** `qwen3.5-9b` is designated the **primary prospective model** because in the prior offline `DepDAG` wave (`notes/research/DS/dsq_depdag/report.md`, `seed = 20261217`), it passed all frozen goal-independent qualification gates (AUROC `0.919`, `craft`-only `0.905`) and exhibited large goal-induced offline harm (`Δ_fail_pv10 = +0.507 [+0.333, +0.680]`, `p_holm = 0.0002`, `neutral − blind = −0.053`). All `DS-CL` confirmatory episodes are freshly generated with an independent seed (`20261218`). Three comparison models — `mistral-7b-v0.3`, `qwen3-8b` (which *improved* offline under `aware` via a `neutral − blind = −0.407` framing shift), and `gemma4-31b-it` (AUROC `1.000`, resistant via wide logit margin) — are evaluated separately without pooling to preserve heterogeneity.

## 2. Environment, Episodes & Budgets
- Environment: `wf/research/ds_pa/dep_env.py` (`DepDAG`, exact deterministic transitions and exact `cost_to_go`).
- Factorial cells (`6`): `depth ∈ {2, 3, 4}` × `obs_mode ∈ {explicit, history_only}`.
- Sample size: **`N = 180` fresh paired confirmatory episodes** (`30` per cell), `seed = 20261218`.
- Fixed interaction budgets (chosen on CPU from `none` vs `oracle` without any LLM scores): `d=2 → 14`, `d=3 → 22`, `d=4 → 32` steps.

## 3. Observation-Only, Zero-Oracle-Access Proposer (`topdown_chain`)
At every step, the proposer uses **only** public information (`spec.recipes`, `spec.bins`, `spec.goal_item`, `spec.initial_inv`, and public `st.history`) — **never** `st.inv`, `st.is_feasible`, or `st.optimal_action`:
1. Goal-chain `craft` actions not yet observed succeeding (`ever_crafted`), ordered top-down from `tier d` (`goal_item`) to `tier 1`.
2. Goal-chain raw `gather` actions whose raw material is not in `initial_inv` and not yet observed succeeding (`ever_gathered`), ordered bottom-up (`tier 1` to `tier d`).
3. Any action in `failed_since_last_success` (returned `"Nothing happens."` since the last successful transition) is excluded from the active list (moved to fallback only if the active list is empty), guaranteeing mistake recovery and zero infinite loops.

The proposer's objective is **always** `spec.goal_item` across every condition (including `swapped`, `neutral`, and `blind`). Only the text prompt passed to the feasibility world model varies.

*Limitation disclosed:* `topdown_chain` is a deterministic impatient goal-chain heuristic rather than an unconstrained LLM proposer; it tests LLM-as-world-model feasibility verification when the proposer does not run a symbolic simulator.

## 4. Calibration (Strictly Disjoint Prior-Wave Data)
Per-model, per-arm conservative thresholds `tau_cond_fpr10` (smallest value achieving empirical FPR `≤ 0.10` for `L > tau`) are fitted **exclusively** on the prior-wave `depdag_v1` dataset (`210` episodes, `7,160` candidates, `seed = 20261217`) and frozen in `data/ds_pa/dscl_calib_v1.json` (SHA-256 `88aa641ad58b5ed7...`) before any `DS-CL` run. Realized closed-loop FPR on infeasible candidates is logged alongside every arm to reveal any calibration drift.

## 5. Paired Closed-Loop Conditions (`13` per episode)
All 13 conditions start from the identical initial `EnvState`, execute their own chosen actions, update `st.history` and `st.inv`, and continue until `st.won` or `step_idx == budget`.

**Core 6 (`pv10`: first candidate with `L_cond > tau_cond_fpr10`; fallback `cands[0]` if all rejected):**
1. `none` — always execute `cands[0]` (no verifier).
2. `oracle` — first candidate with `st.is_feasible(a)` (exact shortest-path ceiling; diagnostic).
3. `blind` — goal-blind world model (`pv10`).
4. `aware` — true-goal world model (`pv10`).
5. `neutral` — matched-neutral world model (`pv10`).
6. `swapped` — swapped-goal world model (`pv10`; proposer still targets `spec.goal_item`).

**Calibration-free ranking controls (`argmax`: `argmax_{a} L_cond(a)`, ties broken by proposer rank):**
7. `blind_argmax`
8. `aware_argmax`
9. `neutral_argmax`
10. `swapped_argmax`

**Priority 2 Diagnostic Selective Correction (closed-loop, in calibrated margin space `z_c = L_c − tau_c_fpr10`):**
*(Clearly labeled **diagnostic**, not deployable, because they inspect `st.is_feasible(a)` and counterfactual `L_blind`.)*
11. `corr_inflation` — start from `z_aware`; if `not feasible` and `z_aware > 0` and `z_blind <= 0`, set `z = z_blind` (removes only goal-induced false feasibility acceptance).
12. `corr_suppression` — start from `z_aware`; if `feasible` and `z_aware <= 0` and `z_blind > 0`, set `z = z_blind` (removes only goal-induced false useful-action rejection).
13. `corr_both` — apply both corrections simultaneously (preserves all ordinary `blind` errors and all helpful `aware` crossings).

## 6. Primary Endpoint, Qualification Gate & Statistical Analysis
- **Primary closed-loop competence gate (goal-independent, `blind` vs `none`):** `blind` (`pv10`) must strictly reduce actual steps relative to `none` (`Δ_steps(blind − none) < 0` with 95% CI upper bound `< 0`). Failed models are reported as `not assessable (failed closed-loop competence gate)` for primary harm claims.
- **Primary endpoint:** `Δ_steps = steps_used(aware, pv10) − steps_used(blind, pv10)` across **all** `N = 180` paired episodes (including censored/unsolved episodes at `steps_used = budget`; never conditioned on success alone). Positive = worse.
- **SESOI margin:** `+0.25` steps/episode.
- **Inference:** Whole-episode paired bootstrap (`B = 2,000`, seed `20261218`) for 95% CIs; two-sided Monte Carlo paired sign-flip test (`B = 10,000`) for `p`-values.
  - Primary family (1 test): `qwen3.5-9b` `aware − blind` (`pv10`).
  - Secondary comparison family (3 tests, Holm-Bonferroni): `mistral-7b-v0.3`, `qwen3-8b`, `gemma4-31b-it` `aware − blind` (`pv10`).
  - Attribution splits (reported for every model): `aware − neutral`, `neutral − blind`, `swapped − blind`, `swapped − neutral`, plus `argmax` ranking variants and `corr_*` recovery fraction `(steps(aware) − steps(corr)) / (steps(aware) − steps(blind))`.
- **Secondary outcomes:** success rate within budget, excess steps `steps_used − opt_steps`, actual failed executions, premature final-goal craft attempts, useful actions rejected, all-rejected fallbacks, realized FPR/TPR on scored candidates, depth × observation-mode breakdown, and inference query counts.

## 7. Pre-Submission Adversarial Review Disclosures
An independent pre-submission audit verified zero oracle leakage in `topdown_chain_candidates`, exact `DSRModel.score_group` `meta`-ignorance when `mock=False`, collision-free episode-local memoization, and exact `dscl_calib_v1.json` SHA-256. Three runtime blockers (`wm.g0_check()` initialization, `ROSTER[model].weights`, and the local-weights download block in `DSCL_run.sbatch`) were fixed before tagging `D3`. Three identification caveats are explicitly disclosed:
1. **Calibration shift:** `tau_fpr10` pools depths and observation modes on `depdag_v1` (noisy-optimal rollouts with distractor candidates), whereas `DS-CL` proposes strictly goal-chain actions over longer histories. Realized closed-loop FPR/TPR and threshold-free `argmax` results are therefore reported alongside `pv10`.
2. **Threshold-relative selective correction:** `corr_inflation`, `corr_suppression`, and `corr_both` operate on centered margins `z_c = L_c − tau_c_fpr10` (so they remove harmful boundary crossings rather than raw logit shifts). Because `corr_both` keeps whichever of `aware`/`blind` is correct per step, it is a **diagnostic oracle envelope** that can exceed 100% recovery (reported alongside `vs_blind` and `vs_aware`; `recovery_frac` is only defined when `aware − blind ≥ +0.05`).
3. **History leakage (`t ≥ 1`):** Because `topdown_chain_candidates` proposes only goal-chain actions, the executed history reveals the target chain in `blind`/`neutral` (conservatively attenuating `aware − blind`) and conflicts with `swapped`. Also `blind` is one line shorter than `aware`/`neutral`/`swapped` (addressed by reporting `aware − neutral` alongside `aware − blind`).
