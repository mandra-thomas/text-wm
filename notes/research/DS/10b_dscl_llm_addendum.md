# DS-CL Addendum D4: Frozen LLM Proposer, Independent Dev Qualification, Utility-Loss & Sham Controls

Frozen prior to inspecting any held-out goal-conditioned `DS-CL` or `DS-CL-LLM` outcomes. Retains the `D3` controlled non-oracle (`topdown_chain`) design unchanged (`seed=20261218`, `N=180`).

## 1. Frozen LLM-Based Proposer (`DS-CL-LLM`)
- **Motivation:** `dep_env.py:propose_candidates()` uses `is_feasible()` and `optimal_action()`. `D3` (`topdown_chain`) removes all oracle calls but still uses a deterministic top-down goal-chain rule. `DS-CL-LLM` tests a functional agent generating its own candidate proposals from natural language.
- **Zero oracle access:** `FrozenLLMProposer` (`wf/research/ds_pa/llm_proposer.py`) receives only `(spec, history)` via `EnvState.render_history("aware")` (in `history_only` it never sees inventory; in `explicit` it reconstructs observable inventory strictly from `spec.initial_inv` and `history`). It never calls `is_feasible`, `optimal_action`, or `cost_to_go`.
- **Sampling policy (identical across all verifier conditions):** 1 greedy (`do_sample=False`) + 7 sampled (`do_sample=True`, `temperature=0.8`, `top_p=0.95`, `max_new_tokens=12`), parsed strictly against the syntactic command vocabulary of `spec.bins` and `spec.recipes` (no feasibility filtering), deduplicated preserving greedy-first then descending sample count, and cached per episode by `(game_id, tuple(history))` with deterministic state-seeded RNG so every verifier condition sees the identical proposal set at any shared state.
- **No artificial goal-action injection:** All evaluated episodes are retained regardless of whether a failure opportunity occurred.
- **Proposer identity:** Self-proposer (the evaluated model acts as both frozen proposer and verifier, sharing loaded weights) as default; `qwen3.5-9b` is the primary model, with `qwen3-8b` and `mistral-7b-v0.3` as comparisons.

## 2. Independent Dev Exposure & Closed-Loop Qualification (`seed=20261219`, `N=60`)
Before running or opening any confirmatory goal-conditioned `DS-CL-LLM` outcomes, evaluate `N=60` disjoint development episodes (`10` per `obs_mode × depth` cell, `seed=20261219`) under `none`, `oracle`, and `blind` **only** (goal-independent):
- Record candidate feasibility distribution, fraction of mixed steps (`both feasible and infeasible`), premature goal-craft proposal rate, useful prerequisite proposal rate, parse-fallback rate, unverified competence (`none` win rate & `steps_used`), oracle headroom `J(none) − J(oracle)`, and deployed closed-loop blind-verifier benefit `J(none) − J(blind)` with 95% bootstrap CI.
- **Qualification gate:** Proceed to confirmatory `DS-CL-LLM` only if `J(none) − J(oracle) > 0` (oracle headroom), `J(none) − J(blind) > 0` (blind verifier genuinely helps the exact deployed policy), and mixed-step exposure `>= 5%`. Also run the identical `seed=20261219` (`N=60`, `none,oracle,blind`) dev qualification on `topdown_chain` (`D3`) to verify the exact deployed policy on disjoint dev episodes.

## 3. Confirmatory `DS-CL-LLM` (`seed=20261220`, `N=120`)
Disjoint from both `D3` (`20261218`) and `dev` (`20261219`), `20` per cell (`N=120` paired episodes). Same primary endpoint `J = steps_used` (censoring-safe; failed episodes take full budget `B_d`), SESOI `+0.25` steps/ep, plus full episode-level secondary metrics (`win`, `n_fails`, `n_unnecessary_actions`, `n_premature_goal_craft`, `steps_to_first_prereq`, `post_error_recovery`).

## 4. Utility-Loss Decomposition
For `J = steps_used`:
- Ordinary prediction error: `J(blind) − J(oracle)`
- Blind-verifier benefit: `J(none) − J(blind)`
- Incremental goal-conditioning cost: `J(aware) − J(blind)`
- Remaining verifier benefit: `J(none) − J(aware)`
- Fraction of benefit lost: `(J(aware) − J(blind)) / (J(none) − J(blind))` (paired whole-game bootstrap 95% CI), reported **only** when `J(none) − J(blind) >= 0.50` and its 95% CI lower bound `> 0`.

## 5. Matched Sham Corrections (Diagnostic)
Alongside `corr_inflation`, `corr_suppression`, and `corr_both`:
- `corr_sham_rand`: untargeted reversion `z_aware → z_blind` at matched per-candidate rate `p_sham`.
- `corr_sham_signflip`: magnitude- and frequency-matched untargeted perturbation `z_aware ± |z_aware − z_blind|` at rate `p_sham`.
- `corr_sham_anti`: anti-selective reversion `z_aware → z_blind` only when `aware` was right and `blind` was wrong.
All `corr_*` arms are explicitly labeled **diagnostic** (not deployable).
