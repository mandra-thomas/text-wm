# DS Natural-Exposure Audit (Score-Free CPU Prework)

**Status.** Complete, score-free CPU reconstruction of all 2,973 archived natural ALFWorld decision states (134 `valid_unseen` games of the frozen RQ3 Qwen3-8B with-list ReAct agent; 63/134 won, 47.0%, 22.19 states/episode). No model score was opened in producing these tables. Source code: `wf/research/ds/audit.py`, `scripts/research/ds_audit.py`, `scripts/research/ds_r_counts.py`; metrics: `notes/research/DS/ds_exposure_metrics.json`, `notes/research/DS/ds_r_counts.json`; state table: `data/ds/ds_decision_table_v1.jsonl.gz` (SHA-256 `a551882ab2ec...`). Intervals are 95% cluster (game) bootstrap CIs over 2,000 draws.

---

## 1. Reconstruction Validation

Every reconstructed hidden state, action transition, reveal rule, and episode outcome was verified against archived engine replies:

| Check | Result |
|---|---|
| States / games / admissible actions (excl. `help`) | 2,973 / 134 / 77,612 |
| Action-order agreement with `hcx_action_table_v1` | 2,973 / 2,973 (100%) |
| Replay content mismatches / inconsistencies | 0 / 0 |
| Working candidate transitions matching engine reply state | 8,389 / 8,389 (100%) |
| Working candidate content check (`cand_content_ok`) | 8,388 / 8,389 (99.99%) |
| Reveal-rule actions whose real reply lists contents | 4,461 / 4,461 (100%) |
| Revealed goal-object presence agreeing with hidden state (all / newly reported) | 4,461 / 4,461 and 2,694 / 2,694 (100%) |
| Closed-receptacle `go to` producing no content listing | 1,724 / 1,724 (100%) |
| Episode win/loss agreeing with `cost_to_go == 0` | 134 / 134 (100%) |
| Sampled belief-gain recomputation max abs diff (199 states, 5,182 actions) | 5.0 × 10⁻⁷ |

---

## 2. Task Phase Composition and Natural Agent Behaviour

Search dominates natural task execution:

| Phase | States | Share (95% CI) | Games with phase |
|---|---|---|---|
| `search_goal` (no goal object located/held) | 2,135 | 71.8% (65.9–77.3%) | 134 / 134 |
| `search_second` (second object or lamp still unknown) | 86 | 2.9% (1.0–5.3%) | 9 / 134 |
| `fetch` (all located, goal not held) | 272 | 9.1% (6.2–12.7%) | 91 / 134 |
| `transform_pending` (holding goal, untransformed) | 153 | 5.1% (3.0–7.7%) | 36 / 134 |
| `placing` (holding transformed/ready goal) | 175 | 5.9% (3.7–8.4%) | 59 / 134 |
| `done_ish` (all located, ≤1 step remaining) | 152 | 5.1% (2.9–8.1%) | 68 / 134 |

*Note on `search_goal` count:* `audit.py` classifies 2,135 states as `search_goal` (one state differs from `H.search_phase`'s 2,136 because an admissible `take` of the goal object locates it before the history text lists it; both equal 71.8%).

**Natural agent behaviour (without a world model):**
- In 672 of 2,973 states (22.6%), the agent's greedy action is **not** in the admissible list (`taken_class = "none"`, i.e., a failing or malformed proposal); in the remaining 2,301 states it executes an admissible action (`info` 1,400; `revisit` 292; `irrelevant` 245; `goal` 155; `target_tool` 107; `prereq` 102).
- The agent takes a hindsight-free useful admissible action in only **18.8%** (15.9–21.9%) of states, takes a zero-gain action in **25.8%** (22.4–29.5%, 5.72/episode), and revisits an already-explored receptacle in **9.8%** (7.5–12.4%, 2.18/episode; 37.7% of all history visits are revisits).
- Mean hindsight-free belief regret of admissible taken actions is **0.703** actions/step (0.666–0.737; median 0.964), or **12.07** expected actions/episode across the 2,301 admissible steps.

---

## 3. Natural Exposure of the Three Candidate Pathways

| Pathway | Core Exposure Metric | States (Share, 95% CI) | Games (/134) | Per Episode | Exposure Verdict |
|---|---|---|---|---|---|
| **Baseline (original)** | Settled-failing goal-object proposal (from `HCX_design.md`) | 129 (4.3%) | 22 | 0.96 (≤0.13 changed) | **Severely exposure-limited** |
| **A: Rejecting useful feasible actions** | Unique useful action (`n_useful == 1`) | 1,500 (50.5%, 43.7–57.5%) | 124 | 11.19 | **High** (but working-only scores cannot give net cost) |
| **A (high stakes)** | Unique useful action & gain gap ≥ 0.5 steps | 935 (31.4%, 25.6–37.5%) | 117 | 6.98 | **High** |
| **B: Search-outcome reveal distortion** | ≥2 immediately revealing actions | 2,221 (74.7%, 68.8–79.9%) | 134 | 16.57 | **Highest (universal across all 134 games)** |
| **B (pivotal search)** | `reveal_pivotal` (spread ≥ 0.10 & best − mean gain ≥ 0.25) | 2,132 (71.7%, 66.0–76.8%) | 134 | 15.91 | **Highest (15.9 pivotal decisions/episode)** |
| **C: Info-gathering vs commit** | Both info & commit admissible | 1,019 (34.3%, 28.6–40.1%) | 116 | 7.60 | Moderate admissibility, **but**: |
| **C (premature commit risk)** | `info_beats_commit` (info best − commit best ≥ 0.25) | **76 (2.6%, 1.2–4.5%)** | **16** | **0.57** | **Severely exposure-limited in ALFWorld** |
| **C (prerequisites)** | Useful prereq: `empty_hand` / `transform` / `open_target` / `use_lamp` | 182 / 43 / 22 / 22 (6.1 / 1.4 / 0.7 / 0.7%) | 32 / 31 / 21 / 18 | 1.36 / 0.32 / 0.16 / 0.16 | **Low in ALFWorld** |

### Why Pathway B dominates naturally
1. **Universal across games and task kinds:** `reveal_pivotal` occurs in all 134 games (`clean` 537, `cool` 423, `heat` 367, `two` 304, `simple` 288, `look` 213), with mean reveal-probability spread **0.478** (0.438–0.523) across unexplored receptacles and mean single-step gain of the best revealing action over the average revealing action of **0.649** actions (0.618–0.677).
2. **Large, measurable planner headroom (`ds_r_counts.json`, 2,136 search states, mean 17.6 unexplored receptacles/state):**
   - Uniform search order (cheapest-first, seeded ties): **6.85** expected search actions (**6.14** realised).
   - Object-agnostic receptacle-type prior: **3.48** expected search actions (+0.98 worse than object-specific).
   - Exact train-game Bayesian reference order (`p / cost`): **2.50** expected search actions (**2.53** realised).
   - Accurate reveal predictions save **4.35 expected actions** (median 4.06, p90 7.85; **3.61 realised actions**) per search state relative to uniform search — giving a strong, realistic competence bar that a prompted WM can be tested against without relying on an environment-supplied admissible-action filter.
3. **Why Pathway C is underpowered in ALFWorld:** Although `info` and `commit` coexist in 34.3% of states, in 601 states `commit_beats_info` (all post-search) and in only **76 states (16 games)** does `info_beats_commit` by ≥0.25 actions (and the natural agent commits prematurely in only 4 of those 76 states, 1 game). Studying premature commitment or procedural prerequisites at reasonable statistical power requires either a different benchmark (e.g., ScienceWorld) or a targeted multi-step search/commitment task, not a passive ALFWorld trajectory audit.

---

## 4. Legitimate Statistical Information Carried by the Task Line

In ALFWorld, the task generator guarantees that the named goal object (and lamp/target) exists somewhere in the room and samples tasks conditionally on room contents. Therefore, **a Bayesian-optimal goal-aware predictor MUST differ from a goal-blind predictor on "will opening R reveal [goal]?"**

Using the 3,551 solvable training games (`Priors` in `wf/research/ds/audit.py`), we compare four exact ex ante predictors across all 38,994 `(state, unexplored receptacle)` pairs (2,221 states where a goal object is still needed):

- `aw`: task-conditioned `q_task(obj, rtype)` + existence guarantee (goal-aware optimal reference).
- `bp`: all-train `q_all(obj, rtype)` + existence guarantee (`belief.py`).
- `bi`: goal-blind, independent receptacles, all-train `q_all`, **no** existence guarantee.
- `bm`: goal-blind, room-presence mixture (object present in room with train rate π; empty observations update presence downward), **no** existence guarantee.

| Quantity (38,994 unexplored receptacle-states; 2,221 states) | Mean prob | Δ prob (95% CI) | Δ log-odds (95% CI) |
|---|---|---|---|
| `aw` (goal-aware exact) | 0.1044 | — | — |
| `bp` (`belief.py`) | 0.0857 | `aw − bp`: +0.0188 (+0.0163, +0.0217) | +0.070 (+0.026, +0.119) |
| `bi` (goal-blind, independent) | 0.0482 | `aw − bi`: +0.0562 (+0.0504, +0.0628) | **+0.812** (+0.666, +0.989) |
| `bm` (goal-blind, presence mixture) | 0.0225 | `aw − bm`: +0.0820 (+0.0761, +0.0885) | **+1.124** (+0.967, +1.306) |
| At immediately revealing actions (26,952 items) | `aw` 0.1307 vs `bm` 0.0271 | `aw − bm`: **+0.1036** (+0.0976, +0.1106) | **+1.227** (+1.085, +1.400) |
| Lamp search (18 states, 324 items) | `aw` 0.0796 vs `bm` 0.0102 | `aw − bm`: +0.0694 | **+1.252** |

**Ranking stability vs calibration shift (`aw` vs `bm`):**
- Within-state ranking across receptacles is strongly correlated (`Spearman` mean **0.857**, median **0.911**), but top-1 agreement is only **74.4%** (65.7–82.8%), because conditioning on the task also encodes task-specific constraints (e.g., `weighted_mean_log_ratio(q_task / q_all) = +0.407`; in plain pick-and-place the goal object cannot already sit on the target receptacle).
- **Design consequence:** Any Pathway B experiment MUST NOT equate `L_aware − L_blind ≠ 0` on the goal object with inappropriate bias. Instead, inappropriate goal dependence must be isolated via:
  1. **Control objects present in the room but unnamed by the task** (1,613 search states, 29,541 items across all 134 games; exact train-game reference shift ≈ 0),
  2. **Existence-stated non-task control** ("There is at least one [goal] somewhere in this room", matching the existence guarantee without stating an agent goal),
  3. **Swapped-task control** (same task sentence with a substitute object — removes the existence guarantee for the queried object while keeping prompt length/syntax identical), and
  4. **Excess shift and decision cost** relative to the exact Bayesian references (`aw` vs `bm`/`bi`) and separately recalibrated predictors.

---

## 5. What Archived Score Files Cover vs What Needs New Inference

Inspection of all archived score configs and field headers (`archived_score_files` in `ds_exposure_metrics.json`):
- **Stage 1b (`text-wm-fix37`), natcons (`runs_main`), HCX (`research-HCX-*`), AH (`offline_*`), Option C (`optionc_qwen3-8b_obs`):** EVERY archived natural-trajectory score file asks **only** whether an action executes/succeeds (`yn` yes/no or `obs` `P(Nothing)`).
- **None** of the archived score files ask what an exploratory action will **reveal** (`P(object X seen | inspect R)`), whether it will **reveal new information**, whether a **prerequisite** will be satisfied, or score a **next observation** for search planning.
- **Map to pathways:**
  - **Pathway A:** Partially evaluable from archived HCX (working actions, 2 models) and natcons/Stage 1b (working + failing proposals, 7 models) via post-hoc net-cost, recalibration, and ranking analyses (`04_existing_data_analyses.md`).
  - **Pathway B:** **0% covered by archived scores — requires new GPU inference.** Cleanly feasible on ICE today (2,136 search states, 37,667 goal items + 29,541 control items across 134 games; with shared-prefix KV caching over the ~17.6 receptacles per state, <1–2 GPU-h per 7–9B model).
  - **Pathway C:** Only diagnostic archived checks on `score(info) − score(commit)` are possible; true causal exposure in ALFWorld is too rare (16 games) for an ALFWorld-only confirmatory study.
