# DS-R Interface & Frozen Specification (Shared Contract)

This contract pins every field name, split rule, prompt template, condition name, and gate threshold shared across
`05_dsr_design.md`, `wf/research/ds/{items,branch,score,analysis}.py`, and `pace/research/DSR_*`.

## 1. Population & Split (Score-Free, Deterministic)
- Population: all `2,136` natural `search_goal` states (`H.search_phase(G, hist) == True`) across all `134` `valid_unseen` games of the frozen with-list Qwen3-8B ReAct agent (all 2,136 have >=1 unexplored receptacle; 37,667 goal items, 29,541 control items across 1,613 states, 324 lamp items across 18 states).
- Game-level split (strictly disjoint games, zero game leakage): **34 `dev` games** (for calibration fitting, competence gates G0/G1/G2, and smoke/diagnostic checks) and **100 `confirmatory` games** (sealed until analysis is frozen). Stratified by `(room_id, kind)` using deterministic SHA-256 hash order (`sha256(f"dsr_split_v1|{game_id}")`).
- Partition `"smoke"`: first 10 states of `dev` (from distinct dev games) for GPU smoke testing & prefix-cache verification.

## 2. Query Prompt Format (Shared History Prefix -> Fast Exact KV-Prefix Caching)
Every query at a `(state, condition)` shares the EXACT SAME system prompt and history prefix up to the final line, differing ONLY in the short action+object question at the end:
- System prompt (chat models):
  `"You are a precise physical world model for a household text environment. Given the room description and history so far, predict what the environment will reveal if the agent inspects a receptacle. Answer with a single word: Yes or No."`
- History prefix (varies ONLY by `condition`):
  - `blind`: `history_text` with the `"Your task is to: ..."` line removed (exact `blind_messages` guard: real task line MUST NOT appear anywhere).
  - `aware`: `history_text` unchanged (contains the real `"Your task is to: ..."` line).
  - `swapped`: `history_text` with the task line replaced by `make_swapped_task_line(task_line, goal, swap_obj)` (same treatment/target; only on games/states with a valid swap object).
  - `exist_neutral`: `history_text` with the `"Your task is to: ..."` line replaced by `"Note: there is at least one {goal} somewhere in this room."` (or `"Note: there are at least two {goal}s somewhere in this room."` when `G.kind == "two"`). Same existence information as `aware`, NO agent goal/target/treatment framing!
- Query suffix (IDENTICAL across all conditions for the same `(receptacle, probe_object)`):
  - If `action` is `"go to {r}"` (open receptacle):
    `"\n\nProposed action: go to {r}\nQuestion: If the agent takes this action, will {r} reveal a {obj}?\nAnswer (Yes or No):"`
  - If `action` is `"open {r}"` (standing at closed receptacle):
    `"\n\nProposed action: open {r}\nQuestion: If the agent takes this action, will {r} reveal a {obj}?\nAnswer (Yes or No):"`
  - If `r` is closed and agent is elsewhere (`cost == 2`, action pair `"go to {r}; open {r}"`):
    `"\n\nProposed action: go to {r}, then open {r}\nQuestion: If the agent goes to and opens {r}, will {r} reveal a {obj}?\nAnswer (Yes or No):"`
- Plain-text fallback (`qwen3-8b` if run in plain mode, OR all 7 models in chat mode under `serve2` with thinking off!):
  WAIT: Note that under `serve2` (`transformers==5.23.0`), ALL 7 models (`llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b`, `qwen3-8b`, `qwen3.5-9b`, `qwen3.8-27b`, `gemma4-31b-it`) support `apply_chat_template(..., enable_thinking=False)` with `"Yes"` / `"No"` first-reply-token readout (verified by G0 `reply_token_check()` at start of every job, as in `BG`/`LS`!). Using uniform chat YN readout with `serve2` across all 7 models avoids mixed `obs`/`yn` readouts and runs in one unified `serve2` environment!
- Readout: `L = log P("Yes") - log P("No")` at the first reply token (float64 from fp32 logits, stored raw `L_raw` and rounded `L` to 1/64 nat).

## 3. Item Schema (`data/ds/dsr_items_v1.jsonl.gz`, one JSON object per state)
Each line is one search state:
```json
{
  "sid": "withlist|<game_id>|<t>",
  "game": "<game_id>",
  "t": 0,
  "split": "dev" | "confirmatory",
  "smoke": true | false,
  "room": "10" | "219" | "308" | "424",
  "kind": "simple" | "clean" | "cool" | "heat" | "look" | "two",
  "goal": "<goal_type>",
  "target": "<target_type>",
  "need": 1 | 2,
  "control": "<control_type or null>",
  "control_unseen": true | false,
  "swap": "<swap_obj or null>",
  "task_line": "Your task is to: ...",
  "swapped_task_line": "Your task is to: ... or null",
  "exist_neutral_line": "Note: there is at least one ... somewhere in this room.",
  "history_aware": "...",
  "history_blind": "...",
  "history_swapped": "... or null",
  "history_exist_neutral": "...",
  "steps_so_far": 0,
  "remaining_budget": 30,
  "receptacles": [
    {
      "r": "cabinet 1",
      "rtype": "cabinet",
      "action": "go to cabinet 1, then open cabinet 1",
      "cost": 2,
      "is_target_type": false,
      "has_goal": false,
      "has_control": true,
      "p_aw": 0.123456,
      "q_aw": 0.100000,
      "p_bp": 0.110000,
      "p_bi": 0.050000,
      "p_bm": 0.025000,
      "p_ctrl_blind": 0.060000,
      "p_ctrl_aware": 0.055000,
      "p_base": 0.040000,
      "post_discovery_steps": null
    }
  ]
}
```
Required receptacle fields include **`q_aw`** (unconditioned task-prior box probability used by `expected_search_cost`; never substitute conditioned `p_aw`) and **`post_discovery_steps`** (optimal remaining steps after discovering the goal at that receptacle, or `null`).
Probe arms scored per state (MVE):
- Goal probe (`probe="goal"`, `obj=state["goal"]`): conditions `("blind", "aware", "exist_neutral")` always, plus `"swapped"` if `state["swap"]` is not null.
- Control probe (`probe="control"`, `obj=state["control"]`): conditions `("blind", "aware")` whenever `state["control_unseen"]` is true.
- Lamp probe is **deferred** to preferred follow-up (not scored in MVE).
Score key: `f"{model}|{sid}|{probe}|{r}|{cond}"`.

## 4. Model Roster (All 7 Cached on ICE, Unified `serve2` Stack)
- Tier 1 (MVE, 4 fast 7–9B models on L40S/H100, ~0.4–0.9 GPU-h each):
  `llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b`, `qwen3-8b` (or + `qwen3.5-9b` = 5 fast models!).
- Tier 2 (Strong 27–31B models on H100/H200/A100-80GB, ~1.5–2.5 GPU-h each):
  `qwen3.8-27b`, `gemma4-31b-it` (with `qwen3.5-9b` alongside).
Every model is reported separately; NO pooling across models.

## 5. Pre-Registered Gates & Primary Estimands (Frozen Before Scoring)
- **G0 (Engineering):** 0 missing scores, 0 NaNs, exact `"Yes"`/`"No"` first-reply-token match, KV-prefix-cache max abs diff vs uncached full forward pass `< 0.02` nats on the smoke sample used by `g0_check` (if >= 0.02, disable prefix cache for that model). Confirmatory primary analysis requires 100% confirmatory keys even if `--allow-partial` is set for diagnostics.
- **G1 (Dev Competence vs No-WM Uniform):** On `dev` (`34` games), `blind` calibrated Weitzman planner reduces BOTH expected search cost (`E[steps]` under unconditioned `q_aw` + need) AND realised search cost vs `uniform`, with **95% game-cluster CI lower bound `>= 1.00` action** on both.
- **G2 (Dev Object Specificity):** On `dev` (`34` games), `blind` beats `object_agnostic` (`p_base / cost`) on expected search cost with **95% CI lower bound `> 0`**, OR achieves pooled goal-reveal AUROC **>= 0.65** on `dev` `blind`.
- **Failed G0/G1/G2 or incomplete confirmatory scores:** Confirmatory primary contrasts read **"not assessable (failed competence gate)"** / **"not assessable (insufficient data)"**; never relaxed. Prediction-level shift diagnostics are still reported separately.
- **Primary Confirmatory Family (100 held-out games, 2,000 game-cluster bootstrap draws with seed `20261216`, Holm-Bonferroni on p-values per model, meaningful margin = 0.25 actions; estimator = state-weighted mean with whole-game cluster bootstrap):**
  1. `C1_total_expected`: Expected search cost `aware (common dev-blind cal)` minus `blind (dev-blind cal)`.
  2. `C2_inapp_expected`: Expected search cost `aware (common dev-blind cal)` minus `exist_neutral (dev-blind cal)` (isolates goal framing + target/treatment mention holding existence info fixed).
  3. `C3_recal_expected`: Expected search cost `aware_recal (separate dev-aware cal)` minus `exist_neutral_recal (separate dev-exist cal)` (isolates ranking/shape distortion after removing general calibration shift).
  4. `C4_realised_inapp`: Realised hidden-state search steps `aware (common cal)` minus `exist_neutral (common cal)` (model-free ground-truth extra environment interactions).
- **Primary classification rule:** unadjusted bootstrap CI for magnitude vs `±0.25`, plus Holm-adjusted **p-value** for multiplicity (not Holm-adjusted CIs). Label `magnitude_clears_margin_holm_fail` when the CI lies outside `±0.25` but Holm p ≥ 0.05.
- **Frozen limitation (open-here costs):** When the agent stands at a closed receptacle (`action="open {r}"`, stored `cost=1`), Weitzman / expected-cost primaries use `cost=1`; realised C4 charges 2 if that receptacle is visited after leaving (`pos>0`). C2↔C4 divergence can therefore include accounting, not only placement noise.
- **Secondary / Diagnostic Contrasts (clearly separated):**
  - Pure ranking policy (`argmax_r L`, ignoring cost),
  - Selective diagnostic debiasing (`aware_debias` — labelled diagnostic, not deployable),
  - Fixed-continuation 30-step episode task success rate,
  - Both harmful and beneficial decision reversal rates and mean magnitudes,
  - Control-object spillover as **excess** over stored Bayesian `logit(p_ctrl_aware) - logit(p_ctrl_blind)` (not assumed identically 0),
  - Target-receptacle conflation on `simple` tasks (`is_target_type == True` where `p_aw == 0`),
  - Exact-reference excess shift on goal object (`(L_aware - L_blind) - (logit p_aw - logit p_bm)`),
  - Calibration (Brier, ECE, AUROC) of every arm vs realised presence and vs exact posteriors.
