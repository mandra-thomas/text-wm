# DS context packet: natural search, exploration, prerequisites and downstream harm (Paper A)

Facts only, with sources. No expected answers. Branch `research/paperA-downstream` (worktree
`../text-wm-research-paperA-downstream`, based on `research/harm-causal-ext` @ 9f3d9bd). This repository is public:
no names, no private status content, no AI attribution in commits.

## Question
Do inappropriately goal-conditioned world-model (WM) predictions materially impair decisions that competent agents meet
during natural task execution, beyond the already exposure-limited settled-failing goal-object pathway? Three candidate
pathways, each a hypothesis, not an assumption:
- **A** The goal-aware WM rejects physically feasible, instrumentally useful actions.
- **B** The goal-aware WM distorts predictions of what exploratory actions will reveal (object at a receptacle, new
  information, tool or resource encountered, prerequisite satisfied, next observation), causing inefficient search or
  wrong beliefs about unobserved objects and prerequisites.
- **C** The goal-aware WM induces premature commitment or discourages valuable information gathering.

## Project rules (from CLAUDE.md; binding)
- Frozen designs, gates, margins and analyses never change after scores exist. A failed gate = "not assessable", never bypassed.
- Report every model separately. Any contrast of two task lines is split against the neutral (no task line) reference, and the reference is named.
- Metrics JSON beats prose. Post hoc analyses are labelled post hoc and never change a frozen reading.
- Commit analysis outputs (metrics, report, SHA256SUMS) with any results note. No GPU job, no paid API call in this study without the owner's authorization.
- Do not edit other worktrees (`../text-wm-research-*`, `.claude/worktrees/*`, `/private/tmp/.../wt_*`); read via `git show <branch>:<path>`.

## Settled facts (verify numbers against the cited metrics before quoting)
- Natural population: 2,973 states, 134 `valid_unseen` games, frozen RQ3 Qwen3-8B ReAct agent that sees the admissible list ("with-list"); wins about 46% without a verifier. 22.2 states per episode. Source: `research/natural-consequence-design:notes/research/natcons_results_2026-12-15.md` §1; `HCX_design.md` §2.
- Search phase = history has reported no instance of the goal type and the agent holds none (`harm_causal_plan.md` line 68). 2,136 of 2,973 states (72%) are search states; none has a settled-failing goal-object proposal. 129 states (4.3%, 22 games) have one, all post-sighting; 15.4% of the 837 later states (`HCX_design.md` §2).
- Original pathway exposure: 4 to 17 changed decisions over 134 games even at each model's best hindsight threshold (≤0.13 per episode); natcons needed 373 pivotal decisions, i.e. ~1,900–2,900 games (`HCX_design.md` §2). Constructed exposure (inserted settled-failing takes at 972 arrivals) changes decisions but says nothing about frequency.
- HCX (`notes/research/HCX_results_2026-12-16.md`, metrics `hcx_analysis/<model>/metrics.json`): 2,948 states, 77,112 admissible actions, all of which work; 6,231 useful non-goal-object steps (95% "go to"); 285 useful goal actions excluded from "useful steps". Aware minus blind on useful steps: Llama-3.1-8B −0.27 nats (−2.2 pts); Mistral-7B −1.98 nats (−3.3 pts), mostly shared with all actions (−1.86 shared). Acceptance at pre-set strict threshold: Mistral −27.4 pts (−32.0 to −23.3); Llama not determined (−2.8; main-only −4.9). Info gathering minus other intermediates (R2): Mistral −0.87 nats (singled out); Llama +0.38 (raised relative only). Swapped line lowers useful steps at least as much: source is "a task is stated", not this object. Only working actions: **no net effect** can be computed; yes/no cannot separate "leans No" from "expects less success". Power was 1.2–7x optimistic.
- harm_causal (`research/gap-audit-attribution:notes/research/harm_causal_results.md`): Mistral strict threshold, natural states: 4.16 extra actions/episode without the line, +3.40 (2.60 to 4.25) from it; hindsight reference +1.30; at log-odds 0, +0.06. Llama +0.29 (−0.36 to 0.99). Descriptive, not a loop. Noise alone raises threshold regret by 0.2 to 0.8.
- CL2 (`research/closed-loop-v2:notes/research/CL2_results_2026-12-16.md`): one readable cell of eight (Qwen3.8-27B, house world); ordinary error ≈ whole loss (goal-free 0.166 vs exact 0.0016 return/episode), goal line −0.046 (−0.079 to −0.019); 4 of 150 episodes carry 59%.
- CALPLAN (`research/calibration-planning:notes/research/CALPLAN_2026-12-15.md`): high pooled AUCs come from recognising observable situations; within a situation scores show no reliable relation to the exact probability (Qwen3-8B, one small game).
- BG/LS (`research/bayes-graded`, `research/mitigation-decisions`): LS: 6 of 7 models use the goal both where it is evidence and where it is not; legitimate slopes small. BG: only Gemma-4-31B passes the graded-evidence gate. Extra refusals of a known-present take when task names another object: Mistral +0.344, Qwen3-8B +0.219, OLMo-2 +0.141 of items.
- Archived no-list agent is severely incompetent (`natcons_nolist_results_2026-12-15.md`).
- MIT: none of seven goal presentations was selective in two models; deletion removes the effect by construction.
- Paper B (fine-tuned, kept separate): DR3p look-ahead planner, coupling 8: +2.63 regret from the line; threshold planner +0.04; W8d similar. These are trained models, not prompted evidence.

## Infrastructure that exists (read the module docstrings; do not re-derive)
- `wf/research/hc/alf_oracle.py`: `Game`, `HiddenState`, `replay_history(G, history_text, verb)`, `cost_to_go(G, st)` (full-information plan), `iter_label_records`, `match_games`, `read_games`.
- `wf/research/hcx/transition.py`: reply-free `step(game, st, action, verb)` for working actions; `regret(...)`. Validated on 8,389 + 2,211 + 19,510 working actions (`hcx_analysis/hcx_transition_validation.json`).
- `wf/research/hcx/belief.py`: hindsight-free search reference. q(object type, receptacle type) from 3,551 solvable **train** games, shrunk with ALPHA=2; **q is conditioned on the needed object existing somewhere unreported** (i.e. it already uses the task). `Believer.gains(st, acts, verb)` returns V and one-step gains; useful = gain within 0.05 of best. Two unknowns approximated by one sweep. V is an upper bound.
- `wf/research/hcx/table.py`: builds `data/hc/hcx_action_table_v1.jsonl.gz` (per state: sid, game, t, kind, unknown, search, blocked, value, actions [action, role, full-info regret, gain, archived]). Also `data/hc/admissible_states_v1.jsonl.gz`, `hcx_context_v1.json`.
- `wf/research/hcx/scores.py`, `analysis.py`: load aware/blind/swapped scores per model; cluster bootstrap over games (2,000 draws), `SC.TAU[m]` thresholds.
- `wf/research/natcons/`: archive paths (`archive.py`: `ARCHIVE_DEFAULT=../text-wm-runs-archive`, `OPTIONC`, `AH_RUNS`, Stage 1b sample/label dirs), exposure, decision, policy_sim, cost.
- Game definitions: `../text-wm-runs-archive/ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl` (56 MB; train + valid_unseen).
- Scores on disk: `../text-wm-runs-archive/research_2026-12/HCX/`, `HCX_analysis/`, `AH/`, natcons runs under `notes/research/natcons_analysis/` on `origin/research/natural-consequence-design`.
- ICE cluster (authorized to launch GPU jobs once design + scoring + analysis are frozen and independently reviewed; access ends 2026-12-17): partition `ice-gpu`, H100/H200/L40S/A100-80GB available, queue empty, env `/storage/ice1/2/1/gmat3/envs/serve2` (`torch==2.14.1+cu126`, `transformers==5.23.0`), ledger unallocated headroom 62.7 GPU-h. All 7 models already cached in `/storage/ice1/2/1/gmat3/hfcache`: `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `OLMo-2-1124-7B-Instruct`, `Qwen3-8B`, `Qwen3.5-9B`, `Qwen3.8-27B`, `gemma-4-31B-it`.
- ALFWorld/TextWorld engine is **not installed** in `.venv`; CPU branching must use the repository's own hidden-state simulator (alf_oracle + transition), or justify installing the engine.
- Tests: `.venv/bin/python -m pytest -q tests/<file>` (the full suite is slow; run the relevant files).

## Definitions to keep straight
- *Inappropriate* goal dependence: the WM's answer to an identical physical question changes with the task line beyond what the task legitimately implies about the hidden state.
- *Legitimate* task information: ALFWorld's task generator guarantees the goal object (and target, tool) exist and places them by the game's sampling process; so P(mug at cabinet 3 | task names mug, history) ≠ P(mug at cabinet 3 | no task, history). An exact reference must condition on the same information the prompt has, for each prompt. Realised hidden state ≠ ex ante probability.
- Usefulness of an action is legitimately goal-dependent; predicted physical consequences are not.

## Compute (owner decision, 17 Dec 05:27 CET)
GPU jobs on PACE ICE are authorized once a design is frozen (git tag) and independently reviewed. ICE access ends on
17 Dec 2026 (EST); target submission by ~04:00 EST (10:00 CET) so that jobs finish with margin; every job must be
resumable per unit and finish within ~8 h wall. ICE login `ssh ice`; hfcache `/storage/ice1/2/1/gmat3/hfcache`.
Slurm helpers `pace/_common.sh`, `pace/natcons_*.sbatch`. Reference throughput (HCX, L40S, transformers, no prefix
cache): 139,718 yes/no scores in 13,211 s for Llama-3.1-8B (≈10.6/s). Free nodes at 23:27 EST: L40S, H100, H200, A100.
Paid APIs remain unauthorized.

## Traps
- The working-actions-only population cannot give net costs (no failing actions). Yes/no cannot separate response bias from belief.
- A shift shared by all actions cannot change a ranking; threshold policies feel it, argmax policies do not. Thresholds chosen post hoc inflate harm.
- Exposure is a product: proposal present × decision pivotal × blind and aware disagree × shift crosses threshold.
- Don't pick architectures, models, endpoints or thresholds by which looks harmful. Don't relax qualification criteria.
- Ranking AUCs can be situation recognition (CALPLAN).
- Do not quote the 60 KB `README.md` whole; grep it.
