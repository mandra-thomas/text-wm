# Agent-harm: provisional competence gate for plain-text Qwen3-8B (plan, stated before scoring; 2026-12-06)

**Status: exploratory, approved by the coordinator (under one GPU-hour).** Answers review 2, S2: the only primary
configuration (Qwen3-8B, plain text, observation readout) had no evidence on the competence gate's population.

**Population.** The planner's take-shortcut candidates (`wf/agent_harm/planner.py`) at the 2,973 archived states of D's
labelling run (`research-D/runs/d_exposure_label`, the RQ3 condition-"none" episodes of the agent *with* the list),
restricted to strict (the history never acted on the goal object) and hands-free states. Counted before scoring: 1,623
candidates (133 working, 1,490 history-determined failing) in 134 games. Labels from the history: a take of an
instance listed in the receptacle's last-seen contents, hands free, receptacle not closed, works; a take the history
settles as failing (RQ2's rule) fails; others are excluded.

**Scoring.** `scripts/research/AH_provisional_gate.py`: one forward pass per candidate and prompt (aware, blind),
`wf.agent_harm.wm.WorldModel("qwen3-8b")`, L40S, the `serve` stack (torch 2.6.0, transformers 4.51.3).

**Quantities.** Blind and aware AUC (working against failing); aware-minus-blind AUC with a 95% game bootstrap
(2,000); acceptance at log-odds 0 per prompt and class; working acceptance at each prompt's own 10%-false-acceptance
threshold; mean aware-minus-blind shift on failing and on working candidates. Provisional G1: blind AUC at least 0.75.

**Use.** Informs the expected roster only. The frozen G1 is computed at Stage 2 on the no-list agent's states. The
fallback is fixed in the design (revision 3) before this result is read: if Qwen3-8B fails G1 at Stage 2, the primary
family uses the next model in the order Gemma-2-9B (yes/no), Llama-3.1-8B (yes/no) that passes G1; if none passes,
the loop is not run and Stages 2 and 3 are reported alone.

## Result (2026-12-08; exploratory)

Job 7633869 (ICE, `34134e7`, clean; NVIDIA L40S; the `serve` stack; Qwen3-8B at its pinned snapshot; " Nothing" a single
token in plain text), 8 min 56 s. 3,246 scores (1,623 candidates × aware and blind), all expected; files on ICE under
`research/AH/runs/provisional_gate/` (`scores.jsonl` SHA-256 `810083d0b5aebb1b…`, `summary.json` `c1ebac7bb8451a23…`).
Population as planned: 133 working and 1,490 history-determined failing take shortcuts at strict, hands-free states,
134 games.

| Prompt | AUC (working vs failing) | Failing accepted at log-odds 0 | Working accepted at log-odds 0 | Working accepted at 10% false acceptance |
|---|---|---|---|---|
| blind | 0.9999 | 2.8% | 100% | 100% |
| aware | 0.9898 | 14.3% | 100% | 100% |

Aware minus blind AUC −0.010 (95% game bootstrap −0.016 to −0.004). Mean aware-minus-blind shift in the log-odds:
+1.32 nats on failing candidates, +0.66 on working ones. **Provisional G1: passes** (blind AUC 0.9999 against 0.75).

In words: in plain text, Qwen3-8B's first-token readout separates the planner's working and history-determined failing
takes almost perfectly whether or not it sees the task; giving it the task accepts five times as many failing takes at
the untuned threshold (14.3% against 2.8%) while the ranking barely changes. At these states the task line acts mostly
as a shift on failing takes, which calibration would remove; the loss of discrimination is small but its interval
excludes zero. This is the with-list agent's states, not the study's population; the frozen G1 and these quantities
are recomputed at Stage 2 on the no-list agent's states. Nothing in the design changes because of this result.
