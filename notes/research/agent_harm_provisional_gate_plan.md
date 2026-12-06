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
