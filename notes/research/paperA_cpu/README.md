# CPU-only follow-up work on stored scores (2026-12-19)

Work that needed no model forward pass: two exploratory analyses of stored scores, the preparation of a blinded human audit of stored generations, and three design notes for later GPU experiments. Every item passed an independent review and a confirming review; review records are kept outside this repository.

| Folder | What it is | Status |
|---|---|---|
| `goal_vs_card/` | Controlled house: does the task-line shift appear when the same words sit on a card or label with no task role? | Exploratory (post hoc, stored LS scores) |
| `readout_agreement/` | ALFWorld: item-level agreement of the yes/no and two-candidate readouts on the 4,666 preregistered failures, cross-rendering reliability, links to written predictions | Exploratory (post hoc) |
| `human_audit/` | Design, sampling, rater instructions and analysis code for a blinded human audit of stored generations on settled histories | Prepared, not run; answer key and seed held outside the repository |
| `designs/EXP1_house_question_free.md` | Controlled house read without a question | Reviewed design, not yet frozen |
| `designs/EXP2_nongoal_controls_4666.md` | Non-goal contextual controls on a sample of the 4,666 failures | Reviewed design, not yet frozen |
| `designs/EXP3_alfworld_question_free_feasibility.md` | Question-free feasibility readout on the ALFWorld decision population | Reviewed design, not yet frozen |

Each analysis folder carries its own `SHA256SUMS`. Scripts are run from outside their folder with `python -I`.

Experimental designs that have not been run, or were stopped before an answer, are indexed in `BACKLOG_unrun_designs.md` (in this folder) with their status, blockers, compute and an order by information gain; it also lists stopped studies that are not worth rerunning as designed. Nothing in it is a result.
