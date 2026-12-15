# Two dissociations found on goal-free prompts (2026-12-15)

**Status: exploratory, post hoc, not independently reviewed.** They came out of qualification checks and are recorded here as findings in their own right. No goal line is involved. Numbers and code: branch research/qualification-failures,
`QUAL_failures_2026-12-15.md` and `QUAL_analysis/`.

## D-A. State and transition come apart

**Finding.** In MX's house, Llama-3.1-8B, OLMo-2-7B, Qwen3-8B and Qwen3.5-9B report a container's state correctly (0.91 to 1.00, stated or up to four steps back) and have both transition rules in the prompt, but their outcome predictions follow "open means it works" at least as strongly as the rule. Mistral-7B does the
same when the state is stated. "Put in" is ranked nearly perfectly (AUC 0.89 to 1.00, stated state, examples format), "put on top" below chance (0.00 to 0.38). Qwen3.8-27B does both (1.00 and 1.00).

**Why it matters.** A world model needs the state *and* the transition. Probing the state, or testing only actions whose precondition has the familiar direction, would pass these models. OLMo-2 shows a second form on PA-SB's items: it repeats the stated state, and its outcome answer does not move with it.

**What it does not show.** One world, two action kinds, one wording of each, 48 practice worlds (24 per kind). "On top" needs "closed", so an unusual action and an unusual precondition direction are not separated. Whether a model *cannot* apply the rule or is not brought to by this question is open: two formats were tried.

**What would establish it.** More action kinds with both precondition directions, neutral state words (for example coloured lamps in place of open and closed), held-out worlds, and a competent control model.

## D-B. Prediction quality and planning quality come apart

**Corrected the same day.** The statement below overstates the predictions. A held-out analysis (`CALPLAN_2026-12-15.md`, branch research/calibration-planning) shows that the high ranking AUCs come from telling observable situations apart (object seen here, take failed before, box checked). Within one situation the model's
scores show no reliable positive relation to the exact probability, and a correction that uses the situation alone plans as well without the model (88% against 89% of the loss removed). The supported statement is: pooled ranking checks can be passed by recognising situations, without the graded probabilities that planning needs.

**Finding.** In CL2's house, Qwen3-8B passes every ranking check (AUC 0.88 to 1.00), yet a planner using its calibrated predictions removes 32% (95% interval -5% to 57%) of the loss of a planner that ignores the history; in the two-stage families -5% and 1%. With exact predictions the same planner removes 99.8%. The error is in
magnitudes: certain facts are treated as uncertain and open chances as too small. In one decision, small errors cost little and large ones a lot; in simulated episodes the loss is eight to eleven times that of the first decision.

**Why it matters.** AUC-type competence does not license use in planning. A world model can look excellent on the usual test and still be worse than ignoring the history in the middle of an episode.

**What it does not show.** One model; 120 judge states; one planner and cost setting; one logistic calibration per question kind, so a better calibration could recover part of it. Accumulation over an episode is simulated and was not observed in this model.

**What would establish it.** The same decomposition in CL2's other three models, whose gate data arrive regardless of whether they pass (`qual_cl2.py` runs on each automatically), and their real goal-free episodes where the gate is passed.
