# Downstream harm and causal planning consequences: what is established, what queued work can establish, what is unidentified (2026-12-15)

**Scope.** The owner's items 1 and 2: (1) whether the goal effect suppresses necessary non-goal intermediate actions,
discourages information gathering and favours premature commitment to goal-related actions, keeping feasibility
prediction (is the action possible) apart from action usefulness (is it worth doing), using existing natural-state
scores where possible; (2) a planner evaluation that compares goal-conditioned, goal-neutral, selectively corrected and
oracle predictions, with controlled injection of the empirically measured inappropriate dependence into otherwise
accurate predictions, to see whether adding the distortion produces harm and removing it improves planning.

**What does not count toward these items.** Cross-environment replications (X1, X2, X2N, TextCraft) and further model
evaluations establish that the *prediction* effect exists elsewhere. They say nothing about what the effect does to
decisions or plans, so they are not cited as evidence here.

**Words used below.** The *task line* is the sentence that states the agent's goal. A model shown it is *aware* (or
*aligned*, in the house world); a model not shown it is *blind* (ALFWorld) or given the *neutral* line "explore the
house" (house world). The *line cost* of a model is its planner's regret with the task line minus its regret without it:
the harm of showing the line, not the harm of the model's training. *Regret* is the shortfall against the optimal
(oracle) planner. A *settled* action is one whose outcome the history already determines.

## 1. Established (confirmatory or verified CPU results already committed)

**House world (B's simulated house; trained world models; exact references).** These are the only places where a
planner's loss against an exact oracle has been measured with trained models, and the only causal (randomised-arm)
evidence that a learned goal dependence of a given direction and size changes planning.

| Study and source | What was measured | Result |
|---|---|---|
| W8c (`origin/research/W8c:notes/research/W8c_results.md`, section 4) | OLMo-2-1B trained on the privileged player's data (P) against the same actions replayed on other houses (PR), threshold and value-of-information planners | Threshold planner: P's line cost exceeds PR's by +7.0 points (95% interval +3.6 to +10.3), attributable to the information in P's choices. Value-of-information planner: +7.2 (+5.0 to +9.4) but not attributable (P and PR already differ without the line). Symbolic coupling arms: strongly informed minus uncoupled +2.0 points, strongly anti-informed minus uncoupled +0.9 points, both differences. The cost runs through a history-varying level of take optimism; a constant shift is ruled out as its route. |
| W8d (`origin/research/W8d:notes/research/W8d_results.md`, section 3) | Same question at OLMo-2-7B | P's line cost minus PR's +4.5 points (+4.0 to +5.1), attributable; 1B minus 7B line cost +0.8 (−0.4 to +2.0), no difference. |
| W8e (`origin/research/W8e:notes/research/W8e_results.md`, section 5) | Cost of settled-failing goal-take predictions inside an otherwise exact planner | Counterfactual settled cost, 1B minus 7B: +2.9 points (T1, a difference). Deployed settled-route harm under 1 point at both sizes (1B −0.3, −1.4 to +0.7). |
| DR3p (`notes/research/DR3p_results.md`, sections 3 and 10, this branch) | DR3's Qwen3-1.7B-Base LoRA adapters trained with experimentally assigned coupling (five arms, 16 seeds each), W8c's value-of-information planner | Strongly informed (optimistic) arm: the line adds premature commitments in 37.9% of look-first episodes beyond the uncoupled arm (H1 +0.379, +0.344 to +0.413) and costs +2.50 points of regret beyond it (H3, +2.21 to +2.79), all 16 seeds positive. Strongly anti-informed (pessimistic) arm: line cost −0.15 points against uncoupled (H4, "no difference" within ±1.0); deferral not determined (H2). |
| DR3p perturbation check (`origin/research/targeted-2026-12:notes/research/DR3p_perturbation.md`, post hoc) | Noise and shifts on DR3p's cached predictions | At float32-scorer-sized noise (σ 0.082) H1, H3 and rp1's take-first share keep their sizes and readings in 20 of 20 replicates; every noise level lowers the share (0.35, 0.31, 0.24 at σ 0.082, 0.128, 0.25); H2's reading is fragile; 300 of 303 commitments lie within 0.25 nat of switching. |

What these establish, in words: in a world with exact references, a learned goal dependence that makes a model
*optimistic about goal takes under the task line* causes premature commitment and measurable regret in a
value-of-information planner, and the cost is carried by uncertain (not settled) goal takes. Pessimism of similar size
did not cost this planner, in this short configuration where deferral is free. The magnitude sits on a steep part of the
dose curve (DR3p section 10), so the 38% and 2.5 points are not constants.

**ALFWorld (off-the-shelf models; natural states; no exact planner).**

| Study and source | What was measured | Result |
|---|---|---|
| Option C (`notes/optionc_results.md`, sections 5, 6, 10) | Closed-loop Qwen3-8B agent with a Qwen3-8B verifier, aware against blind, 134 `valid_unseen` games | Observation readout: success −1.2 points (−3.0 to 0.0), "no reliable difference"; 83.8% of episode pairs identical action for action. Yes/no readout: the any-task rejection of working proposals (+16.5 points rejected) adds about one invalid action per episode, success difference not reliable, attribution to naming the object not identifiable. |
| Agent-harm Stage 2/3 (`notes/research/agent_harm_stage23_readout.json`; `notes/research/agent_harm_design.md`) | No-list agent, offline verifier scores of its proposals | The exposure gate failed (strict opportunities in about 40% of games, agent success near 0%), so no loop ran. Offline, failing goal-take acceptance rose about 10 points for Qwen and Llama, 1.5 for Gemma. Harm not determined. |
| Paper A CPU pre-work (d) (`origin/research/paperA-gap-audit:notes/research/paperA_cpu_prework_results.md`, section 4) | Matched-state decisions at the with-list agent's 2,973 natural states (Stage 1b scores; Qwen3-8B, Llama-3.1-8B, Mistral-7B; yes/no) | Net task-caused executions of settled-failing goal-object candidates at most 0.19 per episode (95% upper limits at most 0.34). The net decision difference at calibrated thresholds (+0.30 to +0.60 failing-for-working swaps per episode) runs mostly through the *relevance penalty*: the line lowers predicted success of working non-goal actions, so the aware verifier rejects them (85 of 90 harm states for Qwen at the common threshold). |

What these establish: at natural states, the documented goal-object inflation reaches decisions rarely; the larger
decision-level change runs through rejecting non-goal working actions. None of these studies labels which actions were
*useful*, so none of them can say whether the rejected non-goal actions were necessary steps, information gathering, or
wasted moves, and none measures regret against an oracle planner. That is the gap this branch fills (section 4).

## 2. Queued or running work and what it can establish

**natcons** (frozen at `research-natcons-design-frozen-2026-12-14`; design `notes/research/natcons_design.md`; plain
summary `notes/research/natcons_summary.md`). Its ICE run is in progress; its new results were **not read** for this
note. By design it can establish: (a) at exactly the archived natural states, whether each of seven world models makes
the propose-verify, trust-the-model and product rules execute different actions with and without the task, against a
perfect-world-model reference; (b) each model's feasibility discrimination on natural states; (c) in a labelled stress
arm (972 inserted "object already seen absent" decisions), the decision effect where it does arise. Its own power
analysis gives about a 10% chance of detecting an 11-point natural decision effect, so a null natural reading will not
be informative. It does not label usefulness, does not run an oracle planner, does not inject or remove distortion, and
drops success comparisons. It therefore cannot answer item 2, and answers item 1 only for settled-failing goal-object
actions, not for intermediate or information-gathering actions.

**TG (targeted pass, `origin/research/targeted-2026-12`, draft at the time of writing).** Goal-irrelevant coupling and
inverse-propensity-weighted training in the house world. It speaks to where the dependence comes from, not to its
planning consequences, except through DR3's planner-free probes.

## 3. Unidentified (no existing or queued study can answer)

1. **Whether the line suppresses *necessary* non-goal intermediate actions** (go to, open, the steps on a shortest plan)
   as opposed to wasted ones. The relevance penalty is documented, but its targets have never been labelled by
   usefulness.
2. **Whether it discourages information gathering** (visiting or opening a receptacle whose contents are unknown) more
   than other non-goal actions.
3. **Whether it favours goal-object actions that are premature** (not on any shortest plan) over useful intermediate
   steps, at natural states.
4. **Feasibility against usefulness.** Whether the line moves the yes/no "will it succeed" score according to whether the
   action is *worth doing*, once whether it is *possible* is held fixed.
5. **Causal sufficiency and necessity of the measured dependence for planning harm.** No study has injected the measured
   dependence into otherwise accurate predictions, or removed it from a model's predictions, and read regret with a
   dose-response. DR3p varied the dependence through training (causal at the arm level) but every arm's models also
   differ in other learned errors; W8c's hybrids isolated *which* predictions carry the cost, not the dependence's own
   dose.
6. **Selective correction.** Whether removing the dependence only on settled or otherwise inappropriate cells keeps any
   legitimate value of the line while removing its harm.

Items 1 to 4 can be addressed on the CPU from archived natural-state scores once each candidate is labelled for
usefulness. Items 5 and 6 can be addressed on the CPU in the house world (DR3p's cached predictions cover every query
the value-of-information planner can issue) and, one decision step at a time, on ALFWorld natural states. These are
items A and B of this branch: `notes/research/harm_causal_plan.md` (pre-specification) and
`notes/research/harm_causal_results.md` (results). GPU work (item C) is needed only for a closed-loop ALFWorld test and
for usefulness-complete candidate sets: `notes/research/harm_causal_gpu_design.md`.
