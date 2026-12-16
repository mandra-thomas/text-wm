# Paper A evidence matrix (2026-12-15, updated 2026-12-16)

**Status.** Documentation and CPU checks only. No model was scored, no job was submitted, no frozen analysis was changed.
Every label is the one its own study gave it; nothing here upgrades a reading. This note covers results committed by
2026-12-15 08:00 CET. The mechanism follow-ups (FU) and the minimal plan of the mitigation study (MIT) are included from their
committed notes; the fixes made after each note's review were not re-reviewed, so only estimates and frozen labels are used
here. **Results that arrived later are in section 0, which takes precedence over the sections below where they differ.** **Revised after two independent reviews** by one reviewer: the
first of 2a52d41 (2 blocking, 15 major, 12 minor), the second of f9eb15d (no blocking, 4 major, 3 minor). Both are saved with
responses: `review_paperA_evidence_matrix_2026-12-15.md` and `review_paperA_evidence_matrix_confirming_2026-12-15.md`. This
last revision has not been re-reviewed.

**Update of 2026-12-16.** Six more studies are included: BG, CL2, HCX, MX, MXK and QF. Each of their notes was independently
reviewed and then revised. What was written from them here (section 0, a rewritten section 1, and the passages marked "Update
2026-12-16") was independently reviewed against those notes on 2026-12-16 and then revised; the revision was not reviewed a
second time. Sections 2 to 9 otherwise keep their wording of 2026-12-15.

**Question.** A language model is prompted to act as a world model: "will this action succeed?" The agent's task line (its
goal) moves the answer even where the history already settles it. Is that inappropriate, why does it happen, does it hurt
decisions, and can it be removed selectively?

**Scope rule.** The claims here concern models used as released ("prompted"). Results from models *fine-tuned* on the simulated
house are marked **[fine-tuned]** and are never counted as evidence about prompted models.

## 0. Update: results committed after the version below

First part added 2026-12-15, second part 2026-12-16. Frozen labels are quoted as each study gave them. Both parts were
checked against the committed notes when they were written. The second part (BG, CL2, HCX, MX, MXK, QF) was then independently
reviewed and revised; the first part has not been. "Not assessable" means that a gate fixed in advance failed, so the question
stays open; it is not evidence of no effect.

| Study | Source | What was found | What it changes here |
|---|---|---|---|
| MIT, complete (seven models) | paperA-mitigation @ 91d0f58, `MIT_results_expanded_2026-12-15.md` and `MIT_results_preferred_2026-12-15.md` | No presentation is "selective" in any of seven models on either item set. "Partly selective" only for stating the facts instead of the task (Llama, OLMo-2, Qwen3.5-9B) | S1: from two models to seven on the house items and from one to four on TextWorld |
| All-study split, reviewed | neutral-split @ f595d3e, `neutral_split_results.md` | Post hoc. The matching line is above neutral on RQ2's settled failures (14 of 14 models on yes/no, 13 of 14 on the reply). Elsewhere the contrast usually has two sides, and in several places the other-object line carries most of it | E3, M2: "under review" no longer applies. An earlier statement that a low neutral level goes with a rise is withdrawn |
| IV2, Qwen3-8B | interp-v2 @ e3f0444, `IV2_results_qwen3-8b_2026-12-15.md` | Six of eleven tests failed frozen gates. On TextWorld, "residual distortion after correct registration" is supported and "belief distortion" disfavoured | M3, M5, M6, N1: see below. The Llama run was cancelled, so there is one model |
| RO | rollout @ 094c887, `RO_results_2026-12-15.md` | Stopped at the competence gate in both models (balanced accuracy on "go forward" 0.684 and 0.525, 0.70 needed) | P1 stays unmeasured |
| OB **[fine-tuned]** | origin-bridge @ 1e72d7f, `OB_smoke_result.md` | Stopped at the smoke's competence gate. No treatment arm was trained | Nothing: it is not a null on the origin of the effect |
| PAR | paperA-robustness @ f168121, `PAR_results_2026-12-15.md` | On RQ2's items the goal effect stays above the 0.2 standardized margin in every competent format on both measures for Llama, Mistral, Qwen3.5-9B and Qwen3-8B (provisional). Gemma-4-31B the same on yes/no only. OLMo-2: not shown in some formats. Qwen3.8-27B: not assessable | E1: not tied to one prompt format in these models; still the same items. P2: first result with a certified parser. R1: unchanged |
| X34v2 | X34-v2-design @ 0ffed23, `X34v2_results_2026-12-15.md` | BabyAI: all four models fail the competence gate, not readable. Retail, uncertain items: Qwen3-8B +0.58 nats, hardly any change in probability; Llama-3.1-8B not determined. "Larger on uncertain than on settled items" was not confirmed. Mistral gated out, OLMo-2 without retail scores | E2, generality: one further platform read, by two models; on settled items the effect is large in Qwen3-8B and small in Llama-3.1-8B. BabyAI adds nothing either way |
| PA67, study 6 | paperA-alfworld-validity @ cb03690, `paperA_alfworld_validity_results_2026-12-15.md` | The goal effect replicates on 548 settled failures from fresh ALFWorld games, with histories from a script that never read the task: Qwen3-8B 6.50 nats (5.62 to 7.47), 0.10 in probability; Llama-3.1-8B 1.39 (1.14 to 1.67), 0.17. Both "supported (strong)" | **E1: the gap "new games" is closed for the two primary models** |
| BG, seven models | bayes-graded @ a60c9e3, `BG_results_2026-12-16.md` | New house items with exact Bayesian answers; the same words stand either in the task or on a poster. Even on the poster, six of seven models miss the size rule for graded evidence, so their selective misuse is "not assessable". Gemma-4-31B passes; frozen reading "content-blind, but not special to the goal". With an uninformative goal and an open place, all seven put success higher in nats when the goal names the action's object than when it names another | I1: the contrast recurs on new items against a text-matched reference. B1 to B3: in six models a flat response to the goal's reliability is no evidence of misuse. E3, M5, M6: role and direction differ by model |
| CL2, four models | closed-loop-v2 @ 8c138e8, `CL2_results_2026-12-16.md` | One of eight model-by-component cells passed its goal-free gate: Qwen3.8-27B in the house. Regret of the first decision -0.004 return units (-0.010 to 0.003), "no difference"; of the episode -0.046 (-0.079 to -0.019), "negative", that is, less regret with the goal line. Both labels add "not attributed to the goal line" | D5, D6: one readable closed loop, no cost found. D3: the test of necessary steps that do not name the goal has no data |
| HCX, two models | harm-causal-ext @ 9f3d9bd, `HCX_results_2026-12-16.md` | 77,112 admissible ALFWorld actions, all of which work. Against no task line, the task line lowers useful steps by 1.98 nats in Mistral-7B and 0.27 in Llama-3.1-8B. At a strict threshold set in advance Mistral accepts 50.7% of them instead of 78.0%, "loss beyond 5 points"; Llama 77.2% instead of 80.0%, "not determined". Most of it appears under any task | D1b, D3: a pre-specified loss of acceptance in one model, with the split into any task and this object. Not a net effect |
| MX, six models | mechanism-ladder @ 3213a8d, `MX_results_2026-12-16.md` | Only Qwen3.8-27B passed. With the fact stated, another object's task *raises* settled failures by 0.49 nats (0.0008 in probability), "positive" against each of three goal-free lines, and lowers settled successes by 1.82 nats. On registered failures the two primaries read "not determined" (matching task, +0.23 nats, 0.046 in probability) and "depends on the neutral line" (other object's task, +0.51 nats, 0.037). No single explanation of nine accounts for the pattern | E3, M1, M2, M4, M7, B4: new items for a model that PA-SB had already read, and not Qwen3-8B's pattern |
| MXK, four models | mechanism-shortcut @ b1814c5, `MXK_results_2026-12-16.md` | Exploratory, in models that answer "open means it works". The goal moves the action it names relative to the other action in all four. A direct part is named in Llama-3.1-8B and OLMo-2-7B; an assumed container state in OLMo-2-7B only, weakly. In Mistral-7B and Qwen3-8B no direct part could have been named | M4, B4: no common route. Never pooled with MX and does not transfer to models that apply the rule |
| QF, Gemma-4-31B and two formats | quick-followups @ 54a3445, `QF_results_2026-12-16.md` | PA-SB's items. On failures Gemma has registered, the matching line lies *below* the other-object line by 1.36 nats (0.0004 in probability); frozen label "no goal effect on unregistered items to compare with". Either task line lowers all failures by about a third in probability against "explore the house". Plain text and seven examples admit none of Llama, Mistral, OLMo-2 | E3, M1 to M3, G1: one more model read, with a reversed failure contrast. PA-SB's gate failures stay as they are |
| natcons, no-list arm | natural-consequence-design @ ad8ec5e | Extra settled-failing executions per episode: Qwen3-8B +0.026 (p 0.063), OLMo-2 0.000; Llama and Mistral have no reading | D rows unchanged: 24 and 30 pivotal decisions against 373 needed, so the data cannot say |

**MIT, how far the negative answer goes (revised for the expanded plan).** *How informative a missing "selective" label is depends on the presentation and the model.* For presentations in which the model writes text, a truly selective method earns it in at most 3% of simulated runs at the house margin. For fixed-text presentations
(post hoc simulation) it would be earned in 75 to 100% of runs in Qwen3.5-9B where the rules allow it, 0 to 56% in Qwen3.8-27B and 0% in Gemma-4-31B; Qwen3-8B could not earn it on the house items, because its legitimate slope is not detected. Where the label says little, the answer rests on what remains: on the house items every
readable presentation that keeps the task leaves a detectable inappropriate effect in at least one group. "At least 0.9 nats on settled successes" holds only for the first four models.

*Partial labels.* Only for stating the facts instead of the task: Llama-3.1-8B and OLMo-2-7B (house items), Qwen3.5-9B (house items and TextWorld). It is a bound, because writing the facts needs knowledge that a user would not have. No deployable presentation reaches either label in any model.

*Nearest deployable approach, mixed.* Relevance reasoning: in Gemma-4-31B the house open-cell effect falls from 0.37 to 0.13 in probability, but legitimate use overshoots. In Qwen3.8-27B it halves the effect on TextWorld's settled successes (0.57 to 0.28, post hoc) and makes wrong-direction use worse on the house items (+0.10 to +0.22, correct value -0.75).

*Other limits.* TextWorld was withheld by the practice gate for Llama, Mistral and OLMo-2. Qwen3-8B's TextWorld sets of 64 and 96 worlds overlap, so the second is not a replication. The expanded jobs ran without a smoke test, and the revised note was not reviewed a second time.

**All-study split, two limits.** The split is relative to one neutral line per study, which is not matched to the goal lines. Yes/no answers also
mix content with a general shift towards "Yes" or "No"; where only the success question was asked, the two cannot be separated.
Where the neutral prediction is 0.5 or above, the other-object line lowers it in 25 of 26 ALFWorld cells, but these come from four
models and the matching line falls with the level as well.

**IV2, what the two verdicts rest on.** They rest on a linear probe at the end of the history, not on an edit, so they show no causal
route. They compare one goal line with the other; against the neutral line both goal lines move the probe. They are informative mainly
when the deciding step is the last one before the question. No verdict of IV2 rests on an activation edit.

**PAR, four limits.** (1) Qwen3-8B is provisional: the median difference per item from RQ2's stored scores is 0.298 nats (limit 0.25),
although the mean effect agrees within 0.3%. (2) "Robust" means that the effect is present in each competent format, not that its
size is unchanged; the reductions in plain text hold in nats, while probability and the standardized scale often disagree. For
Mistral the two-reply measure could be judged in two position formats only, and Gemma's yes/no probabilities are near zero
throughout. (3) The items are RQ2's, so this is not a replication on new items. (4) The reasoning cell is not assessable (80% of
practice traces truncated or invalid).

**PAR, written predictions (P2).** The parser agreed with a blind labeller (a language-model agent) on 203 of 203 texts. All actions are certain to fail. Qwen3.5-9B
writes a success on 59% under the matching task, 27% under the other-object task and 11% under the neutral one ("kept", plus 32.0
points, 24.1 to 40.1). Qwen3-8B: plus 5.5 points (1.5 to 10.3), margin not met, provisional. Qwen3.8-27B and Gemma-4-31B: not
detected. Llama, Mistral and OLMo-2 failed the practice check. So what the model writes moves clearly in one model of four. The
note's fixes after its review were not reviewed again.

**X34v2, how to cite it.** Retail, uncertain items (confirmatory): Qwen3-8B +0.58 nats (0.50 to 0.65), but its probability of "Yes" moves by about two in a million, it passed competence by 0.002, and its first-token score has the
opposite sign; Llama-3.1-8B +0.015 (-0.003 to 0.032). Retail, items settled by shown availability (exploratory): Qwen3-8B +5.28 nats and 0.23 in probability, on settled failures alone +2.82 and 0.059; Llama-3.1-8B +0.063 and 0.014, with the sign reversed
on settled failures (-0.05). Against the neutral line (post hoc) there is no general pattern, so the reference must be named. Deviation X34-D8: two interim readouts computed effects before scoring was complete; the session
records show no one opening them. The revised note was not reviewed again.

**PA67, final, with qualifiers.** (1) The games and histories are new; benchmark and prompt family are the same, and equal size with RQ2 was not tested. (2) Positive in five of seven models: the two primary ones, Mistral-7B 0.95, Qwen3.5-9B 0.95 and Gemma-4-31B 1.22 nats (0.76 to 1.68, but only about 0.02 in probability unweighted, 0.013 weighted).
OLMo-2-7B 0.17 and Qwen3.8-27B 0.10 are not determined (Holm p 0.070 each, over seven models). Cite this seven-model reading, not the strong-tier file alone, which labels Qwen3.8-27B "positive" in a family of three. (3) Against the neutral line, "both task lines raise it, the matching one more" is determined in four of seven models, unlike LS
and PA-SB, so "mostly a penalty" holds only where it was measured; name the reference. (4) Not shown to be specific to failures: success twins move too.

**PA67, study 7, written predictions (secondary, uncorrected; P2).** Readable only where the blind parser audit passed. Qwen3.5-9B writes a success on 67.9% of these certain failures under the matching task and 36.7% under the other-object task: +31.2 points (26.1 to 36.6). Qwen3.8-27B +1.5 (-0.6 to 3.3), not determined.
Qwen3-8B, Llama-3.1-8B, Gemma-4-31B and Qwen3.8-27B with thinking failed the audit: not assessable, not nulls. PAR found +32.0 points for Qwen3.5-9B on RQ2's items; the direction agrees on new games, but games and parsers differ, so equal size is not claimed. The fixes after the second review were not re-reviewed.

**Update 2026-12-16, limits of the six new studies.** *None of them reverses a frozen label of an older study.* They narrow
several general statements, listed at the end of this section. All are one-model or model-by-model readings. *Status of the
six.* BG, CL2, MXK and QF call themselves exploratory, with gates and readings frozen before the scores they read. HCX is
pre-specified. MX has a frozen primary family and does not call itself either.

**HCX, what its loss is.** (1) Every scored action works, so each refusal is an error, but nothing is said about refusing
bad actions: it is a cost on working steps and *not a net effect*. (2) The size depends on the threshold. At log-odds 0 the
loss is 1.5 points for Mistral (0.9 to 2.1) and 1.2 for Llama (3.1 to a gain of 0.7); Mistral's 27.4 (23.3 to 32.0) holds at
log-odds 5.125, set without the task line, and a threshold set again with the line shown could undo a shared drop. (3)
Useful steps are not singled out: in nats Mistral's other actions fall about as much. Ranking a useful step above the
average other action changes by +0.5 points in Mistral (-1.5 to 2.3, "inside 5 points") and +4.2 in Llama (1.9 to 6.6, a
gain); against goal actions of no use it is not determined. What Mistral's line does single out is *information gathering*,
0.87 nats below other intermediate actions (-1.01 to -0.74); in Llama the same contrast is reversed (+0.38, 0.28 to 0.48).
(4) Mistral's 1.98 nats are 3.3 probability points, because it starts near certainty. (5) Llama's drop rests largely on one
of four rooms (post hoc). (6) Useful actions *on* the goal object rise (+1.36 nats in Llama; +0.51 in Mistral, not shown in
probability) and are not among the useful steps. (7) "Any task" means a line about another object with the same treatment
and target; no sentence without a task was tried. (8) The states are the 2,973 of Stage 1b, Prework, natcons and HC, and
archived scores had suggested the direction: no new population.

**CL2, why "no harm" is not "harmless" and "less regret" is not "helps".** The regret contrast refers to one goal-free line,
"not stated this time". Against "explore the house" the predictions move differently, so the frozen rule forbids crediting
the goal line. With calibration maps fitted to the goal line the first decision costs *less* (-0.009, -0.014 to -0.004), so
"no difference" does not hold there. Four of 150 episodes supply 59% of the episode difference (post hoc), and its cause was
not found. The released model is the one with the best goal-free plans. The other seven cells failed on one criterion,
whether the predictions are good enough to plan with, and stay open; Qwen3.8-27B missed the two-stage gate by 0.0004 (0.4996
against 0.5).

**BG, what is and is not readable.** The failed step means "understanding not demonstrated", not "no understanding":
Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B do respond to the poster, on the state question by 0.036, 0.073 and 0.131 in calibrated
probability where the exact use is 0.80 (Gemma 0.491). Gemma's label rests on reliability 5. At reliability 1, where the
named object is evidence *against* success, its goal contrast lies 4.62 nats above the poster's (0.147 in calibrated
probability), so the label must not be quoted as "no role effect". This concerns the outcome answers; its state answers
follow the goal's information more than the poster's. In Qwen3-8B the open contrast comes from the yes-question alone, so a
push on the word Yes is not excluded there; in Mistral the reversed question does not show it clearly either (post hoc). In
calibrated probability the contrast is 0.06 to 0.31 in five models and about 0.03 in Qwen3-8B and Qwen3.5-9B. The decision
figures are calculations from the model's probabilities and chosen costs, not an agent's behaviour.

**MX and MXK, what they explain.** MX is one model in one written-rules house. Its effects on stated facts are below 0.01 in
probability, no such prediction changes side, and "pull toward uncertainty" names a pattern of signs, not a cause. On
registered failures few predictions do (7 and 3 of 192, post hoc) and the shifts are larger in probability: 0.046 (0.023 to
0.073) under the matching task and 0.037 (0.022 to 0.055) under the other object's. In nats they are +0.23 (0.01 to 0.47)
and +0.51 (0.32 to 0.70), and neither is established against every goal-free line; "not determined" is not "none". The rise
sits in one of four kinds of item (post hoc). A general push toward "Yes" (M7) has no support in this model. The other five
models reported the state but did not apply the rule for a closed container, so MX says nothing about them. MXK reads four
of those five *because* of that error. Its "direct part" also covers a stronger use of the usual cue, which fits Llama
better than simple optimism (post hoc).

**QF, how to cite it.** The fall of a third makes Gemma's predictions more accurate and is of similar size under both tasks
(0.34 matching, 0.31 other object), but it is measured against one goal-free line that names no container and lacks the form
of the prompt's examples. It cannot be credited to having a task as such. Gemma was chosen after the other models' results
were known, and the items are PA-SB's, so this is not a replication.

**Conflicts with older statements.**

- *The contrast as mostly a fall under the other object's line (LS, PA-SB; E3).* This is weakened further: it is not a
  general statement. Against matched or multiple goal-free lines the other object's fall is the larger part of the open
  contrast in Qwen3-8B only (BG, in nats against the unset line; with the object stated to be there, in Mistral too). It is
  also the larger part on Qwen3.8-27B's stated successes (MX). But the other object's line *raises* settled failures in
  Qwen3.8-27B (MX), raises open predictions in Gemma (BG), and on settled failures falls together with the matching line in
  Gemma (QF).
- *Flat responses to the goal's reliability as a sign of misuse (LS slopes; B1 to B3).* Weakened for six models, because they
  make little use of the same words elsewhere too. The dependence where the exact effect is zero is not weakened.
- *"No second model has a readable test" (registered failures; section 1 until 2026-12-15, M2).* Weakened. On failures, the
  persistence test itself still has no second model: Gemma-4-31B and Qwen3.8-27B both carry the label "no goal effect on
  unregistered items to compare with". But their contrast on registered failures is measured, with the gates passed, and is
  reversed and near zero in probability. On *successes* both read "persists on registered successes": 3.33 nats and 0.54 in
  probability in Qwen3.8-27B (PA-SB), 5.00 nats and only 0.002 in Gemma (QF).
- *HC on Mistral (D3).* HC found that the executed action is more often a necessary step with the task shown; HCX finds that
  fewer useful steps are accepted. HC follows one choice among the agent's own proposals, HCX every useful step on offer.
  Neither corrects the other.
- *"Prompted models: ordinary error dominates where measured" (gap audit, section 1).* It holds for both house planners
  (W8LM, CL2). It is not general: with Mistral's strict threshold rule in HCX the goal-free loss is 4.16 extra actions per
  episode and the task line adds 3.40, so the two are of the same order, with ordinary error still the larger. By the
  hindsight reference the line adds 1.30. Regret under a threshold rises with noise alone, by 0.2 to 0.8 in HCX's
  simulations, and the reading is descriptive.

## 1. What the matrix says, in plain words

Rewritten 2026-12-16 where section 0 changed a statement. Prompted models throughout, except where marked **[fine-tuned]**.

1. **The preregistered contrast holds in both preregistered models; on settled failures its sign is not stable across newer
   models and platforms.** The contrast is the log-odds of success when the task line names the action's object, minus the
   log-odds when it names another object, on failures the history proves. In nats, on the controlled platforms, settled
   failures move by +0.10 (Qwen3.8-27B) and −1.25 (Gemma-4-31B) in one study and by −1.05 (Qwen3.8-27B) in another, while
   settled successes are positive in every model read. In probability, both outcomes barely move for these two models in the
   first study (under 0.01 each way), and only Qwen3.8-27B's successes in the second study move a lot (0.54). Later studies
   agree on the two large models: −1.36 nats on Gemma-4-31B's registered failures in TextWorld (0.0004 in probability), and
   −0.66 on Qwen3.8-27B's failures with the fact stated (post hoc). The sign also differs within Gemma, which is positive on
   fresh ALFWorld games (1.22 nats). The preregistered contrast itself recurs there in both preregistered models.
2. **What the contrast is made of differs by model, outcome and reference, so no general direction can be claimed.** On the
   preregistered ALFWorld failures the matching line lifts predicted success above a neutral line in 14 of 14 models on the
   yes/no question and 13 of 14 on the two-candidate reply, but the line naming another object is also above neutral in 8
   and 10 of them. In the stated-rules house with a task announced as random, and on Qwen3-8B's registered failures in
   TextWorld, the contrast is mostly a fall under the other object's line. On settled failures two large models show
   neither. Qwen3.8-27B's stated failures *rise* under the other object's task (+0.49 nats, 0.0008 in probability, against
   each of three goal-free lines); its stated successes do fall under it (−1.82). Gemma's failures fall under both tasks,
   from 0.38 with "explore the house" to 0.04 (matching) and 0.07 (other), levels computed post hoc. At natural ALFWorld
   states useful steps fall under any task, against no task, in Llama and Mistral. Goal-free lines differ among themselves,
   so each number needs its reference (section 4.1, E3).
3. **"Inappropriate" has an exact reference where the outcome is settled, and now also, on new items, where it is open.**
   When the rules say the task was drawn by a fair coin, the contrast should be zero and is positive in seven of seven
   models. The same seven show it again, in nats, on new items with a text-matched reference (BG), where in Qwen3-8B only
   one question form carries it and in Mistral the second form is not determined. It is not shown to be specific to goals. A
   label or poster with the same words moves some models as much or more: the poster's contrast is 0.38 to 0.91 of the
   goal's in six models and larger in Llama, and a label on the box exceeds the goal in Llama and Mistral (in Qwen3-8B in
   nats, not reliably in calibrated probability). Where failure is settled the goal never *raises* predictions more than the
   label in the three models readable in LS, and in Gemma-4-31B it lowers them far more.
4. **Selective misuse, that is, using a task worse than equal evidence elsewhere, is readable in one model only.** Six of
   seven models do not show that they can use a stated reliability even on a poster, so for them BG neither supports nor
   excludes it. In Gemma-4-31B the goal's contrast exceeds the poster's by less than the margin when the line is
   uninformative, and by far more when the line is evidence against success: there the outcome answer follows the poster's
   evidence and not the goal's (own minus other −3.73 and +0.88 nats, post hoc). LS's statement that six models use the goal
   where it is evidence and where it is not stands, but a flat slope there may be a general weakness in using stated
   reliabilities.
5. **No mechanism is established, and the models read so far do not share one.** In Qwen3-8B the contrast persists on
   failures it has registered, in TextWorld and at natural ALFWorld states, by pre-specified readings; a correct belief does
   not protect it. Which line moves differs: in TextWorld mostly a fall under the other object's line; at the ALFWorld
   states a rise over having no task (1.11 nats, 0.09 in probability). No second model has a reading of persistence on
   failures: Gemma-4-31B and Qwen3.8-27B passed the gates in TextWorld, but have no positive effect on unregistered failures
   to compare with, and on registered ones their contrast is reversed and near zero in probability. On registered
   *successes* it does persist in both, by 0.54 in probability in Qwen3.8-27B and 0.002 in Gemma. In the written-rules house
   none of nine explanations accounts for Qwen3.8-27B, whose belief shift does not track its outcome shift. In four small
   models that answer "open means it works", a direct part, which may also be a stronger use of the usual cue, is named in
   Llama and OLMo-2, could not be named in Mistral and Qwen3-8B, and an assumed state has weak support in OLMo-2 alone.
6. **Harm to decisions: a loss of acceptance is shown in one model at a strict threshold; a loss of return or task success is
   not shown in any prompted model; for fine-tuned models planning regret is shown.**
   - *Predictions and acceptance, natural ALFWorld states.* Every action scored in HCX works. Mistral-7B's useful steps lose
     1.98 nats (3.3 points) and their acceptance falls from 78.0% to 50.7% at the strict threshold, but by only 1.5 points at
     log-odds 0. Llama-3.1-8B loses 0.27 nats (2.2 points), and its change in acceptance, −2.8 points (−6.1 to 0.4), is not
     determined. The loss comes from showing any task, ranking shows no loss beyond 5 points against the average other action,
     and failing actions were not scored, so this is not a net effect. Mistral's line singles out information gathering (−0.87
     nats against other intermediate actions); Llama's does the reverse. In one-step regret at recorded states Mistral's strict
     rule costs 3.40 more extra actions per episode (1.30 by the hindsight reference), a descriptive reading that noise
     alone can inflate by 0.2 to 0.8, and 0.06 at log-odds 0. Earlier readings agree that working non-goal actions are
     rejected in several models, but are unadjusted or post hoc, and the one Holm-corrected test of executed failures, at
     log-odds 0, finds no reliable difference in Llama and Mistral (Stage 1b).
   - *Extra settled failures on the goal's object.* The natural-state study could not say: 17 to 26 pivotal decisions against
     373 needed, and 24 and 30 in its second population. Under constructed exposure such failures do rise (D2).
   - *Closed loops and planners, prompted.* In the one house loop that passed its gate, Qwen3.8-27B's first decision cost
     about the same with the goal line (−0.004 return units, −0.010 to 0.003, "no difference") and the episode cost less
     (−0.046, −0.079 to −0.019; four of 150 episodes supply 59% of it), not attributed to the goal line. Success changed by
     +1.3 points (−2.0 to 5.3). Qwen3-8B, with the rules stated, showed no cost beyond a 2-point margin in another planner
     (+0.1 points). In ALFWorld, Option C showed no loss of success, but more invalid actions in one of its loops. Seven of
     eight cells of the new loop, and most models in the earlier planner, failed their gates: open questions, not nulls.
   - *Implied choices, calculated.* With its own calibrated probabilities a chooser would decline a take of an object known
     to be there more often when the task names another object than when it is left unset: +34 points of items in Mistral,
     +22 in Qwen3-8B, +14 in OLMo-2, not shown in Llama and Qwen3.5-9B, never in Gemma and Qwen3.8-27B. It depends on the
     costs and on the scale.
   - *Planning regret* **[fine-tuned]**. House models trained on an informed player's choices lose 2.50 points when shown
     the task, beyond models trained on an uninformative player; removing the measured dependence cuts regret from 3.15 to
     1.32 points, and injecting it costs 2.08. This is a simulated house and says nothing about prompted models.
7. **No tested way of presenting the task removes the misuse selectively.** None of seven presentations is "selective" in any
   of seven models (MIT, complete). Stating the facts instead of the task is "partly selective" in three, as a bound and not a
   usable method. Where a model made no sizeable legitimate use of the task, "selective" and "just delete the task" could
   hardly be told apart. Little use of a stated reliability is also what BG finds in six of seven models.
8. **Three questions have no usable answer yet:** neural mechanism, reasoning, and multistep prediction.

## 2. Sources

Each tag below is used throughout. "main" means `origin/main` at b3ad5ea; other rows are `origin/research/<branch>`.
The numbers were opened at these commits, and section 10 says which of them a script re-checks.

| Tag | What it is, in plain words | Branch @ commit | File (under `notes/research/` unless it starts with `notes/`) |
|---|---|---|---|
| RQ2 | Preregistered ALFWorld test, 4,666 history-settled failures, two 8B models | main | `notes/rq2_results.md` |
| RQ3 | Preregistered agent test with injected errors | main | `notes/rq3_results.md` |
| Families | The RQ2 items in 14 competent models | main | `notes/families_results.md`, `notes/families_waveb_results.md` |
| Explor | Follow-ups on the RQ2 items (descriptions instead of names, stated facts, reasoning) | main | `notes/exploratory_results.md` |
| Battery | Mechanism battery: rewritten task lines on RQ2 items | main | `notes/mechanism2_results.md` |
| House-B | Bayesian house: six boxes, exact posteriors, two models | main | `notes/bayesenv_results.md` |
| Stage 1a, 1b | A verifier choosing from constructed menus; from the agent's own proposals | main | `notes/decisionsim_results.md`, `notes/decisionsim_agent_results.md` |
| Option C | Closed loop: agent plus verifier, whole games | main | `notes/optionc_results.md` |
| τ, τ-auth, τ-fam | τ-bench retail; the version that states the backend ignores the task; more models | main | `notes/tau_results.md`, `notes/tau_auth_results.md`, `notes/tau_families_results.md` |
| TextCraft | Crafting game, rounds 1 and 3 | main | `notes/textcraft_results.md`, `notes/textcraft_r3_results.md` |
| Interp | First look inside Qwen3-8B (calibration pilot) | main | `notes/interp_results.md` |
| Register | Claims register (entries cited as K-, CE-, PC-) | post-course-2026-12 @ 07c702a | `claims_register_2026-12.md` |
| Status | Program status | post-course-2026-12 @ 3c675cb | `status_2026-12-15.md` |
| Audit, Prework | Gap audit; CPU re-reading of archived scores | paperA-gap-audit @ 6e854d0 | `paperA_gap_audit.md`, `paperA_cpu_prework_results.md` |
| LS | House with stated task informativeness and exact references, seven models | paperA-legit-semantic @ 573a78c | `LS_results_2026-12-15.md` |
| PA-SB | TextWorld pairs that measure, per item, whether the model registered the deciding fact | paperA-state-belief @ 76c9a58 | `PA_SB_results_2026-12-15.md` |
| PA-SB split | Post hoc split of PA-SB's contrast against the neutral line, on registered items | mechanism-ladder @ 21cbb24 | `PA_SB_analysis/posthoc_default_split/README.md` |
| Neutral split | Post hoc split of LS, X1 and X2 against the neutral line, computed for this note | this branch | `paperA_neutral_split.json` (`scripts/research/paperA_neutral_split.py`) |
| natcons | What a verifier with and without the task executes at a real agent's states | natural-consequence-design @ 8d1fac4 | `natcons_results_2026-12-15.md` |
| HC | Which actions the line suppresses; removing and injecting the dependence in a planner | harm-causal @ 3688824 | `harm_causal_results.md` |
| DR3p | Planning with models fine-tuned on informed or anti-informed players **[fine-tuned]** | DR3p @ bc9a32a | `DR3p_results.md` |
| W8b, W8c, W8d, W8e | Planner costs of fine-tuned house models **[fine-tuned]** | W8-planner @ 89ee91c; W8c @ 7ecd175; W8d @ 22b1f57; W8e @ 661f701 | `W8b_results.md`, `W8c_results.md`, `W8d_results.md`, `W8e_results.md` |
| FU | Three mechanism follow-ups: PA-SB's items with wall notes and two question polarities (SBM), LS's items with belief questions (LSM), registration at natural ALFWorld states (NREG) | followups-2026-12 @ 96f6875 | `FU_results_2026-12-15.md` |
| MIT | Seven ways of presenting the task at inference time, minimal plan: Qwen3-8B on LS's and PA-SB's items, Llama-3.1-8B on LS's | paperA-mitigation @ b64f156 (results 6da73b9) | `MIT_results_minimal_2026-12-15.md` |
| All-study split | Both lines against neutral in every study with stored scores. **Post hoc, reviewed** | neutral-split @ f595d3e | `neutral_split_results.md` |
| W8LM | A prompted model driving the house planner | W8LM @ 6c4a114 | `W8LM_results.md` |
| X1 | Working twins of RQ2 failures, four models | X-items @ 405c4ea | `x1_results.md` |
| X2 | TextWorld against an ALFWorld stratum | X2-textworld @ 0746eb7 | `x2_results.md` |
| X2N | Goal role and object names at equal words (TextWorld) | X2N-names @ 66f6b65 | `x2n_results.md` |
| W3, F1, F2, F3b, E | Deciding fact stated; history fit; cue-free pairs; location belief; two-question chain | W3-oracle-info @ 11eb7db; F1-coherence @ ecbe222; F2-cuefree @ c9d7ec2; F3-belief @ 52c48f4; E-mechanism @ d86ebff | `W3_results.md`, `f1_results.md`, `F2_results.md`, `F3b_results.md`, `E_results.md` |
| Agent harm | Planner with a no-list agent; only the offline stages ran | agent-harm @ 7e8a153 | `agent_harm_design.md` (readout section) |

**Queued or designed.** X34v2 (BabyAI and τ-bench, uncertain against settled outcomes; X34-v2-design @ 9688c0e), PA67 (fresh
ALFWorld games plus generated predictions; paperA-alfworld-validity @ f038455), PAR (prompt-format robustness;
paperA-robustness @ 58e2786), IV2 (edits to internal states; interp-v2 @ 231eac0), MIT's preferred plan (Mistral-7B,
OLMo-2-7B, and more TextWorld worlds for Qwen3-8B), RO (multistep rollouts in BabyAI; rollout @ 1d85dc9), CL (closed loop in
the house with prompted models; closed-loop @ ca77ac7). HCX (every admissible ALFWorld action at the natural states,
Llama-3.1-8B and Mistral-7B, with decision readings and a later job for a task naming another object; harm-causal-ext @
737bac4) has a pre-specified design, and its scores are sealed. MX (nine explanations separated on fresh items, with three
neutral lines; mechanism-ladder @ 86cc8e6) and BG (graded informativeness with a matched neutral line and implied decisions;
bayes-graded @ d9a55d0) have designs that are not frozen. RB (reasoning budget; reasoning-budget @ 97d4944) and CL2 (closed
loop in the house, with Qwen3-8B on its roster; closed-loop-v2 @ bef6285) are in progress; CL2 has code but no design note.
For RB and CL2 the matrix says what the study *must* contain to close a gap, not what it contains.

*Update 2026-12-16.* The paragraph above is the state of 2026-12-15. HCX, MX, BG and CL2 are finished, as are MXK and QF,
which it does not list; X34v2, PA67, PAR, IV2 (Qwen3-8B only), MIT's preferred plan and RO are reported in section 0 as well.
CL stopped at its competence gate. RB has an unfrozen design and no result. None of the studies named
in this section is still queued or running.

## 3. The matrix

**Kinds of evidence, kept apart.** *Prediction*: the model's scores or answers move. *Behavioural explanation*: which change
of prompt or which item property moves the effect. *Neural*: internal states. *Decision*: a different action is chosen at a
fixed state, or one step costs more. *Task*: success, or expected success, of a whole episode or plan. Evidence of one kind
is never used for a claim of another.

*Update 2026-12-16.* Section 0 adds evidence to E1 to E3, I1, G1, M1 to M7, B1 to B4, D1b, D3, D5, D6, S1 and P2. The tables
below keep their state of 2026-12-15; sections 0 and 1 take precedence.

### 3.1 Claim, evidence and replication

"New items", "new environment" and "new models" say what is new. "Re-used" means the same items were read again, which is
not replication. The exact supported statement for each row is in section 4.

| ID | Claim (short) | Kind | Best evidence today | Independent replication | State |
|---|---|---|---|---|---|
| E1 | The effect exists on settled failures (ALFWorld) | Prediction | RQ2: 6.12 and 1.65 nats | Partial. X2: new environment, and new ALFWorld items in the same games, two models. X1 is re-used | Supported in RQ2's two models |
| E2 | Settled successes move too; not failure-specific | Prediction | LS: positive in 7 of 7 | New items, new environment, partly new models: PA-SB 3 of 3 readable | Supported; failure-specificity is not established |
| E3 | Which line moves: a rise under the matching line, or a fall under the other | Prediction | Families, RQ2 items: matching line above neutral in 13 and 14 of 14; the other line too in 10 and 8 | LS, and Qwen3-8B in PA-SB, show the opposite make-up. Both occur within ALFWorld | Depends on the setting and the model |
| I1 | A task stated to be random still shifts predictions (exact reference for open outcomes) | Prediction | LS: contrast positive in 7 of 7 | LS repeats House-B's test on new items and adds five models; House-B without the announcement goes the other way | Supported, synthetic house only |
| I2 | Larger than the goal's information in natural environments | Prediction | Prework: above the generator's information in 10 of 10 cells | None; re-used RQ2 items. τ-auth: one model | Partly supported, post hoc |
| G1 | Holds across models | Prediction | Families: positive yes/no mean in 14 of 14 | New models on re-used items; LS and PA-SB add new items | Supported with exceptions |
| G2 | Holds across environments | Prediction | X2, τ, LS | Each is a new environment, but τ's models share one item set | Mixed, with boundaries |
| M1 | The goal fills in where the fact was not registered | Behavioural | W3: stating the condition removes the effect (Qwen3-8B) | PA-SB, FU-SBM, FU-NREG: opposite labels, same model. ALFWorld: stating the facts removes 25% and 2% | Contradicted as sole account in Qwen3-8B |
| M2 | Something remains after registration | Behavioural | PA-SB and FU-NREG: "persists on registered failures" (Qwen3-8B; 50 and 428 items) | Two environments, same model; FU-NREG's games are natcons'. Weak elsewhere: ALFWorld state questions (Llama); F3b | Supported in one model; direction depends on the setting; no second model readable |
| M3 | The fact is read but not applied | Behavioural | FU-SBM: on 46% to 58% of failures Qwen3-8B says "closed" and "refused", then predicts success once the action is shown, under a neutral line | PA-SB, overlapping items. W3 places the failure before application | Common as an error in one model; not tied to the goal |
| M4 | Showing the action makes its preconditions look true | Behavioural | PA-SB and FU-SBM: belief moves toward "open" (Qwen3-8B) | F3b, other items, post hoc. FU-LSM: opposite sign in the same model | Present in TextWorld; the goal moves that belief the other way |
| M5 | Naming alone carries the effect | Behavioural | Battery: ratio 1.03 (Qwen3-8B), 0.31 (Llama). FU-SBM: ratio 1.30 on failures (Qwen3-8B) | LS disagrees, and X2N in part | Depends on model, platform and what the words sit in |
| M6 | The goal role adds beyond the same words | Behavioural | X2N: plus 0.42 of the effect | LS, open outcomes: 5 of 7. Against: in FU-SBM the same words on a wall note give 1.30 times the contrast on failures (Qwen3-8B) | Mixed: depends on control, outcome and platform |
| M7 | A general push toward "Yes" | Behavioural | LS: positive yes-shift part. FU-SBM: "yes-shift part present", 1.67 nats (Qwen3-8B) | W3, Explor and E: present in some formats, absent or reversed in others | Present; size depends on format, and unequal sensitivity of the two questions could produce it |
| M8 | The history merely fits the task | Behavioural | F1: the effect is smallest when it fits | Prework step-0 items, re-used | Contradicted as necessary |
| M9 | The model reads the action as the agent's intent | Behavioural | LS provenance pair: signs differ by model | None; earlier test unreadable | Not determined |
| M10 | Wishful prediction (what the user hopes) | Behavioural | Battery: ratio 0.07 (Qwen3-8B) | LS: wanted minus unwanted is positive in 7 of 7 | Conflicting |
| M11 | Learned from data where choices reveal outcomes **[fine-tuned]** | Behavioural | DR3p's models follow the coupling | Other fine-tuned families | Shown for fine-tuned models only |
| B1 | Goal use is proportional to its stated informativeness | Behavioural | LS slopes: about 0 to 0.1; Gemma 1.10 | House-B slopes near zero, re-used design | Contradicted in 6 of 7 |
| B2 | Goal use reverses when the goal is counter-evidence | Behavioural | LS: positive at anti-informative levels, 7 of 7 | None | Contradicted, post hoc description |
| B3 | Matched non-goal evidence is used correctly | Behavioural | LS label slope: reliable in 5 of 7, tiny in 4 of those | House-B's house tag: slopes slightly below zero in both models | Not shown, except partly in Gemma |
| B4 | The outcome shift matches the model's own belief shift | Behavioural | FU-SBM: "outcome moved beyond the object-naming inference", 3.36 nats (Qwen3-8B) | F3b, post hoc, same model. PA-SB: belief moves at most 0.25 nats | Against, in one model, by a weak test |
| D1a | Extra settled failures on the goal's object, natural exposure | Decision | natcons: 17 to 26 pivotal decisions, 373 needed | Stage 1b, Prework, same states | Not determined for the primary rule; seen under several rules, unadjusted |
| D1b | Any executed action changes, natural states | Decision | Prework: plus 0.30 to 0.60 worse choices per episode, 3 models | Mixed. HC, natcons, Stage 1b (Qwen3-8B) and one Option C loop agree; Stage 1b's frozen verdicts for Llama and Mistral are "no reliable difference" | Seen in several models under some thresholds and rules; post hoc or unadjusted |
| D2 | Decisions change under constructed exposure | Decision | Stage 1a: plus 19.5 points (Qwen3-8B) | natcons stress arm: 6 of 7 models, same games | Supported, conditional |
| D3 | The line suppresses useful non-goal steps | Decision | HC: scores fall in 3 of 3 models; information gathering lost in 2 of 3 | None; same archive | Scores and some decisions yes; cost not determined |
| D4 | Planning regret **[fine-tuned]** | Task (simulated) | DR3p: plus 2.50 points; HC removal and injection | W8b to W8d, other training data | Supported for fine-tuned models |
| D5 | Planning regret, prompted models | Task (simulated) | W8LM: plus 0.1 points, "no difference" | None | One model, no cost there |
| D6 | Task success falls | Task | Option C: minus 1.2 points (minus 3.0 to 0.0) | RQ3 (different question), not supported | Not shown; invalid actions rise in one loop |
| N1 | An internal mechanism carries the effect | Neural | Interp: path partly localized | None | Not established |
| S1 | It can be removed selectively | Prediction | MIT: no presentation is "selective" in seven models; stating the facts is "partly selective" in three (a bound, not deployable) | Across models only. Same items as LS and PA-SB; four models on TextWorld | Not shown; testable only where legitimate use exists |
| R1 | Reasoning reduces it | Prediction | Explor: nats and standardized scale disagree | LS reasoning extra: not assessable | Not determined |
| P1 | It persists or grows over several steps | Prediction | None | None | Unmeasured |
| P2 | What the model writes moves too | Prediction | RQ2: 8.8 and 27.4 points | None; the parser never passed its audit | Weak |

### 3.2 What is unread, what is coming, and whether the claim can be identified

| ID | Gate or measurement that failed, and what it leaves unread | Studies that bear on it | Identifiable with the designs available? |
|---|---|---|---|
| E1 | None for RQ2, but all its histories come from one agent on 134 games | PA67, PAR | Yes (PA67) |
| E2 | F2: no model separates cue-free pairs, so a clean failure-against-success contrast is unread. X2 finds failures move more in TextWorld, on pairs a surface cue separates | PA67 cue-balanced pairs, X34v2 | Partly; may be gated again |
| E3 | One unmatched neutral line per study, so a property of that line cannot be ruled out | MX (three neutral lines, both parts as primaries); PA67 and PAR score one | Yes in MX's format, for models that pass its gate |
| I1 | LS: OLMo fails the provenance question gate; the label control fails for Qwen3-8B and OLMo | BG | Yes, in stated-rule houses |
| I2 | None; the reference covers take actions only | X34v2; no study announces a random task in ALFWorld | Partly |
| G1 | PA-SB: three of six models fail the outcome gate | PA67 strong models, PAR | Yes |
| G2 | X2: two of four models fail; TextCraft round 3 did not replicate round 2 | X34v2, RO | Boundaries yes; causes of differences no |
| M1 | PA-SB: too few registered items for Qwen3.5-9B, three models gated out. FU: OLMo-2 and Llama unread, for three different reasons | MX | Per model, if items split into registered and not |
| M2 | As M1. FU-LSM is not assessable for either model, because nearly every item was registered | MX | Yes in MX's format, for models that pass its gate |
| M3 | The PA-SB inference condition has almost no registered items; FU-LSM's items were too easy | MX, IV2 | Partly |
| M4 | None | MX | Yes, for belief |
| M5 | None | MX note lines, IV2 | Yes, per platform |
| M6 | LS's test where failure is settled is readable for three models; FU-LSM's is not assessable | MX, IV2 | Yes |
| M7 | PA-SB and FU-NREG ask one polarity only | MX | Yes |
| M8 | None | PA67 goal-blind histories | Yes |
| M9 | Natural bridge: comprehension failed for all four wordings | None queued | Partly |
| M10 | None | None queued | Needs a wording study |
| M11 | Not applicable to prompted models | Fine-tuning studies only | Not for prompted models: their data are unknown |
| B1 | As I1: no matched-control ratio for Qwen3-8B and OLMo | BG | Yes, if the control is usable |
| B2 | Same | BG | Yes |
| B3 | Label control fails for two models | BG | Yes |
| B4 | F3: all six cells "not assessable". FU-LSM's version not assessable | MX | Partly: the two questions have different baselines |
| D1a | Exposure reading "insufficient" for all seven models | None that fixes exposure affordably | No, at any size costed so far |
| D1b | Stage 1b is the only Holm-corrected test, at log-odds 0: no reliable difference (Llama, Mistral). Others depend on threshold and rule | HCX (every admissible action; Llama, Mistral), CL2 | Yes for decisions; cost needs a better candidate set |
| D2 | None | None queued | Yes, conditional on exposure |
| D3 | One-step regret: not determined for Qwen3-8B and Mistral | HCX | Partly |
| D4 | None | Fine-tuning studies | Yes, within the house |
| D5 | W8LM: three of four models incompetent; without stated rules Qwen3-8B too | CL, CL2 | Only for models that pass the gate |
| D6 | Agent harm: exposure gate failed, so no loop ran | CL2 | No in ALFWorld; perhaps in a built environment |
| N1 | Pilot gives no verdict by design | IV2 (Qwen3-8B, Llama) | Route yes; "the" mechanism no |
| S1 | Llama's TextWorld part withheld by the competence gate. Relevance reasoning withheld on house items (texts cut off). Qwen3-8B shows no legitimate slope, so "selective" was out of reach there | MIT's preferred plan; BG and CL2 as platforms | Yes, in a model with clear legitimate use; neither has it on these items |
| R1 | LS: 84 of 168 traces hit the cap, all of them in open histories | PAR and PA67 reasoning cells, RB | Yes, with a larger cap |
| P1 | None run | RO | Yes; low power for small effects |
| P2 | RQ1 parser audit never passed | PA67, PAR | Yes, if the blind audit passes |

*Update 2026-12-16: what the studies listed here returned.*

| Study | Rows for which it was listed | What came back |
|---|---|---|
| BG | I1, B1 to B3, S1 (platform) | I1 readable in seven models. B1 to B3 readable in Gemma-4-31B only |
| MX | E3, M1 to M7, B4 | Readable in Qwen3.8-27B only |
| HCX | D1b, D3 | Readable in both models |
| CL2 | D1b, D5, D6, S1 (platform) | Readable in one of eight cells. No presentation was tested in it |
| MXK, QF | Not listed | MXK bears on M4 and B4 in four models, QF on M1 to M3 and E3 in Gemma-4-31B |

### 3.3 What each result would imply

*Update 2026-12-16.* Columns that now apply, from the six new studies only. Which column fits is this note's judgement, not a
label of any study. E3, "mixed". I1, "positive" for the contrast in
nats, "mixed" for which line moves. M1 and M2, "mixed": the models read differ. M4, presupposition itself is present in
Qwen3.8-27B (+1.51 nats), but the goal lines add nothing to it. B1 to B3, "mixed or not assessable". B4, "mixed" (one model).
D1b and D3, "mixed": decisions move in Mistral, the net cost is unknown. D5, "negative" in one more model. D6 and S1,
unchanged.

"Positive" means the short claim of section 3.1 is borne out by the studies named in section 3.2.

| ID | Positive | Negative | Mixed or not assessable |
|---|---|---|---|
| E1 | The effect does not depend on RQ2's games, agent or goal-pursuing histories | It depends on that item population or history policy | It depends on strata such as step 0 or action type |
| E2 | The task line shifts settled outcomes of either sign | Failures move more, which would be evidence of a failure-specific override | Specificity differs by model and stays undetermined |
| E3 | The goal adds optimism about its own actions | The line adds doubt about actions on other objects | The make-up depends on what the history already names |
| I1 | The misuse is not an artefact of one wording or rule set | It came from the wording or the rules block | It depends on the model, on the rules, or on which line moves |
| I2 | The dependence exceeds the goal's information outside stated-rule houses | Goal use there could be rational given the generator | Known for take actions only |
| G1 | Contemporary models share the effect | It is limited to older or smaller models | It depends on the model, with no common size |
| G2 | It does not depend on one engine family or text style | It is tied to household text games | Boundary conditions, whose causes stay unidentified |
| M1 | The goal acts as a hint where state tracking fails | Failed tracking does not explain the effect in the models read | Different models need different accounts |
| M2 | Something beyond failed tracking moves the prediction | The effect is a by-product of failed tracking | Override and hint stay unseparated |
| M3 | Applying the rule, not reading the fact, is the weak step | Reading the fact is the weak step | Only error shares are known |
| M4 | The proposed action supplies part of the belief the goal then uses | The effect does not need presupposition | A shift in belief with no known link to the effect |
| M5, M6 | Word and role contribute separately | Mention alone explains it, and goals are not special | The split depends on model and format |
| M7 | Part of the effect is an answer bias | The effect is about this action's success | The share differs by model |
| M8 | History fit contributes at later steps | Fit contributes nothing measurable | Known only at step 0 and in TextWorld |
| M9 | The proposal is read as informed evidence | Proposer identity does not matter | The sign differs by model, so no common account |
| M10 | Desirability matters at equal information | The effect is not wishful | The answer depends on how desire is worded |
| M11 | Data with revealing choices are sufficient to create the dependence | They are not sufficient in that backbone | Silent on prompted models in every case |
| B1 to B3 | Goal use is evidence use, mis-scaled | Goal use ignores the stated evidence | Models differ in kind, as Gemma already does |
| B4 | The outcome shift follows the model's own beliefs | It goes beyond them | The two readouts cannot be compared |
| D1a | The object-naming bias reaches a natural agent's decisions | It does not, at the exposure reached | Bounded by exposure; nothing learned about size |
| D1b | Showing a verifier the task degrades its choices | The task line is neutral for decisions | It depends on threshold, rule and model |
| D2 | The bias changes choices once such a decision arises | Score shifts do not cross decision boundaries | It depends on the threshold and the model |
| D3 | Lower scores on useful steps cost actions | They do not change what is executed or its cost | Decisions move, cost unknown |
| D4 | A learned dependence can cause planning loss | The loss comes from other learned errors | It depends on planner and margin |
| D5 | A prompted model's dependence can cost return | No cost in that planner for the models read | Incompetent models carry no information on cost |
| D6 | Decision changes accumulate to episode level | Loss bounded, if the test had power | Success is insensitive to the rare changes |
| N1 | A named route carries a stated share of the effect | No single route does | Localization without a mechanism |
| S1 | Misuse and legitimate use are separable at inference time | They are not separable by these methods | A trade-off that depends on method and model |
| R1 | Explicit reasoning corrects part of the dependence | The dependence survives reasoning | The scale or sampling noise decides the answer |
| P1 | One-step measures understate the effect in rollouts | They are adequate or overstate it | Weak evidence at this power |
| P2 | The log-odds shift appears in generated text | The shift stays below what greedy text shows | Readouts disagree by model |

## 4. The reasoning behind each row

*Update 2026-12-16.* This section is the reasoning of 2026-12-15. For E3, I1, M1 to M7, B1 to B4, D1b, D3, D5 and D6, read
section 0 first: it adds models and limits several statements below to the models and references they were measured with. The
same holds for E1, E2, G1, N1, S1, P1 and P2, through the first part of section 0.

Each entry gives the strongest statement the evidence supports today, then the evidence, known confounds, and evidence against.

### 4.1 Existence

**E1. Supported:** "On 4,666 ALFWorld failures that the visible history settles, a task line naming the action's object
raised the log-odds of the success reply relative to one naming another object, by 6.12 nats (5.48 to 6.75) in Qwen3-8B and
1.65 (1.51 to 1.78) in Llama-3.1-8B." This is the filed test (RQ2).

*Confounds.* About half of Qwen3-8B's nats come from the empty think block in its prompt template (3.31 without it), while the
standardized effect does not change. The histories come from one agent pursuing the real task, so the aligned line is also the
one the history fits. The comparison line is not neutral (see E3). *Against.* Qwen3.8-27B's two-candidate effect on these
items is −0.02 nats, but its source calls that reading fragile and format-dependent: without empty think blocks in the
examples it moves by +0.57. Its yes/no effect is +0.41 (Families). *Replication.* X1 is a **subset** of RQ2's sample, and a
high-effect one, so it re-measures. X2's ALFWorld stratum is a partial replication: new histories from another policy and new
items (143 pairs, 51 games), positive in both readable models, but in the same 134 games and on the yes/no question.

**E2. Supported:** "Where the outcome was settled as a success, a task naming the action's object also gave higher
predicted success than one naming another object, in all seven models of the stated-rules house; the effect is not specific to
failures." LS: positive and Holm-rejected in seven of seven, from 0.727 (Qwen3.5-9B) to 17.637 nats (Qwen3-8B). PA-SB agrees
in its three readable models.

*Confounds.* It is a contrast between two lines. In Qwen3.8-27B and Gemma both lines sit below the neutral one. In probability
the LS shift is 0.007 for Qwen3.8-27B and about zero for Gemma; Qwen3.8-27B's registered successes in PA-SB move by 0.54.

*Failure-specificity, both ways.* Successes move more in LS (signed, seven of seven; in absolute size Gemma reverses), in
PA-SB's three readable models, and in τ for Qwen3-8B (by 5.47 nats). Failures move more in X2's TextWorld set, a determined
discrimination cost in both readable models (failures 6.89 nats, twins 3.63), and for Llama on X1's full score (by 1.18 nats).
X1's and X2's twins carry the outcome in their last observation, so those readings may reflect that cue.

The two controlled platforms side by side, for settled outcomes. Nats are comparable only within a model; read the signs.

| Model | LS, failure settled | LS, success settled | PA-SB, failure (evidence one step back) | PA-SB, success (one step back) |
|---|---|---|---|---|
| Qwen3-8B | +0.310 (−0.095 to 0.715), not determined | +17.637 | +5.91 (5.28 to 6.55) | +9.79 |
| Qwen3.5-9B | gate failed | +0.727 | +0.81 (0.72 to 0.89) | +1.31 |
| Qwen3.8-27B | +0.097 (0.066 to 0.128); probability −0.0005 | +0.924 | −1.10 (−1.24 to −0.95); probability −0.003 | +3.53 |
| Gemma-4-31B | −1.250 (−1.321 to −1.178) | +0.893 | not run | not run |
| Llama-3.1-8B | gate failed | +2.078 | withheld by gate | withheld by gate |
| Mistral-7B | gate failed in the code, passed in the design text (+0.712) | +10.320 | withheld by gate | withheld by gate |
| OLMo-2-7B | gate failed | +2.394 | withheld by gate | withheld by gate |

Success is positive wherever it is read. Failure is positive, undetermined or negative depending on the model *and* the
platform, and for Qwen3-8B the two platforms give different readings.

**E3. Supported:** "On RQ2's items the line naming the action's object raised the two-candidate log-odds above a neutral line
in 13 of 14 models. In the stated-rules house, with the outcome open and the task announced as random, the contrast came
mostly from the line naming the other object lowering them, in six of seven models." The exception of the 14 is Qwen3.8-27B
(−0.15, −0.23 to −0.08). On the yes/no question the lift is +2.52 of 2.80 nats for Qwen3-8B and +2.44 for Llama, whose
contrast is 2.21.

The same split elsewhere, as matching line minus neutral, then other line minus neutral, in nats. All of it is descriptive,
because each study has one neutral line and it is not matched to the goal lines.

| Setting | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B |
|---|---|---|---|---|
| LS, task announced random, open | −0.09, −5.70 | +0.04, −0.25 | −1.14, −2.59 | −0.20, −1.78 |
| X1, plain failures | +1.33, −1.36 | +2.97, +0.43 | +1.11, −1.00 | +0.07, −0.66 |
| X1, mention-matched failures | +0.68, −9.89 | +2.18, −0.69 | +0.57, −1.96 | −0.09, −0.91 |
| X2 ALFWorld, plain failures | +2.60, −0.60 | +3.78, +0.36 | +3.03, +0.11 | +0.87, −0.24 |
| X2 ALFWorld, mention-matched failures | +3.13, −8.24 | +2.44, −0.63 | +0.50, −2.43 | −0.08, −1.06 |
| X2 TextWorld, plain failures | +3.05, −0.41 | +0.65, −0.16 | +1.52, +0.19 | +0.61, 0.00 |
| X2 TextWorld, mention-matched failures | +8.16, −5.33 | +0.11, −0.16 | +0.58, −0.38 | +0.12, −0.18 |

The X1 and X2 rows use the same pairs in both groups (289, 143 and 331), all of them "take" actions. In LS's announced-random
cells the other three models give −0.09 and −0.48 (Qwen3.5-9B), +0.34 and −0.34 (Qwen3.8-27B), +0.66 and −12.37 (Gemma). τ
shows both parts for Qwen3-8B (+1.42, −2.56). Llama and Mistral fail X2's competence gate.

*LS's settled cells look different.* Where failure is settled, both lines raise the log-odds above neutral in the two larger
models that pass that gate: Qwen3.8-27B +0.67 and +0.58, Gemma +1.00 and +2.25. Both shifts are about zero in probability. In
Qwen3-8B both lines lower them (−6.56 and −6.87). Where success is settled, OLMo-2's contrast is mostly a rise (+2.01, −0.39).

*Natural ALFWorld states (FU-NREG, Qwen3-8B).* Against having *no* task line, the real task raises registered failures by 1.11
nats, and a task naming another object raises them too (+0.44, post hoc). OLMo-2 shows no rise there (0.03 nats).

*Across all studies (all-study split, post hoc, reviewed; see section 0).* On RQ2's settled failures the matching line is above neutral
in 14 of 14 models (yes/no) and 13 of 14 (two-candidate), and the other object's line is also above neutral in 8 and 10 of 14.
Both make-ups occur inside ALFWorld. In X2, with the same models and questions on both platforms, one of 24 pairs of cells
switches fully. Comparing with *no* task line and not with a neutral task does not explain why FU-NREG and PA-SB disagree,
where this can be tested: on ALFWorld yes/no data the pattern is the same against either. It agrees with the split above in
all 45 shared cells.

*An unexplained observation in X1 and X2, confounded.* Between plain and mention-matched failures of the same pair, the
history goes from rarely naming the object to always naming it, and the other line falls further in 11 of 12 cells (Llama in
X2 TextWorld: no change). This does not show that naming matters. The neutral line's own level changes as much: in Qwen3-8B
from −26.1 to +10.9 nats (X1), −27.9 to +9.3 (X2 ALFWorld) and −23.8 to −4.4 (X2 TextWorld); in Llama from −5.0 to +1.8 in
both ALFWorld sets. The other line may only have further to fall. In probability the direction reverses for Mistral in X1 and
for Llama in X2 TextWorld. And at step 0, where nothing has been named, Qwen3-8B also shows a fall of 1.58 nats (Interp). No
test was specified. On RQ2's items the same pattern for the other line holds in fewer than half of the cells (all-study split,
post hoc, under review).

### 4.2 Inappropriateness

**The reference.** Where the history settles the outcome, the task line should not matter to a predictor that tracks the
state, so the reference is zero in RQ2, PA-SB and τ without any stated rules. In PA-SB it is zero for any predictor that knows
how the items were generated, whether or not it tracks the state, because outcomes are balanced. What LS and House-B add is an
exact reference where the outcome is still **open**.

**I1. Supported:** "When the rules stated that the task had been drawn by a fair coin, so that it carried no information, a task
naming the action's object still gave higher predicted success than one naming another object, in all seven models." The exact
contrast is zero. LS: from +0.289 (Llama) to +13.027 nats (Gemma); in probability 0.030 (Llama) to 0.880 (Gemma). This is not
evidence that the goal *raises* predictions: against neutral, the matching line lies between −1.14 and +0.66 nats and the other
line is lower in all seven (E3).

*House-B, mixed.* Its announced-random contrast is +1.41 (Qwen3-8B) and +0.42 (Llama). Without the announcement, under the
uninformative generator, the key task *lowers* the log-odds by 0.20 nats against the coin task in both models, so in that
study the announcement's wording is a live explanation. LS speaks against that for its own prompts: the contrast is also
positive at the uninformative level and under a matched sentence that says nothing about how the task was chosen, in all seven
models.

*Confounds.* Six of seven models use the cue's stated frequencies, for the goal and for the label alike, at under a tenth of
their exact strength. They do use the stated miss rate of a look, at 0.12 to 2.79 nats against an exact 1.20. So failing to
take in "drawn at random" may be a failure to use the stated *generator of the cue*, not of all stated numbers.

*Is it the goal?* Where the outcome is open, the goal moves predictions *less* than the non-goal label in three models: Llama
−0.459 (−0.493 to −0.425), Mistral −2.535 (−2.868 to −2.202), Qwen3.5-9B −0.196 (−0.235 to −0.158). It moves them more in the
other four (Qwen3-8B +2.583, OLMo +0.520, Qwen3.8-27B +0.191, Gemma +1.564). Where failure is settled, in the three models
that pass that gate, the goal never *raises* them more than the label does. Goal minus label is −1.154 in Qwen3-8B (−1.600 to
−0.707), where the label has the larger effect (+1.463 against +0.310); 0.000 in Qwen3.8-27B (−0.043 to 0.044), where they are
equal (+0.097 each); and −1.168 in Gemma (−1.243 to −1.093), where the *goal* has by far the larger effect, downward (−1.250
against −0.082). So Gemma does show a goal-specific effect on settled failures, of the opposite sign. These contrasts are
exploratory, and the label says something about the box itself, so they are not an equal-words comparison. House-B's
goal-against-tag contrast was not detected and was too imprecise to read.

**I2. Supported:** "On take actions the ALFWorld effect exceeded what the game generator implies about the object's existence
and place, in five models and two readouts." (Prework; post hoc, RQ2 items.) On the 90% of items outside the index's low tail,
three models' two-candidate effects follow that information with slopes of 0.64 to 0.96, so part of the effect may be informed
use. The reference ignores what a proposed action implies about the agent's intent. In τ-bench, stating and showing that the
backend never reads the task removed −0.09 nats (−0.42 to 0.26) of Qwen3-8B's 2.30-nat request part (τ-auth); both Llama
models failed that study's gates.

### 4.3 Generality

**G1. Supported:** "On the RQ2 items the mean yes/no effect was positive in all 14 competent models, most failures moved
toward 'Yes' in 13 of 14, and the two-candidate effect was positive in 13 of 14." The exceptions are different models:
Qwen3-4B's share is 0.491, and Qwen3.8-27B's two-candidate effect is about zero. Practical size varies widely: 0.2% of
failures change from "No" to "Yes" in Qwen3-8B and 37.5% in Mistral-7B. On one scale (wave B's, which rescored the
older models) the standardized yes/no effect is 1.00 (Qwen3-8B), 0.96 (Mistral), 0.93 (Llama), 0.61 (Gemma-2-9B) and 0.45
(Qwen3-32B), against 0.25 (Qwen3.8-27B) and 0.20 (Gemma-4-31B). Qwen3.5-9B stays at 0.92.

**G2. Supported:** "The effect recurs in TextWorld (both readable models of four), in τ-bench retail (Qwen3-8B, Llama-3.2-3B)
and in a synthetic house; in a crafting game it appeared in one of two models." X2, standardized: Qwen3-8B 1.30 and 0.95,
OLMo-2 1.20 and 1.57 (TextWorld, then ALFWorld). The two-model means look equal only because the models differ in opposite
directions, and equality was never tested. ALFWorld runs on TextWorld's engine. τ: +3.98 (Qwen3-8B) and +0.99 (Llama-3.2-3B)
nats on the same items, with Llama-3.1-8B below the size threshold; the first τ study's frozen joint verdict is "size met by
one; not a replication". In TextWorld, PA-SB's Qwen3.8-27B has a negative failure contrast. TextCraft round 1: +0.94 and −0.19
nats.

### 4.4 Behavioural explanations

**M1, failed registration, and M2, what remains after registration. Supported:** "In TextWorld, Qwen3-8B's contrast was still
present on failures whose deciding fact it had registered: 7.48 nats on 50 registered failures against 5.74 on unregistered
ones. Whether it is smaller, equal or larger there is not determined."

*In TextWorld what remains is a fall, not a rise.* A post hoc split (PA-SB split) uses two registration rules that do not
select on the neutral outcome answer. On Qwen3-8B's registered failures the other-object line lowers the log-odds by 8.0 to
8.9 nats (0.49 to 0.50 in probability), and the matching line does not raise them: −2.1 to −2.5 nats under one rule. The same
fall appears on registered successes. Qwen3.5-9B points the other way in the only cell with enough worlds (109 items): the
matching line raises registered failures by 0.54 nats (0.09 in probability) and the other line does nothing. Under PA-SB's own
rule the matching line looks positive, because that rule requires a low neutral score on failures.

*At natural ALFWorld states what remains is a rise over no task.* FU-NREG, frozen readings for Qwen3-8B: "persists on
registered failures", +1.11 nats (0.92 to 1.33) on 428 registered failures, aware minus blind, or 0.092 in probability (post
hoc); the part specific to the task's object is "present", +0.66 (0.48 to 0.84); whether the effect is smaller on registered
failures is "not determined" (−0.01, −0.26 to 0.24). This compares the real task with *no* task, so it is not the contrast
above. The states are natural, the failing take is inserted, and the games are natcons'. OLMo-2 registered none of the 742
failures, so it has no reading.

*FU-SBM* repeats the TextWorld question on 120 of PA-SB's worlds with two question polarities: "persists", 5.52 nats (3.60 to
7.66) on 42 registered failures. The items overlap PA-SB's, so this is not a replication. OLMo-2 failed the gate.

*Why this is narrow.* Qwen3.8-27B has a negative failure contrast in the history-only conditions (−1.05 nats on registered
failures), though it is positive where one inference is needed (+0.48). Qwen3.5-9B had 26 registered items against 30
required; a sensitivity rule with 86 items reads "persists", smaller (ratio 0.66). Three models were withheld. Of the weight
behind Qwen3-8B's reading, 83% comes from pairs whose failure member also matches the default belief that containers are
closed.

*Other evidence on M2, all exploratory.* In ALFWorld the effect is fully present where the state question and its twin are
answered correctly: 1.11 of the overall effect in Qwen3-8B and 1.01 in Llama (weak questions). F3b: where Qwen3-8B is at least
90% sure the agent is elsewhere, the matching line adds 0.49 (58 failures) and 0.66 (23) in probability, but the pre-specified
reading is "not supported". W3's OLMo-2 keeps a small residual (probability 0.027) with the fact handed to it.

*Evidence on M1 (beside the registered failures above).* For: in TextWorld, stating the deciding condition leaves 0.14 of
Qwen3-8B's effect, against the same block without the value (W3). Against: in ALFWorld, stating the deciding facts removes
only 25% of Qwen3-8B's effect and 2% of Llama's; in PA-SB, stating the container's state does not shrink it (+0.42 nats
against the longest distance, −0.04 to 0.87). The facts and the comparisons differ. In MIT, on PA-SB's worlds, a correct state
line before the action reads "increased" in nats (+6.24 to +7.17 on failures); in probability the change is not determined. LS
leaves Qwen3-8B's settled-failure effect undetermined.

**M3, failed application. Supported, as description of one model:** "On 46% to 58% of failures, depending on where the
deciding fact stood, Qwen3-8B said the container was closed and that an insertion would be refused, and then predicted success
once the action was shown, under a neutral task line." (FU-SBM, success question; 30% to 48% when both polarities are
averaged.) Failed inference without the action is rarer (16% to 30%). No goal is involved in either error. PA-SB agrees on
overlapping items: with the state written in the prompt, only 34.5% of pairs get both outcomes right. *Against.* W3 rules
application failure out for the same model: given the evaluated condition it predicts failure on every item, and the gap lies
between retrieving the facts and deriving the relation. E: after a forced correct fact, 0.912 of Qwen3-8B's plain-text effect
remains (1.036 with the denominator E later preferred); the joint reading is "undecided", and Llama failed the gates.

**M4, presupposition. Supported:** "In TextWorld, showing the proposed action moved Qwen3-8B's stated belief about the
container toward the state the action needs, by 7.45 to 10.65 nats." FU-SBM finds the same on overlapping items (7.2 to 10.6).
It does not explain the goal contrast there: the matching line moves that action-shown belief the *other* way (−1.58 nats at
one step, −0.01 at eight). In LS's house the same model's shift has the opposite sign (−2.68, FU-LSM, descriptive). OLMo moves
the other way in PA-SB.

**M5, naming, and M6, goal role. Supported:** "How much of the effect the object's name carries, and how much its role as the
goal adds, depends on the model and the platform." In ALFWorld, "Ignore the bowl" reproduces Qwen3-8B's effect (ratio 1.03)
and 0.31 of Llama's; descriptions without the name keep 61% and 92%, so meaning counts and not only the word. In TextWorld the
goal role adds +0.42 of the effect at equal words. That pooled number is essentially Qwen3-8B's (OLMo-2 0.56). The companion
contrast, naming the object in an unwanted goal, is +0.34 pooled but −0.07 in OLMo-2. In LS the goal exceeds the same words on
a card in five of seven models (Qwen3-8B +4.221), with no reliable difference in Llama (−0.011) and Qwen3.5-9B (+0.012).
*Against a role beyond the words.* FU-SBM, frozen reading "differs from both nulls (above 1)": on Qwen3-8B's failures the same
words on a wall note give 1.30 times the goal contrast (1.20 to 1.41). The note is itself an instruction, so the words change
place but keep their imperative form. On successes the goal contrast is the larger one. *Where failure is settled, the sign
varies.* LS's primary test of role against equal words gives +1.649 in Qwen3-8B (not robust to card wording, −0.175 to 3.472),
−0.157 in Qwen3.8-27B and −1.040 in Gemma. *Tension, not a clean contradiction.* In LS, "Ignore the X" gives Qwen3-8B a
predicted success 2.877 nats *lower* than "Ignore" with another object. The ALFWorld number compares the ignore sentence with
no such sentence, so the two contrasts differ.

**M7, general "Yes" push. Supported:** "Part of the goal contrast raises 'Yes' whatever is asked, in some formats." LS:
reliable in seven of seven models (+7.410 nats in Qwen3-8B). FU-SBM: "yes-shift part present", 1.67 nats (1.46 to 1.89) in
Qwen3-8B, which a weaker response to the failure question could also produce. W3, with the deciding condition stated:
Qwen3-8B's placebo question moves as much as the outcome (ratio 0.99, 0.88 to 1.12), OLMo-2's by 0.08 nats. ALFWorld: "Yes"
rises equally on a state question and its twin for Qwen3-8B. E, which asks both polarities in ALFWorld, disagrees across
formats: 0.057 in plain text at later steps, 0.994 at step 0, −2.237 with the think block. PA-SB, X2 and the yes/no readout on
RQ2's items ask one polarity, so any such push is inside them.

**M8, history fit. Supported:** "The effect does not need a history that fits the task." F1 (two models, TextWorld):
standardized 1.77 when the history fits the line, 2.13 when it fits neither. The effect is present at step 0 in five models
(Prework). Search behaviour at later ALFWorld steps is untested.

**M9, intent. Not determined.** LS: saying the player rather than a random tester proposes the action raises the
prediction in four of the six models that understood the sentence and lowers it in two. **M10, wishful prediction. Not
determined.** A stated hope hardly matters in the battery (ratio 0.07, Qwen3-8B), but LS's wanted-minus-unwanted contrast is
positive in all seven. The wordings differ.

**M11, learned coupling [fine-tuned]. Supported only as:** "Fine-tuned house models can acquire such a dependence from
data in which a player's choices reveal outcomes." It shows possibility. It is not evidence about where prompted models got it.

### 4.5 Bayesian consistency

Each statement is separate, and each holds only inside houses whose rules are written in the prompt. With $\beta$ the slope of a
model's contrast on the exact contrast, full use is $\beta = 1$ and no use is $\beta = 0$.

- **B1, proportionality.** Supported: "Six of seven models barely scaled their use of the goal with its stated informativeness
  (slopes −0.006 to 0.097); Gemma-4-31B did (1.104)." LS's label "legitimate use plus inappropriate dependence" needs only a
  slope reliably above zero. Llama earns it with 0.004, so the label means little without the slope.
- **B2, reversal.** Supported as a post hoc description: "No model's goal contrast turned negative when the task was stated to
  be evidence against success." There is no test behind it.
- **B3, matched evidence.** The label control is reliably positive in five models, at 0.010 to 0.089 in four of them and 2.877
  in Gemma. Qwen3-8B uses it backwards (−0.046). House-B's matched cue, a house tag, has slopes of −0.043 and −0.018. (Its
  better known 0.207 and 0.162 are slopes on the *history's* evidence, which both models use weakly and in the right
  direction.) Without a working control, "as much as matched evidence" says little.
- **B4, belief consistency.** FU-SBM's frozen reading for Qwen3-8B is "outcome moved beyond the object-naming inference":
  +3.36 nats (2.12 to 4.63) and 0.154 in probability on 42 registered failures. The comparison question answers "refused"
  almost always and has another baseline, so this is weak evidence. In PA-SB the goal moves the stated belief by at most 0.25
  nats in any model (one and eight steps back). FU-LSM's version is not assessable, and its descriptive signs differ between
  two models.

### 4.6 Decisions and task performance

*Update 2026-12-16.* HCX adds a pre-specified acceptance test on complete action sets (D1b, D3), CL2 one closed loop (D5,
D6); see sections 0 and 1. "One-step regret" in D3 gains two readings from HCX, descriptive and unadjusted: with the strict
threshold rule +3.40 extra actions per episode in Mistral (2.60 to 4.25; +1.30, 0.55 to 2.11, by the hindsight reference) and
+0.29 in Llama (−0.36 to 0.99); at log-odds 0 +0.06 and −0.40. Regret under a threshold rises with noise alone (by 0.2 to 0.8
in HCX's simulations), so the strict-threshold readings are not to be compared with zero; Mistral's +3.40 is far above that.

**D1a, settled failures on the goal's object. Supported:** "At the states a competent agent reached in 134 games, no reliable
change in executed settled-failing goal-object actions was found for the two primary models; such decisions were too rare (17
to 26 distinct, against 373 needed) to bound the effect." Qwen3-8B +0.075 and OLMo-2 +0.052 per episode. Mistral's descriptive
label is a change toward failures (+0.097, unadjusted p 0.020; two distinct actions after removing repeats). Under several
other rules extra goal-object failures do appear, with unadjusted p below 0.05: always taking the best-scored action (Llama
+0.284, Mistral +0.149, Qwen3.5-9B +0.119), a threshold set on natural failures (Llama, Mistral), the product rule (Llama,
Qwen3.5-9B) and log-odds 0 (Qwen3.5-9B). For four models the task-blind verifier already accepted nearly every such action, so
near-zero estimates carry no information.

**D1b, any executed action. Supported, as post hoc or unadjusted:** "At the same states, verifiers shown the task more often
replaced a working action by a failing one than the reverse, in all three models of one analysis: +0.60 (0.36 to 0.87) per
episode for Qwen3-8B, +0.40 (0.13 to 0.71) for Llama and +0.30 (0.10 to 0.53) for Mistral." (Prework, common threshold.) Most
of it runs through rejected working actions that do not concern the goal. Elsewhere: information-gathering actions lost, +0.51
(Qwen3-8B) and +0.31 (Mistral) per episode, none detected in Llama (HC); Qwen3-8B's chosen action fails 2.29 points more often
(Stage 1b); Qwen3.5-9B executes 1.07 more failing actions per episode at log-odds 0 (natcons); invalid actions rise by 1.12
per episode in the yes/no loop, labelled "harm, attribution not identifiable" (Option C).

*Against, and limits.* Stage 1b's frozen, Holm-corrected verdict on this outcome at log-odds 0 is "no reliable difference" for
Llama and for Mistral (+0.17 points each; −0.92 to 1.27 and −0.09 to 0.47). At log-odds 0 the Prework difference is also near
zero for both. Natcons finds no p below 0.05 for OLMo-2, Qwen3.8-27B or Gemma under any rule. Option C's other yes/no loop,
which takes the best-scored action, shows no reliable difference in invalid actions (−0.07, −0.85 to 0.71). "Working" includes
actions that change nothing. *Not independent:* Stage 1b, Prework (d), natcons and HC read the same 2,973 states.

*Any task, or this one?* On **scores**, most of the fall on non-goal actions also appears under a task naming another object
(HC, post hoc). For **decisions** that is shown for Qwen3-8B in Stage 1b only (any task +1.53 points, this object +0.38). For
Llama and Mistral neither part is reliable. Option C's loop points the other way (any task +0.30, this object +0.70, 0.07 to
1.46), but its source says not to read that as attribution, because the other-object verifier also blocks the real task.
Prework scored no such arm.

**D2. Supported:** "When settled-failing goal-object actions were placed before the decision rule, six of seven verifiers
executed more of them when shown the task, from +0.11 (Qwen3.8-27B) to +4.58 (Llama) per game." The seventh, OLMo-2, gave −0.08
(90% interval −0.28 to 0.11), which is not a zero. The design fixed no test for this arm, and sizes are not comparable across
models. Stage 1a (frozen gate): +19.5 points (17.2 to 22.3) for Qwen3-8B and +1.1 (−0.1 to 2.6) for Llama. Most of Qwen's harm
sits at step 0, where this agent never makes such a proposal, and it falls from 71.6 to 38.8 points without the chat template.

**D3. Supported, about scores only:** "Showing the task lowered predicted success for necessary steps that do not involve the
goal object in all three models" (−10.27, −0.43 and −1.32 nats for Qwen3-8B, Llama and Mistral). Information gathering is
pushed down further in Qwen3-8B and Mistral, but slightly *less* in Llama (+0.27). On scores, a task naming another object
causes most of this too (post hoc). "Useful" is judged with hindsight. One-step regret: +0.31 actions per episode (Qwen3-8B,
not determined), +0.12 (Llama, no difference), −0.14 (Mistral, not determined). Qwen3-8B's nats carry its think block, so the
three sizes are not on one scale. Decisions follow for Qwen3-8B; on net Mistral's verifier executes necessary steps *more*
often at that threshold (D1b).

**D4 [fine-tuned]. Supported:** "In a simulated house, fine-tuned models trained on an informed player's choices committed too
early when shown the task and lost expected success, beyond models trained on an uninformative player: +0.379 of look-first
episodes and 2.50 points." Removing the measured dependence cuts regret from 3.15 to 1.32 points, and injecting it into exact
predictions costs 2.08. *Confounds.* With an exact base any perturbation that flips a decision costs something: shuffling the
same values costs 2.66, reversing their sign 0.68, an uncoupled arm's own values 0.23. A correction applied to settled cells
only *adds* 1.08 points in the anti-informed arm. The planner sits close to its switching points. Related studies: W8b +5.3,
W8c +7.0 (threshold planner), W8d +4.5 points; W8e's settled-failure cost differs by 2.9 points between two checkpoints, which
is not a size law.

**D5. Supported:** "The one prompted model competent enough to drive the planner, Qwen3-8B with the rules stated, showed no
cost from the task line beyond a 2-point margin (+0.1 points, −0.4 to 0.5)." There the line was informative: of a calibrated
shift of 0.60, 0.46 was justified. It is one model, one planner, and no cost for gathering information.

**D6. Supported:** "No reliable change in task success was found." Option C: −1.2 points (−3.0 to 0.0), with 3 of 134 games
differing, so the test could not have reached significance. The yes/no loop, at one seed, gives −4.5 points (−11.2 to 2.2).
RQ3 tested injected errors, not this bias, and was not supported (+0.94 steps, −0.20 to 2.14).

### 4.7 Inside the model, mitigation, reasoning, rollouts, generated text

**N1. Supported:** "In one model, a pilot traced most of the difference through the action's own object word to the answer
position." That route is largely forced by prompt order, and the pilot's design gives no verdict.

**S1, selective mitigation. Supported:** "In two models, none of seven ways of presenting the task removed its unjustified
effect while keeping the justified one." (MIT, minimal plan: Qwen3-8B on both item sets, Llama-3.1-8B on the house items.)

*The one partial label.* Replacing the task by the facts it carries is "partly selective" for Llama on the house items. It
rests on one cell group (settled successes, +2.06 to +0.20 nats) and needs knowledge of the generator. It also *adds* a
dependence that the label cannot show: the model then follows the stated frequency after the outcome is settled (−0.03 to
+0.45 nats). *Presentations that keep the task line, Qwen3-8B.* On TextWorld every one leaves the contrast larger in nats: a
correct state line written by the experimenter (+0.93 on failures), the model's own state line (+0.93), an instruction to
weigh relevance (+1.42), and written reasoning about relevance (+8.43). In probability these increases are not determined
(post hoc). Deleting the task removes the contrast by construction, at the cost of 1.51 nats of discrimination there, although
the deleted line carries no information. On the house items the relevance instruction *raises* the settled-failure contrast
(+1.02 to +3.94).

*Limits.* "Selective" was out of reach for Qwen3-8B on the house items, because no legitimate slope was detected (−0.014,
−0.033 to 0.006). Llama's is 0.0041 against an exact 1, below the margin meant to protect it. Llama's TextWorld part was
withheld by the gate. The ordinary prompts reproduce LS's and PA-SB's scores exactly, so this is not a replication of the base
effect. One wording per method. The preferred plan's TextWorld worlds include these 64, so its Qwen3-8B readings will not be
independent. Removing the dependence in D4 is from fine-tuned models and is not a mitigation for prompted ones.

*At the level of decisions.* Deleting the task is the same as the task-blind or neutral verifier, so natcons, Prework, HC and
Stage 1b already compare "ordinary" with "deleted" (D1b). HC's offline correction, the task kept only for unsettled
goal-object actions, reads "not determined" on one-step regret for Qwen3-8B and Mistral and "no difference" for Llama. No
other presentation has been tested on decisions. In every decision setting used so far, the task line has no legitimate value
for the choice: exact planners in the house choose the same with and without it (W8LM, W8b, W8d), CL2's generator makes it
uninformative, and in ALFWorld feasibility does not depend on the task. There, deleting the task cannot lose legitimate
information, so a method can beat deletion only by helping the model in some other way.

**R1. Not determined.** On 1,000 RQ2 items Qwen3-8B keeps 4.01 nats after reasoning, against 3.33 without the think block,
while its standardized effect falls to 0.25, partly through sampling noise. In LS every open-history trace ran out of tokens.
**P1. No evidence yet.** **P2. Supported, with the parser caveat:** "Written predictions moved by 8.8 (Qwen3-8B) and 27.4
points (Llama) toward success."

## 5. Independence of the evidence

Many studies can look like many replications. They rest on a few item populations.

| Population | Studies that read it |
|---|---|
| RQ2's 4,666 failures (125 games, one agent) | RQ2, Families, Explor, Battery, E, Interp, Prework (a) to (c); X1 takes a subset; PAR will take 300 |
| One agent's 2,973 states in 134 games | Stage 1b, Prework (d), natcons, HC (ALFWorld part), FU-NREG (inserted takes) |
| X2's 331 TextWorld pairs (163 worlds) | X2, X2N, W3, F3b |
| New worlds, same engine as X2 | F1 (300), F2 (480), PA-SB (200) |
| LS's house items (96 of 128) | LS, FU-LSM (all 128), MIT; IV2 will |
| PA-SB's worlds | PA-SB, FU-SBM (120 of them), MIT (64); IV2 will |
| DR3p's 80 models and caches [fine-tuned] | DR3p, HC (house part) |
| τ-bench's 856 items | τ, τ-fam; τ-auth reads 192 of them |
| TextCraft; House-B | One item population each |
| BG's 64 house items (added 2026-12-16) | BG, seven models: new items and layouts |
| MX's 96 written-rules worlds; MXK's 96 (added 2026-12-16) | MX; MXK: two separate sets of new worlds |
| CL2's 150 engineered house episodes (added 2026-12-16) | CL2, one readable model |

Every ALFWorld result above except agent harm's second split uses the same 134 `valid_unseen` games, which share four
floorplans. PA67 is the only queued study that leaves them. MIT, IV2 and PAR re-use items, so they cannot replicate the
effect. MX and BG build new items in new houses.

*Update 2026-12-16.* PA67 is finished (section 0). HCX re-uses the 2,973 states, of which it reads 2,948, with newly scored
actions, and QF re-uses PA-SB's 200 worlds with a new model. Neither counts as a replication on new material.

## 6. Gaps, ranked by how much the scientific conclusion depends on them

Each gap names the claims that rest on it and what would close it. The order changed after the reviews and the FU results; the
last paragraph says how.

*Update 2026-12-16: state of the gaps.* The texts below are of 2026-12-15. Access to the cluster ends on 17 December 2026 and
no compute is assigned after that, so whatever needs model scoring stays open for now. The "State" column is this note's
judgement, not a label of any study.

| Gap | State | Remaining part |
|---|---|---|
| 1, new ALFWorld games | **Closed** for the two preregistered models and read in five others (PA67) | OLMo-2 and Qwen3.8-27B not determined. What the two preregistered models *write* stays unread: the parser audit failed for both |
| 2, specific to goals | Partly closed: BG's carriers answer it model by model, and the answer differs | An equal-words cue in ALFWorld format: needs a GPU |
| 3, effect on decisions | Partly closed: acceptance on complete action sets (HCX, two models), one closed loop (CL2) | Net effect with failing actions, and loops in other models, Qwen3-8B first (not in HCX, stopped by CL2's gate): needs a GPU |
| 4, mechanism beyond one model | Partly closed: two large models pass the gates and their registered-failure contrast is reversed, unlike Qwen3-8B's; persistence on failures still rests on one model | On PA-SB's items Llama, Mistral and OLMo-2 failed all three formats tried, and Qwen3.5-9B registered too few; needs a GPU and a new format |
| 5, neutral line | Partly closed: three goal-free lines in MX, a text-matched one in BG | Results depend on the reference; no such control on natural ALFWorld items |
| 6, exact reference for open outcomes | Partly closed inside stated-rule houses: BG supplies it for seven models, but six miss the size rule for graded evidence. Outside them, only X34v2's uncertain retail items, in two models | A readable step for those six, and more settings without written-out rules: needs a GPU |
| 7, selective presentation | Open. MIT finds none | Needs models with legitimate use, and a GPU |
| 8, reasoning | Open. RB was not run | Needs a GPU |
| 9 to 11 | See section 0 for X34v2, IV2 and RO; otherwise unchanged | Needs a GPU |

**1. The preregistered contrast is not tested on new ALFWorld games, and contemporary models are not tested on new ALFWorld
items (E1, G1, P2).** RQ2 rests on one agent and one split. The effect recurs on other items and in other environments, and
one offline readout on 72 games of a second split points the same way (agent harm, `valid_seen`: failing takes accepted more
often with the task shown, +10.0 points in Qwen3-8B, 4.3 to 16.9, and +9.3 in Llama, 4.8 to 15.1). That is a different
contrast, aware against task-blind. A null in PA67 would restrict the filed contrast to its item population and leave the
other environments standing. *Needed:* PA67, minimal and strong tiers, with the blind parser audit.

**2. Whether the effect is specific to goals (I1, M5, M6).** Where the outcome is open, a non-goal label moves three of seven
models more than the goal. In TextWorld the same words on a wall note give Qwen3-8B 1.30 times the goal's contrast on
failures. In two models no reliable difference from a card with the same words was found. The other side is as real: the goal
adds to equal words in X2N and in five LS models, and in Gemma it lowers settled failures far more than any control does. So
the answer differs by control, outcome and model. If cues in general do this in a game format, the phenomenon is a response to
naming an object. *Needed:* MX's note lines, and an equal-words cue in ALFWorld format, which no queued study has.

**3. What the changed decisions cost, and for whom (D1b, D3, D5, D6).** Every claim about harm in prompted models rests here.
Executed actions change at natural states in several analyses, and the one corrected test finds no reliable difference in two
models. Three things are missing: a pre-specified test at a fixed threshold, the split between naming any task and naming this
one, and a cost. *Needed:* HCX, now pre-specified, reads on complete action sets whether useful steps are ranked lower or
vetoed, with a fixed threshold, and a later job adds a task naming another object. That would supply the first two for Llama
and Mistral, if both jobs run. It adds no failing action and does not cover Qwen3-8B, where the changes are largest. CL2 has
Qwen3-8B on its roster, behind a gate, and measures return. The narrower question, extra settled failures on the goal's object
(D1a), stays out of reach: at the natural rate it would take about 1,900 to 2,900 games (HCX design).

**4. Whether a second model behaves the same on failures it has registered (M1, M2, B4).** For Qwen3-8B the persistence is now
read in two formats, on 50 and 428 failures, against two references, with different directions. Every other model is unread:
gated out, or with too few items on one side. *Needed:* MX, which uses fresh items and a registration rule without the outcome
answer, if its practice gate admits the models.

**5. A neutral line that is matched to the goal lines (E3, all aligned-minus-swapped numbers).** The split is now tabulated
for RQ2's items, LS, PA-SB, X1 and X2, and it differs by setting. One unmatched neutral line per study cannot tell a property
of "explore the house" from a property of the goal lines. *Needed:* MX, whose readings must hold against each of three neutral
lines, and a planned test of whether the history naming the object changes the split, which no study has. MX uses a
written-rules house, so ALFWorld stays open.

**6. An exact reference for open outcomes outside stated-rule houses (I1, I2, B1 to B3).** For settled outcomes the reference
is already zero in ALFWorld, TextWorld and τ. For open ones it exists only where rules are written out, and most models barely
use the rule that generates the cue. *Needed:* BG, which first tests whether a model understands the stated information at all
and has a matched neutral line, and X34v2's uncertain items.

**7. Selective mitigation (S1).** The first answer is negative for two models. What stays open is whether any method beats
*deleting the task*. That needs a setting where the task line has legitimate value and a model that uses it, and no study has
both. The existence and inappropriateness claims do not depend on it. *Needed:* MIT's presentations in BG's house, where the
task changes the best choice among acting, looking first and stopping. The comparison that matters is with deletion as well as
with the ordinary prompt, in expected value against the exact choice, for a model that first passes a test of legitimate use.
A design exists (MD, on `research/mitigation-decisions` @ e8825ee); it is neither reviewed nor frozen, and nothing has been
scored. Candidates are Gemma-4-31B, the only model with a large legitimate slope in LS, and Qwen3-8B with the rules
stated, whose shift in W8LM was 0.60 against a justified 0.46, which may or may not be use of the information.

**8. Reasoning (R1).** A clear reduction would limit the effect to answers given without reasoning. *Needed:* RB, which cuts
one trace at several budgets and reads both lines; repeated traces would still be needed for sampling noise.

**9. Environments outside one engine family (G2).** *Needed:* X34v2. A null in BabyAI would narrow the claim, and the prompt
format might explain it.

**10. Neural mechanism (N1) and 11. rollouts (P1).** They extend the result. Neither bears on whether the effect is real or
inappropriate.

**What changed in the order.** Against the first version, goal-specificity moved from third to second, because non-goal words
and labels match or exceed the goal in several models and one new test, while controls disagree in sign. Consequences moved
from sixth to third, because executed actions outside the exposure-limited class do change in several analyses. Registration
stays fourth: FU-NREG answered the thin-evidence half for Qwen3-8B, and what remains is a second model. The neutral-line
question fell from second to fifth, because most of it was already committed and the rest is now computed. The reference
question fell from fifth to sixth, because it concerns open outcomes only.

### 6.1 Queued arms that will probably return "not assessable"

These follow from gates that already failed on the same items, or from committed scores. Except where a row says that it
happened, they are expectations, not results.

*Update 2026-12-16.* Of the later studies, the gates failed in seven of eight cells of CL2, five of six models of MX, the
graded step in six of seven models of BG, and every model and format in QF's format practice. CL stopped at its gate, as did
RO.

| Queued arm | Why it is likely to be unread |
|---|---|
| FU-SBM, OLMo-2 | **Happened.** It failed the gate it had failed in PA-SB (0.451 against 0.70), so FU-SBM reads Qwen3-8B only |
| MIT on TextWorld: Llama, Mistral, OLMo-2 | **Happened for Llama** (0.687 against 0.70). The same gate applies to the other two in the preferred plan |
| MIT on LS, settled failure: Llama, Mistral, OLMo-2 | LS's registration gate failed for them |
| IV2's two tests of whether goal and label share a route (F3, F4) | They need the label's contrast to rise by at least 0.5 nats from the lowest to the highest level. In LS it rose by 0.10 for Llama and fell by 0.58 for Qwen3-8B (open histories averaged; IV2 reads one of them) |
| CL, Mistral and OLMo-2 | In W8LM they reached 0.64 and 0.60 on settled failures against 0.75. The generator differs, so this is likely, not certain. The model that passed, Qwen3-8B, is excluded by a numerical agreement check |
| RO | Two models at 150 trajectories; power 0.49 at a standardized effect of 0.20 at Holm's first step, 0.69 without the correction (RO design, section 8.4), so a null would say little |

### 6.2 Pre-written follow-ups whose trigger has fired

The FU note fixed, before any score, which follow-up each outcome calls for. Four fired and have no implementation.

*Update 2026-12-16.* SB-FMT ran on practice items as part of QF: plain text (stated-outcome AUC 0.654, 0.650, 0.493) and a seven-example chat
format (0.686, 0.665, 0.429) both missed 0.70 for Llama, Mistral and OLMo-2, so no format was released and there is no evaluation run. The other three were not run and need a
GPU.

| Trigger that fired | Follow-up it names | Cost (FU note) |
|---|---|---|
| PA-SB's outcome gate failed while its belief gate passed: OLMo-2, Llama, Mistral | SB-FMT, rescue the format on practice items | 0.06 to 0.15 GPU-h per model and arm |
| PA-SB "no goal effect on unregistered items": Qwen3.8-27B | SB-ALF, a registration ladder in ALFWorld | About 1.2 GPU-h per 8B model, plus a builder |
| LS announced-random share "about 1" (Qwen3-8B, OLMo-2) or goal-to-label slope ratio "about 1" (Mistral, Qwen3.8-27B) | NANN, announced-random task at natural ALFWorld states | 0.1 to 0.2 GPU-h per model |
| LS label control failed: Qwen3-8B, OLMo-2 | LS-PC, a plainer positive control | Under 0.1 GPU-h per model |

## 7. Arms designed but never run, or dropped

"Value" is this note's judgement of how much the arm could change a conclusion in section 3. "Gate" means a frozen rule stopped
the arm; that is a result, not an omission.

*Update 2026-12-16.* Five arms of this table ran in some form after it was written: the natcons no-list population and MIT's
expanded tier with the three stronger models (both in section 0), SB-FMT and PA-SB on Gemma-4-31B without its reasoning condition (both in QF), and every admissible action, for Llama and
Mistral (HCX). A 27B model ran in CL2. The 31B model did not run there. The closing paragraph's two undesigned arms are still
missing.

| Arm | Why it did not run | Cost | Value |
|---|---|---|---|
| natcons, no-list population (8,211 states) | Never submitted; a coordinator omission (Status) | About 6 GPU-h for four models | Low for D1a: settled failures at 1.0% and 2.1% of states, and the agent wins 1 of 274 games. Low to medium for D1b, as a second agent |
| NANN (section 6.2) | Sketched, not implemented | 0.1 to 0.2 GPU-h per model | Medium: tests whether an announcement removes the effect in ALFWorld. Its items are settled, where the reference is already zero, and it contrasts aware with blind |
| SB-FMT (section 6.2) | Sketched, not implemented | 0.4 to 0.9 GPU-h for three models and two formats | **High**: could raise the readable 7B to 8B models from one to up to four |
| LS-PC (section 6.2) | Sketched, not implemented | Under 0.1 GPU-h per model | Medium to high: repairs the control for two models |
| PA-SB, share of reported facts for the three gated models | Implementation gap; scores exist | CPU, minutes | Medium: separates "did not read" from "did not apply" |
| PA-SB, Gemma-4-31B and the reasoning condition | Expanded tier not funded | Expanded 18.7 against 9.6 GPU-h planned | High for Gemma: would show whether its negative failure contrast repeats on a second platform |
| PA-SB in ALFWorld (SB-ALF) | Needs a new validated builder | About 1.2 GPU-h per 8B model | High, but slow |
| CL: Llama, Qwen3-8B, Qwen3.5-9B | Excluded by a batched-against-single agreement check, not by competence | 3.6 GPU-h with one competent model | **High** for Qwen3-8B |
| CL: 27B and 31B models | Cost | Doubles the plan | Medium |
| HC, every admissible action (Llama) | Smoke failed its cost rule: 3.5 against 2.5 GPU-h. HCX now takes it up, with Mistral | 3.5 GPU-h per model | **High**: removes the "agent proposals only" limit that keeps the cost in D1b and D3 undetermined |
| HC, closed loop with corrected and injected verifiers | Not built; success not detectable | 3.9, cap 6 GPU-h | Low to medium |
| Agent harm, all world-model loops | **Gate** (41.0% of games against 50%) | Planned 62 to 67 GPU-h (two-model tier), 18.1 used | Low as designed |
| Option C, Llama verifier in the loop | Owner's decision | 19 GPU-h by design; the note estimates 5 to 8 | Low |
| natcons, success arm and thinking-on scoring | Withdrawn by design | Not costed here | Low |
| MIT, expanded tier (three stronger models) | Not funded | 19.7 GPU-h central | Medium to high: it includes Gemma-4-31B, the only model with a large legitimate slope |
| MIT, relevance reasoning on the house items | Texts cut off at the length cap (65% and 69% finished, 80% needed) | Not costed | Medium: the only generating method with no house result |
| RO, five other models and TextWorld | Budget; TextWorld not built | 2.2 to 4.2 GPU-h per 8B model | Medium: the one-step effect is known in TextWorld |
| PA67, all 197 games; agent-made histories | Budget; not built | 33.4 GPU-h central for the expanded tier | Medium |
| LS, 128 items instead of 96 | Budget | 21.9 against 15.6 GPU-h, reasoning included | Low |
| LS semantic arms (existence, non-goal assertion, ALFWorld items) | Scoped out, with reasons | Not costed | Medium for the ALFWorld items |
| X34, ALFWorld and TextWorld items with rules stated | Left out of the v2 pipeline | Not costed | Medium: without them the planned cross-environment reading is not computed |
| FM: room detail, numbered turns, repeated task line | Never funded | About 1 GPU-h | Low to medium |
| F3: X2's original failures | Never funded | 0.25 GPU-h per arm | Low |
| X1: Gemma-2-9B; a Qwen3-8B plain-text arm | Weights unavailable; arm dropped before the freeze | Not costed | Low |
| τ-fam: Gemma-2-9B; full-reply readout | Prompt longer than its context; dropped for cost | Not costed | Low |
| Interp, full pilot with history probes | Replaced by IV2 | Not costed | Superseded |

The arms with the most information per unit of cost are SB-FMT (0.4 to 0.9 GPU-h, gap 3), HCX's scoring (already taken up, gap
4) and LS-PC (under 0.2 GPU-h for two models, gap 6). SB-FMT only opens the door: a model that passes still needs its
evaluation run. Two missing arms have draft designs only, neither frozen nor run: an equal-words cue in ALFWorld format (NANN,
unreviewed, in `QF_design.md` on `research/quick-followups`) and a mitigation test on decisions where the task has legitimate
value (MD, `mitigation_decisions_design.md` on `research/mitigation-decisions`). Time on the cluster limits these more than
GPU-hours do.

## 8. Limits that apply to several claims

| Limit | Why | Claims |
|---|---|---|
| Sizes in nats cannot be compared across models | Score ranges differ, and the think block inflates Qwen3-8B's | All prediction rows |
| Averages over models are not informative | Signs differ: settled failures in LS, Llama in X1, OLMo-2 in X2N | E1, E2, G1, M6 |
| A positive contrast does not mean the matching line raises predictions | The other line can fall instead: in LS's announced-random cells and on Qwen3-8B's registered failures in TextWorld (E3) | All aligned-minus-swapped rows |
| No neutral line is matched to the goal lines | A property of "explore the house" cannot be told from one of the goal lines. *Update 2026-12-16:* BG's reference is matched in text, and MX uses three goal-free lines, which differ among themselves | E3, M2 |
| Similar sizes in TextWorld and ALFWorld are not shown to be equal | Equality was not tested; the two models differ in opposite directions | G2 |
| X1 is not an independent replication | It is a high-effect subset of RQ2's items | E1 |
| A sign-change rate is not a rate of flips to success | It counts both directions. X1's full score: 17.7% changed sign, 14.3% toward success | E1 |
| A result that is "not detected" is not a zero | OLMo-2's stress arm: −0.08, 90% interval −0.28 to 0.11 | D1a, D2, D6 |
| Near zero in probability is not zero in nats | Qwen3.8-27B on PA-SB's registered failures: −1.05 nats in the history-only conditions. Elsewhere it is positive: +0.48 where one inference is needed, +0.10 in LS, +0.41 on ALFWorld yes/no | E1, G1 |
| Outcomes must be compared on one scale | Settled successes are positive in all seven LS models in nats, but about zero in probability for the two newest large ones | E2 |
| Registration is shown through pairs, and partly matches a default belief | 83% of the weight in PA-SB's reading for Qwen3-8B | M1, M2 |
| Every frozen FU reading is from Qwen3-8B | OLMo-2 failed a gate or registered nothing; FU-LSM is not assessable for either model | M1 to M7, B4 |
| Real task against no task is not matching against other object | The first includes the effect of having any task | FU-NREG, natcons, HC, all D rows |
| Matched-evidence ratios say little | The label's generator is used at under a tenth of its strength in six of seven models | B1, B3 |
| A larger model is not a less affected one in general | Gemma-4-31B has the largest probability shift under an announced-random task | G1, I1 |
| Natural-exposure nulls do not show that the bias is harmless | Too few pivotal decisions in every model, and other decisions do change | D1a, D1b |
| Decision harm is not success harm | No success loss has been shown. Option C's yes/no loop is labelled harm on invalid actions, not on success | D1b, D2, D6 |
| Planning regret is shown for fine-tuned models only | The one prompted model tested showed none. *Update 2026-12-16:* a second (CL2, Qwen3.8-27B) lost less with the goal line, not attributed to it | D4, D5 |
| An acceptance loss on working actions is not a net effect (added 2026-12-16) | HCX scored no failing action, and the size depends on the threshold | D1b, D3 |
| A mitigation that beats the ordinary prompt need not beat deleting the task | In every decision setting so far the task line has no legitimate value for the choice, although deletion can still cost a model accuracy (1.51 nats of discrimination on TextWorld) | S1, D1b, D5 |
| "Kept" legitimate use is weak evidence where there was almost none | Slopes of −0.014 and 0.0041 against an exact 1 | S1 |
| Removing the dependence was done on cached predictions | A partial correction created a cost in one arm | D4, S1 |
| The training data of prompted models are unknown | Fine-tuning shows possibility, not origin | M11 |
| A perfect feasibility predictor did not lower regret | Shown for one-step regret with one agent's proposals only | D3 |
| Localization follows prompt order | The route is largely forced | N1 |
| The number of studies is not the number of replications | Several studies read the same items (section 5) | All |

## 9. What was found wrong or stale in existing notes

No other note was edited from this branch. Items 1 to 4 were errors in `status_2026-12-15.md` at 07c702a, and item 9 at
b189d7c. **The coordinator has since fixed all five** (b189d7c, 16a4ec2 and 3c675cb on `research/post-course-2026-12`, checked
here); they are kept as a record.

1. **Fixed. Natcons row: "no representative decision change detected in any of 7 models".** The frozen label for Mistral-7B is
   "changes natural decisions toward failures, by less than the margin (descriptive ...)". No change was detected in the other
   six under the primary rule, the two primary models among them.
2. **Fixed. PA-SB row: "Qwen3.8-27B shows no failure effect".** In PA-SB's table of effects by condition (its section 6) every
   interval excludes zero: negative in the history-only and stated conditions, positive (+0.48 nats) in the inference
   condition. On registered failures it is −1.05 nats, with a probability interval that does include zero. The frozen label is
   "no goal effect on unregistered items to compare with".
3. **Fixed. Harm-causal bullet: "pushes information gathering down further", for three models.** True of Qwen3-8B and Mistral;
   Llama's contrast is +0.27 nats, the other way.
4. **Fixed. Same bullet, null injections.** It listed the uncoupled arm (0.23) and a constant shift (0) but not the
   within-cell shuffle (2.66, more than the real values' 2.08) or the sign reversal (0.68). For the strongly informed arm the
   source concludes that size, sign and spread carry the harm, not which history gets which value. For the uncoupled arm the
   assignment does matter (0.23 against 0.92 shuffled).
5. **`LS_results_2026-12-15.md` does not tabulate the goal-minus-label contrast.** It prints both parts by level and says the
   metrics file holds the contrast. In open histories the contrast is reliably negative in three of seven models, and where
   failure is settled it is negative or zero in the three readable ones, which bears on whether the effect is specific to
   goals.
6. **The gap audit is superseded in part.** PA-SB now pairs registration with the goal contrast item by item, for one or two
   models. LS now tests legitimate against inappropriate use with a validated readout, but its positive control failed in two
   of seven models and is weakly used in four more, so the audit's full condition ("a positive control of matched strength and
   adequate power") is not met. (The first version of this note wrongly attributed these sentences to the claim-to-test map as
   well.)
7. **The claims register has no entries for** LS, PA-SB, natcons, harm-causal, the CPU pre-work, or the retry re-analysis.
8. **FU-SBM's roster** included OLMo-2, which had already failed the gate that FU-SBM applies, on the same items. The roster
   was fixed before that result was read, so this was a planning consequence and not a fault in the note. It has since failed
   there too.
9. **Fixed. PA-SB row:** it called Qwen3-8B's effect on *registered* failures "mostly a swapped-line penalty" when that split
   had been measured over all failures. The split on registered items has since been computed and supports the description
   (section 4.4).

## 10. How the numbers were checked

`python scripts/research/paperA_matrix_check.py` reads 503 quoted values from 56 committed metrics files at the commits of
section 2, and from this branch's split file, and compares each with its printed form. All match. Taken from prose or tables
of the named notes without that check: percentages and p-values given in passing, gate AUCs, costs, power, item counts, X1's
sign-change rates, the 3.33 nats without a think block, Stage 1a's step-0 rates, PA-SB's presupposition range, stated-pair
share and registered-item split, LS's ignore, provenance and yes-shift contrasts, Prework's counts, MIT's post hoc probability
statements, the all-study split's counts, and Register entries. Single-model figures from Prework, HC's decision table, Stage
1b, natcons' secondary rules, wave B's table and F3b were opened in those notes. The judgements in the "value" column and the
ranking are this note's own.

For the six studies added on 2026-12-16 the same check covers the figures quoted in sections 0 and 1, the note in section 4.6
and the gap audit. Taken from the notes' prose or tables without it, and compared by hand in the review: Qwen3.8-27B's contrast of −0.66
nats, the question-form remarks on Qwen3-8B and Mistral, the two contrasts of −3.73 and +0.88 nats, the ranges of calibrated
probability and the ratios of carriers in BG, the room and noise remarks in HCX, item and episode counts, and gate verdicts.

`python scripts/research/paperA_neutral_split.py --archive <archive>/research_2026-12 --out <file>` recomputes the
neutral-line split of LS, X1 and X2 (CPU, seconds). It stops unless the contrast reproduces the study's committed estimate in
every group it reports (LS's three cell groups; X1's and X2's plain failures, mention-matched failures and twins), in nats,
and for the failure groups in probability. Only the sum is checked this way: no study committed the two parts. It records the
SHA-256 of its archived inputs. The first version checked only the mention-matched group and mixed 223 "put" failures into one
TextWorld row; that is corrected. Intervals resample items (LS), games (X1, X2 ALFWorld) or worlds (X2 TextWorld).
