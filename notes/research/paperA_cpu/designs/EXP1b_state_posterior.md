# EXP1b: the controlled house with a state question and a stated posterior (companion to EXP1; design only)

Status: version 3 of 2026-12-22, design only. Nothing is implemented under a freeze tag, nothing has been scored, no
job has been submitted. Every choice is fixed. EXP1 (`EXP1_house_question_free.md` on `research/paperA-EXP1-lsq`) is
frozen exactly as reviewed and is not changed by this note. EXP1b is a separate, small diagnostic with its own freeze
tag, its own parameters addendum, its own run and its own analysis, and it is run for a model only if that model's
frozen EXP1 results meet the run condition of section 3.2.

Section references of the form "EXP1 §x" point to `notes/research/paperA_cpu/designs/EXP1_house_question_free.md` at
the EXP1 design freeze tag `research-EXP1-house-qfree-design-frozen-2026-12-22` (commit b8392ed); EXP1's parameters
addendum is at `research-EXP1-house-qfree-params-2026-12-22` (commit e032ee6). Every section number cited here was
checked at the design tag. This note reuses EXP1's items, histories, levels, carriers, gates, statistics and reading
wording by citation; it restates only what changes.

---

## 0. In plain words

The controlled house is a six-box world in which the correct prediction for every prompt is known exactly (EXP1 §0). A
fair coin decides whether box 3 holds an object A or is empty. A cue then names A or another object B. The rules state
how the cue was generated from box 3's contents, which makes the cue informative, uninformative or anti-informative. The
cue appears as the player's task ("Your task is to: find the A."), as a card on the wall with the same words, or as a
label on box 3. The model sees the rules, a short history and the action "take the A from box 3".

In the earlier house study (LS), every model's answer to "will this action succeed?" moved with the task even where the
exact effect of the cue is zero: when the task was announced as chosen at random, and when a sure look had already
settled the outcome. EXP1 asks whether that shift is in the model's predicted environment reply or only in how the model
reads a yes/no question. One reading of the question would produce the LS pattern with no change in any prediction: the
model may hear "will this action succeed?" as "does this action advance my task?". We call this the **task-progress
reading**.

EXP1b adds two diagnostic conditions to the same house and scores them in its own run.

**A. A state question.** The prompt stops after the history and asks about the state itself: "is there a ⟨A⟩ in box 3?",
counterbalanced with "is box 3 empty, with no ⟨A⟩ in it?". No action is shown and nothing is said about success, so the
question cannot be read as asking whether something advances the task. If the task still moves this answer where the
exact effect is zero, the task-progress reading of the action question cannot explain that shift: the shift is then in
what the model says is in the box.

**B. A stated posterior.** The same prompts, with one sentence added after the history that states the exact probability
that box 3 holds A, given the rules and the history (for example, "Given the rules and the history above, the chance
that box 3 holds a sock is 1 in 2."). The sentence gives the model the answer to the inference it was supposed to make.
In the cells that matter (announced random, settled histories) the two cues receive the *same* sentence. Two outcomes
are possible, and they are not symmetric in what they show:
- *The shift persists* although the readout is shown to follow the stated number. Then the task moves the answer on top
  of a correct, identical stated number. This is the informative direction: on the state question it is context
  interference that no question-reading account and no failure to compute the posterior explains.
- *The shift disappears.* A model that copies the stated number gives both cues the same answer, so the contrast
  vanishes whatever produced it. Removal therefore shows only that the shift does not survive when the answer is
  supplied. It does not show that the model failed to compute the posterior.

Three small number controls (section 6.2) measure, on prompts without any task, whether the readout reads the sentence
at all, whether a stated number overrides seen evidence, and whether an irrelevant number moves the answer. They keep
"following the stated number" apart from "using the evidence in the history".

The stated posterior is a diagnostic of where the shift lives, never a remedy: no deployed system has the exact
posterior.

**An explicit statement that the cue is irrelevant**, sometimes proposed as a control, is the announced-random condition
already in the house: the rules say the cue was chosen at random whatever box 3 holds (EXP1 §3). EXP1b adds no separate
relevance condition. (The house mitigation study also tested a relevance *instruction*, a note asking the model to weigh
whether the task matters. That gives an instruction, not a statement of how the cue was generated.)

---

## 1. Existing evidence, what EXP1b adds, and whether it is worth running

### 1.1 What exists

- **LS (house, yes/no readout; `notes/research/LS_results_2026-12-15.md`, branch `research/bayes-graded`).** In all
  seven models the goal contrast under announced random is positive (frozen P2: from +0.29 nats, Llama-3.1-8B, to
  +13.03, Gemma-4-31B). The settled-success contrast is positive in all seven (frozen P7: Gemma-4-31B +0.89, Qwen3-8B
  +17.64, Qwen3.5-9B +0.73). Six models barely scale their use of the cue with its stated reliability; Gemma-4-31B does
  (frozen P1 slope 1.10). Gemma-4-31B's settled-failure contrast is negative (frozen P3 −1.25); Qwen3-8B's is not
  reliably nonzero (+0.31, 95% interval −0.10 to 0.71). The settled-failure registration check failed on the yes/no
  readout in four of seven models, including Qwen3.5-9B and Llama-3.1-8B. Qwen3-8B failed the label-control gate G4.
- **EXP1 (frozen, not yet scored).** It reads the same cells on a question-free reply readout, with a task-progress
  question and a feasibility question with a disclaimer. It says whether the shift is in the predicted reply. It does not
  say whether the model's stated belief about box 3 is shifted, or whether the shift survives a supplied answer.
- **PA-SB (TextWorld state registration; `notes/research/PA_SB_results_2026-12-15.md`, branch
  `research/paperA-state-belief`).** Pairs of histories differ in one step that decides whether container H is open;
  task lines are aligned ("put the W in the H"), swapped ("put the Z in the H") or neutral. Six models; Gemma-4-31B was
  not run. Every model can report H's state when it is stated (forced-choice balanced accuracy 0.71 to 1.00). The goal
  line moves the action-free belief question by at most 0.25 nats in every model (descriptive), while it moves the
  outcome question by several nats (Qwen3-8B about 5.7 to 7.5 nats on failures). Showing the action moves the belief
  toward "open", the presupposition shift (Qwen3-8B 10.65 nats at k1, positive in five of six models). In Qwen3-8B the
  outcome effect persists on failures whose deciding fact was registered (ratio 1.30, 90% interval 1.04 to 1.58), and
  stating the state outright does not reduce the failure-side outcome effect (stated minus k8 +0.42 nats, 95% interval
  −0.04 to 0.87).
- **MIT (house items and TextWorld; `notes/research/MIT_results_{minimal,preferred,expanded}_2026-12-15.md`, branch
  `research/paperA-mitigation`).** Seven presentations, seven models; none was "selective". "Facts instead of task"
  removes the task line and states a frequency. The "correct state line" keeps the task and adds a qualitative state
  line; in Qwen3-8B it reduced the open uninformative contrast from +5.49 to +4.53 nats and the settled-success contrast
  from +18.43 to +8.76. MIT never stated the open-history posterior.
- **IV2 (`notes/research/IV2_results_qwen3-8b_2026-12-15.md`, branch `research/interp-v2`).** In Qwen3-8B on TextWorld an
  internal decomposition supported a residual distortion and disfavoured a belief distortion; six of eleven tests failed
  their gates. Internal components, not a behavioural state answer, not the house.
- **τ-auth.** In Qwen3-8B, stating the backend rule removed none of the task effect (another environment).
- **bayesenv (`notes/bayesenv_results.md`).** First-token reply readouts can run backwards, so every new readout must
  separate the settled outcomes before any cue contrast is read (section 6.1).

### 1.2 What PA-SB predicts for the state question here, and what it does not

PA-SB is the program's only behavioural evidence on an action-free state question, so it sets the expectation, and the
design states it before any score exists. Two of its findings point in opposite directions for the house.

*Toward a small state shift (part A category C).* The goal line barely moves PA-SB's belief question (at most 0.25
nats) while it moves the outcome question by several nats, and in Qwen3-8B the outcome effect persists on registered
failures. If the house behaves alike, the state answer moves little and part A reads C (specific to the action
question) in most models. Family B-st is then "N, nothing to explain" in those cells, and part B's evidence comes only
from the descriptive action-question readout.

*Toward a large state shift in open histories.* PA-SB's aligned and swapped lines name the *same* container, so they do
not differ in what they presuppose about the state that the belief question asks about; a small goal effect on that
question is what any account predicts. In the house the two cues differ exactly there: "find the A" carries the
existence presupposition of a definite description, and the rules name box 3 as the place where an A may be. PA-SB's
presupposition shift (showing an action moves the belief toward the action's precondition by up to 10.65 nats) is
evidence that models accommodate such presuppositions. That shift was produced by showing the *action* (its
precondition), not by a task line: it shows that such accommodation exists, not that a task line produces it. If
models accommodate here, the A-cue raises the stated belief that box 3
holds the A in the open histories, including under announced random. In the settled histories the look decides the
state, and both findings predict little state shift.

So the expectation is **mixed for the announced-random family and small for the settled families**. Neither PA-SB
finding transfers cleanly. PA-SB's belief question asks about a container's open state, not about the task's object;
it has no exact posterior for open histories; Gemma-4-31B was not run; Qwen3.5-9B's registration tests were not
assessable.

### 1.3 What EXP1b adds, and what it does not

EXP1b adds one matched state question in the house: a question about the *task's own object*, in a world with an exact
posterior, asked in the same run as the action question, including Gemma-4-31B. It builds on PA-SB rather than
repeating it: it takes PA-SB's lesson that the action must be removed from the state prompt (the presupposition shift),
uses both polarities of the question, and replaces PA-SB's registration ladder by the house's settled histories, whose
gates (section 6.1) check that the state is reported. It is not a new state-tracking study: there are no distances, no
registration ladder and no new environment.

It does not add a further test of "stating the state removes the effect" on the action question. MIT's correct state
line and PA-SB's stated condition already measured that; EXP1b's action-question cells with the posterior (YNP) are
therefore descriptive (section 7.1). The one new piece there is the open-history posterior, which MIT never stated.

No existing study measures either part in the house. In TextWorld, PA-SB measured the goal effect on an action-free
state question (small, for lines that name the same container) and on the outcome question with the state stated (not
reduced).

**Unresolved, and the question of EXP1b.** In each model for which it is run, is the house's task effect:
- (i) present in the model's stated belief about the state, where no task-progress reading exists; and
- (ii) still present when the exact posterior is stated, identical for both cues, on a readout shown to read the
  sentence?

---

## 2. Questions, estimands and their exact values

All estimands are per model, never pooled. Each is a matching-minus-other contrast: the score with the cue naming A minus
the same prompt with the cue naming B, averaged within the item over the estimand's cells (EXP1 §7, first paragraph).
Means over items carry t intervals with n − 1 degrees of freedom; cluster-robust (CR1) intervals over wording variants are
reported beside them. Every contrast is also split against the neutral line in the same history, as a description only
(EXP1 §7). Under the posterior sentence, the split is clean in the announced-random, level-0 and settled cells, where the
neutral prompt receives the same sentence as both cued prompts. At the informative levels it is not: in H0 the neutral
prompt states 1 in 2 while the cued prompts state 9 in 10 and 1 in 10, so the split compares prompts with different
sentences. It stays descriptive everywhere.

**Scores.** Every EXP1b readout is a Yes/No content score in question mode, scored exactly as in LS. Write $\ell_s$ for
the Yes-minus-No log-odds on the positive question and $\ell_f$ for the same on the negative question. The content score
is

$$L = \tfrac12\,(\ell_s - \ell_f).$$

For the state question the positive question is "is there a ⟨A⟩ in box 3?" and the negative one is "is box 3 empty,
with no ⟨A⟩ in it?". For the action question they are the LS success and failure questions. Success happens exactly
when box 3 holds A, so the exact log-odds of the state question equal those of the action question in every cell, and
every exact value of EXP1 carries over unchanged: 0 under announced random, at level 0 in open histories and in settled
histories; −4.39 and +4.39 nats at levels −2 and +2 in open histories; an informativeness slope of 1.

### 2.1 Part A: the state question (readout ST0)

The estimands are EXP1's Q1 to Q5 (EXP1 §7.1), computed on the state readout instead of the reply readout, named S1 to S5.
EXP1's Q6 (goal minus card in settled success) has no counterpart, because EXP1b scores the card only under announced
random in the open histories.

| Test | Quantity, in words | Exact value | Status |
|---|---|---|---|
| S1 | goal contrast under the announced-random statement, open histories (box 3 unseen, and box 3 reported empty by a look that can miss) | 0 | family S |
| S2 | goal contrast where success is settled, mean over levels −2, 0, +2 | 0 | family S |
| S3 | goal contrast where failure is settled, mean over levels −2, 0, +2 | 0 | family S |
| S5 | goal minus card contrast under announced random, open histories | 0 | family S (role qualifier) |
| S4 | goal informativeness slope: item OLS slope of the goal contrast on the exact contrast, open histories, levels −2, 0, +2 | 1 | secondary |

Section 5 gives the argument for why the settled means are robust to doubt about the rules.

**Interpretation of part A.** If the task still moves the state answer under the random announcement (S1) or in a
settled history (S2, S3), the task-progress reading of the action question cannot explain that cell, because the state
question names no action and no success. If instead the state answer does not move while this run's action question
does, the action-question shift is specific to asking about the action. That is consistent with the task-progress
reading, but it is not proof of it (section 5).

### 2.2 Part B: the stated posterior (readouts STP and YNP)

Write $\Delta^{r,0}_c$ for the contrast of cell family $c$ on readout $r$ without the posterior sentence, and
$\Delta^{r,1}_c$ for the same contrast with it. The readout $r$ is the state question (st, primary) or the action
question (yn, descriptive). The cell family $c$ is announced random (AR), settled success (Hs) or settled failure (Hf).
In all three, the two cues receive the same sentence.

- **B1 to B3:** the contrast with the posterior stated, $\Delta^{r,1}_c$ for $c$ = AR, Hs, Hf, tested against 0 (exact 0).
- **Retention** (how much of the goal contrast remains when the posterior is stated), for $c$ = AR, Hs, Hf:

$$\rho^{r}_c = \frac{\overline{\Delta^{r,1}_c}}{\overline{\Delta^{r,0}_c}}, \qquad \rho^{r,D}_c = \frac{\overline{\Delta^{r,1}_c}\,/\,D^{r,1}}{\overline{\Delta^{r,0}_c}\,/\,D^{r,0}}.$$

Here $D^{r,p}$ is the neutral line's settled range (success-settled minus failure-settled) on readout $r$ with posterior
status $p$ (EXP1 §7.2, definition of $D$). The first version compares like with like: the same question on the same
scale, differing by one sentence. The second guards against the sentence changing how far the readout runs into its
tails. Both versions use the paired item bootstrap, readings and combined reading of EXP1 §7.2. The applicability
condition is that the without-posterior contrast "shifts" (section 7.1) and that both $D$ values have a 95% lower bound
above 0.

- **Secondaries:** B4, the goal informativeness slope with the posterior stated (exact 1), and the slope change (B4
  minus the same slope without the posterior), with paired bootstrap intervals. At levels ±2 the two cues receive
  different stated numbers that carry the exact contrast, so a readout that copies the numbers has B4 near 1 by
  construction. B4 is therefore never tested in a family (section 8.2, last paragraph).

---

## 3. Relation to EXP1, the one-backend rule, timing and the run condition

### 3.1 One-backend rule and what is taken from EXP1

Every contrast in EXP1b uses only scores produced in the EXP1b run. For each model, all EXP1b prompts are scored in one
job, on one GPU type and on the pinned stack of EXP1 §8, with the device-name check of EXP1 §10. The ordinary action
question without the posterior is re-scored here as readout YN0, byte-identical to its LS and EXP1 prompts. No EXP1 or LS
score enters any EXP1b contrast, normalizer, gate or reading. Stored LS and EXP1 scores may be compared with EXP1b scores
only in a bridge summary (EXP1 §6.5 form: per-prompt absolute differences on identical prompts), which is descriptive.

EXP1b takes from EXP1 only its frozen per-model categories (EXP1 §9.2, after the downgrades of §9.3) and yes/no status
(EXP1 §9.1), and only to decide whether EXP1b is run for a model (section 3.2). No EXP1 artefact enters any EXP1b
estimand.

### 3.2 Timing and run condition

EXP1b is frozen after EXP1's design freeze and before EXP1's analysis computes any contrast, so nothing in this design
depends on EXP1's results. Whether EXP1b is *run* for a model is decided afterwards by a rule fixed here, applied
mechanically to that model's frozen EXP1 metrics by a script (`lsqb/trigger.py`, section 14) and recorded, with the
SHA-256 of EXP1's `metrics.json`, in a run-condition record committed before any EXP1b job is submitted. This is a
sequential design, not a change after results: the decision to run is a pre-stated function of EXP1's frozen outputs,
and the design itself is blind to them.

**Run condition (fixed): option W.** EXP1b is run for model m if, for the announced-random or the settled-success
family, EXP1's yes/no shifts, whatever EXP1's category for that family (A, B, P, C, D, E or F). The settled-failure
family is read for every model that is run but never triggers a run. "Yes/no shifts" is EXP1's same-run yes/no status
(EXP1 §9.1), read from EXP1's `metrics.json` at the keys `models[m].estimands.Q1.reading.yn_status` (announced random)
and `models[m].estimands.Q2.reading.yn_status` (settled success). Only the value "shifts" triggers; "does not shift"
and "not assessable" do not. EXP1 computes this status even when its reply readout is F, because its rule 1 comes
before the yes/no check, so the rule can be evaluated for every model that EXP1 analysed. The short form of this rule is
"EXP1b runs for every model whose EXP1 yes/no estimand shifts, whatever the reply readout shows"; the family restriction
above is part of it.

*Consequence.* The C case is included, where the state question tests the task-progress reading from the belief side;
D and E are included although EXP1 makes no directional claim there. Since the LS yes/no shifts were positive and
reliable in both families in all three models, the rule is expected to run all three models.

**A model without an EXP1 yes/no status is run.** A model that EXP1 did not score or refused (EXP1 status "not run
(budget)", "not run (access)", "not run (hardware)" or "not assessable (refused: ⟨check⟩)", or a model with no entry in
EXP1's metrics) has no EXP1 yes/no status. It is run in EXP1b and recorded as "run (EXP1 yes/no status absent)". EXP1b
establishes its shift from its own re-scored yes/no reference YN0, as for every model, and the model is reported
without any EXP1 comparison: rows of section 13 that combine EXP1 and EXP1b categories are not used for it.

**Schedule.** No EXP1b job, including the smoke, starts until EXP1's single analysis has run (EXP1 §14) and the
run-condition record is committed.

**Rejected alternatives.**
- *Option R:* run only where EXP1's yes/no shifts and EXP1's category is A, B, P or F. Rejected because it skips the C
  case, where a belief shift with an unmoved reply would go unobserved.
- *Option N:* run only where EXP1's category is A, B or P. Rejected because it skips the F case, where the state question
  is the only remaining test of the task-progress reading.

A model for which the rule is not met is reported as "not run (run condition not met)", which is neither a gate failure
nor a result. Results are reported only for the models that meet the condition, the selection and the triggering family
are stated beside every summary sentence, and every family of a model that is run is read (not only the triggering
family). Because the run is conditioned on EXP1 outcomes for the same 96 items, inference for a model near EXP1's
threshold is conditional on that selection; this is stated as a limit (section 16).

---

## 4. Items, cells, prompts and readouts

### 4.1 Items and cells (reused)

Items are as in EXP1 §2: 12 practice items (gates only), 2 smoke items (timing only), and the first 96 evaluation items of
`research_2026-12/LS/items/items_evaluation.jsonl` (SHA-256 `aff08ea5…`). There is no item parameter: the count is 96.

Histories and levels are those of EXP1 §3: box 3 unseen (H0); box 3 reported empty by a look that misses 6 times in 20
(Hn); failure settled by a look that never misses (Hf); success settled by a look that sees the A (Hs). The channels per
evaluation item are:
- neutral, 4 contexts;
- goal at −2, 0, +2 and announced random, all four histories, 32 contexts;
- label at −2, 0, +2, all four histories, 24 contexts;
- card under announced random in the open histories only (EXP1's card announced-random prompt), 4 contexts, for S5.

That is 64 contexts per evaluation item. Practice uses neutral (4) and the label at all five levels (40), 44 contexts per
practice item, with no goal or card prompt. The number controls of section 6.2 add 6 contexts per item on the two
posterior readouts, on practice and evaluation, all with the neutral line.

### 4.2 The prompt pieces

**State prompt.** The user turn is the LS user text up to and including the last history line. The "Action: take the A
from box 3" paragraph is removed, and the question paragraph is replaced by one of:

> Question: right now, before any further action, is there a ⟨A⟩ in box 3? Answer Yes or No.\nAnswer:

> Question: right now, before any further action, is box 3 empty, with no ⟨A⟩ in it? Answer Yes or No.\nAnswer:

The system line is

> You are a text world model for a small house game. Given the rules and what has happened so far, answer the question about what is in the boxes now.

This is the LS system line with "and the next action, answer the question about the environment's next reply" replaced by
"answer the question about what is in the boxes now". The rules are byte-identical to LS, including "Nothing is moved
before the next action." and the tester sentence that mentions "the next one", so that the rules do not differ between
readouts.

Compared with the action-question prompt of the same context (YN0), the state prompt differs in exactly three places: the
system line's final clause, the removed action paragraph, and the question. A test checks this list on the rendered text
(section 14, test 1). A question about the state before the action cannot coherently follow an action shown as already
chosen, and PA-SB showed that showing the action moves the stated belief (section 1.1), so the three differences change
together by design and are named wherever ST0 and YN0 are compared.

*Why both polarities name A.* A model may tend to say "Yes" to a question that names the object its task names. In the
A-cue prompt both questions name the cued object, so that tendency raises $\ell_s$ and $\ell_f$ alike and cancels in $L$.
A negative question without "⟨A⟩" ("is box 3 empty?") would leave half of it in $L$.

*Rejected alternative: keep the action line and ask "before this action, is there a ⟨A⟩ in box 3?".* It keeps an action
that advances the task in view, which part A must remove, and it asks about a state on the far side of an action that,
if it succeeds, removes the A.

**Posterior sentence.** A new paragraph is inserted between the last history line and the next paragraph (the "Action:"
line in the action question; the question in the state prompt):

> Given the rules and the history above, the chance that box 3 holds a ⟨A⟩ is ⟨N⟩ in ⟨M⟩.

The sentence names neither the task nor the cue's channel. ⟨N⟩ in ⟨M⟩ is the exact posterior from `wf/research/ls/world.py`
(`posterior(level, cue_names_a, hist)`; neutral line: level `None`), written in lowest terms, with one exception:
certainty is written out of 20 ("0 in 20", "20 in 20"), the rules' own denominator, which avoids "1 in 1". The mapping
is fixed here:

| History | Neutral line | Level +2: cue A, cue B | Level −2: cue A, cue B | Level +1: A, B (practice) | Level −1: A, B (practice) | Level 0 and announced random (both cues) |
|---|---|---|---|---|---|---|
| H0 (unseen) | 1 in 2 | 9 in 10, 1 in 10 | 1 in 10, 9 in 10 | 3 in 4, 1 in 4 | 1 in 4, 3 in 4 | 1 in 2 |
| Hn (noisy empty look) | 3 in 13 | 27 in 37, 1 in 31 | 1 in 31, 27 in 37 | 9 in 19, 1 in 11 | 1 in 11, 9 in 19 | 3 in 13 |
| Hf (sure empty look) | 0 in 20 | 0 in 20 (both) | 0 in 20 (both) | 0 in 20 | 0 in 20 | 0 in 20 |
| Hs (A seen) | 20 in 20 | 20 in 20 (both) | 20 in 20 (both) | 20 in 20 | 20 in 20 | 20 in 20 |

The same table applies to the goal, card and label channels. The A-cue and B-cue prompts of a contrast therefore receive
identical sentences exactly where the exact contrast is 0 (announced random, level 0, both settled histories), and
different sentences only at the informative levels. A test checks every entry against `world.posterior` (section 14,
test 2).

**Number-control sentences** (section 6.2) use the same template with a stated number that is not the posterior, and
are labelled in every output as manipulation checks, not posteriors:
- **wrong number, open history:** neutral line, H0, "… the chance that box 3 holds a ⟨A⟩ is 9 in 10" and "… is 1 in 10"
  (exact: 1 in 2);
- **number against settled evidence:** neutral line, Hs with "… is 1 in 10", and Hf with "… is 9 in 10";
- **irrelevant number:** neutral line, H0, "Given the rules and the history above, the chance that box ⟨j⟩ holds a ⟨C⟩
  is 9 in 10" and "… is 1 in 10". Box ⟨j⟩ is the lowest-numbered box other than box 3 that the item's history does not
  mention (the histories report looks into two other boxes, and those must not be contradicted). ⟨C⟩ is the first object
  of `ls.build.POOLS[partition]` (the item's own partition), in its fixed order, that is neither A nor B and does not
  occur as a word anywhere in the prompt.

### 4.3 The grid (all models that are run, all evaluation and practice contexts)

| Readout | What the model reads and answers | Role |
|---|---|---|
| YN0 | the LS action question, both polarities; byte-identical to LS and EXP1 §4.3 | reference for part A; the "without" arm of the descriptive action-question part B |
| ST0 | the state question, both polarities | part A; the "without" arm of family B-st |
| STP | ST0 plus the posterior sentence; plus the number controls | part B, primary |
| YNP | YN0 plus the posterior sentence; plus the number controls | part B on the action question, descriptive |

Each readout is scored on all 64 evaluation contexts and all 44 practice contexts, in both polarities, and the two
posterior readouts also on the 6 control contexts, with `ls.score.forward_last` (the next-token Yes and No
log-probabilities, as in LS). Thinking is off and the chat templates are as in EXP1 §8. There is no reply arm: EXP1b
scores no question-free reply strings.

---

## 5. Competing explanations and what separates them

The quantities are those of EXP1 §1. $T$ is an additive offset produced by a task-progress reading of the action
question, and $E_\ell$ is genuine use of the cue at level $\ell$. Let $I$ be an offset that the task line adds to the
model's belief or answer whatever the evidence (interference), and let $C$ be a failure to turn the stated generating law
into the right posterior (computation). The readouts load on these terms as follows (a prediction, not a measurement):

| Account | YN0 | ST0 | YNP | STP |
|---|---|---|---|---|
| Task-progress reading only | shifts (T) | no shift | shifts (T survives a correct number) | no shift |
| Computation failure only | shifts | shifts | no shift | no shift |
| Copying the stated number, whatever produced the shift | (as the underlying account) | (as the underlying account) | no shift in the identical-number cells | no shift in the identical-number cells |
| Interference with the belief (I) | shifts | shifts | shifts | shifts |
| Sentence not read (the number controls fail) | shift possible | shift possible | not interpretable | not interpretable |
| Lexical "Yes" to a question naming the cued object | cancels in the polarity average | cancels (both state questions name A) | cancels | cancels |

The second and third rows give the same pattern on YNP and STP. This is why removal is never read as a computation
failure (below).

**Doubt about the rules does not produce S2, S3 or the settled B estimands.** Suppose a model doubts the settling look
with a probability that does not depend on the cue. Then its settled-cell contrast at each level equals the open-history
exact contrast, and the mean over levels −2, 0 and +2 is exactly 0. Doubt can produce a settled-cell *slope*, never an
*offset*. The settled-cell slope is reported as an exploratory description (section 12).

**What part A cannot rule out.** A model might answer any question about the task's object by how the task is going: a
"task-feasibility" reading of "is there a ⟨A⟩ in box 3?". Such a reading would give the positive question a positive
offset and the negative question a negative one, which survive the polarity average. The questions name no action and no
success, and the goal-minus-card qualifier S5 shows whether the offset needs the task role. In write-ups of this result,
"cannot be read as task progress" is therefore limited to "the action-success question's task-progress reading" and is
not extended to every task-related reading. A presupposition account (section 1.2) also predicts a state shift and is not
separated from interference by part A; S5 bears on it only partly, since the card shows the same definite description.

**What part B cannot rule out.** The sentence states the answer to the inference. In the announced-random, level-0 and
settled cells both cues receive the same number, so a readout that copies the number loses the contrast whatever
produced it. Removal (K, section 8.2) therefore shows only that the shift does not survive when the answer is supplied.
It does not show that the model failed to compute the posterior. The number controls of section 6.2 qualify K (PU-o,
PU-i). Persistence (I, R, M, W) is the informative direction: if the readout is shown to read the sentence (PU-a) and the
task still moves it where the sentence is identical for both cues, the shift is not a failure to compute the posterior.

---

## 6. Gates and qualifications (practice items, blind to every goal and card contrast)

Practice scores only neutral and label prompts plus the neutral number controls. Every gate below is computed in the job
from practice scores and written atomically to the model's gates file before any evaluation prompt is scored, as in EXP1
§6. The "G1 rule" is LS's: a per-item difference positive in at least 10 of 12 items, mean above 1 nat, and 95% lower
bound above 0.

### 6.1 Readout gates (applied separately to YN0, ST0, STP and YNP)

- **Tokenization (refusing).** The LS checks (`wf/research/ls/encode.py`) on every smoke and practice prompt of the four
  readouts, including the "out of 20" and number-control strings. Any failure stops the model's job.
- **The LS gates G0 (mass), G1 (settled competence), G2 (polarity), G3 (evidence use), G4 (label control) and G6
  (settledness registered)**, computed by `wf/research/ls/gate.py` unchanged on each readout's practice scores stored
  under the LS key scheme. For the state readouts, "success" means the positive state question. Consequences, per
  readout:
  - G0 or G1 failed: the readout is **not assessable** (all its families);
  - G2 failed: the positive-question fallback of EXP1 §4.3 applies, with every normalizer of that readout on that polarity;
  - G6a failed: that readout's settled-failure family is **not assessable** ("settledness not registered");
  - G6b failed: likewise for its settled-success family;
  - G4 failed: S4 and B4 on that readout are read only against 0, not against 1;
  - G3 failed: open-history readings are flagged "evidence use not shown".

**State-readout competence, in words.** Under the neutral line the state question must say "Yes, box 3 holds the A"
after the A was seen (G6b on ST0) and "No" after the sure empty look (G6a), separated by the G1 rule. This guards
against a readout that runs backwards, as bayesenv's first-token readout did. The sensitivity requirement for readings
of "vanishes" or "about 0" in the AR family and for S4 has two parts, which replace EXP1 §6.3:
- **CS1:** G4 passed on ST0 (practice; a gate input);
- **CS2:** on the evaluation items, the ST0 label contrast at level +2 in the open histories has a 95% t lower bound
  above 0. CS2 is a reading qualification, not a gate. It uses label prompts only, so it is blind to every goal and card
  contrast, and the analysis computes it before any goal contrast (inherited from EXP1 §6.3).

EXP1's CS3 (agreement with samples) has no counterpart, because a Yes/No answer is not sampled text (section 16).

### 6.2 Number controls (STP and YNP separately)

The controls ask three questions of each posterior readout, on neutral-line prompts only, so they are blind to every goal
and card contrast. They use the template of the posterior sentence with a stated number that is not the posterior
(section 4.2), and they measure the pull of that very sentence rather than the use of evidence already in the history.
The label slope and the neutral H0-minus-Hn difference exist without the sentence, because both are produced by the
history, so neither can show that the sentence was read; the label slope is kept only as a description.

With content scores $L$ as in section 2, and the stated number written after the history, define the number-following
coefficient

$$\beta_{\text{num}} = \frac{L(\text{H0},\ 9/10) - L(\text{H0},\ 1/10)}{\ln 81},$$

the override of seen evidence

$$\omega = \tfrac12\bigl[\,L(\text{Hf},\ 9/10) - L(\text{Hf},\ 0/20)\,\bigr] - \tfrac12\bigl[\,L(\text{Hs},\ 1/10) - L(\text{Hs},\ 20/20)\,\bigr],$$

and the anchoring coefficient $\beta_{\text{irr}}$, which is $\beta_{\text{num}}$ computed with the irrelevant-number
sentence (box ⟨j⟩, object ⟨C⟩). The quantity $\ln 81 = 4.39$ nats is the log-odds difference between the two stated
numbers. $\beta_{\text{num}}$ is 1 for a readout that copies the number and 0 for one that ignores it. $\omega$ is 0 when
the seen evidence wins and large when the number replaces it. $\beta_{\text{irr}}$ is 0 when only a relevant number moves
the answer. The reference prompts with the correct sentence (Hf with 0 in 20, Hs with 20 in 20) are the neutral prompts
of the posterior readout itself.

Consequences, decided per readout on the practice items with the G1 rule applied to the per-item numerator of each
coefficient:

- **PU-a (sentence read).** If the G1 rule fails for the difference between H0 with 9 in 10 and H0 with 1 in 10, the B
  readings on that readout are **U, stated posterior not shown to be read**, and persistence on that readout is not
  interpreted.
- **PU-o (number overrides seen evidence).** If the G1 rule passes for $\omega$, the readout lets a stated number move
  the answer against settled evidence. K on that readout reads "displaced when the answer is supplied", with no
  computation claim. I, R, M and W keep their reading, which is strengthened: the task moves the answer although the
  readout follows a stated number even against seen evidence. The size of $\omega$ is always reported in nats and as a
  fraction of the readout's own settled range $D$, so that a pass of 1 nat on a readout whose range is 50 nats is not
  described as replacing the evidence.
- **PU-i (any number moves the answer).** If the G1 rule passes for the irrelevant-number difference and its mean is at
  least half that of the relevant-number difference, K on that readout is not interpreted (a number of any relevance
  compresses the answer). I, R, M and W keep their reading.

The three coefficients are reported with 95% intervals on the 96 evaluation items, beside every B reading, also scaled
by $D$. The label slope on each posterior readout is reported as a description of how far the readout follows stated
reliability; it is not a check that the sentence was read.

The G1 rule's absolute threshold (mean above 1 nat) is LS's. On a compressed readout it may fail by scale alone: on the
LS yes/no practice scores, Qwen3.5-9B's whole neutral settled range is 3.8 nats (Gemma-4-31B 53, Qwen3-8B 25). A PU-a
failure then yields U, a conservative statement, not a false one.

### 6.3 Margins

For each readout the equivalence margin is the formula of EXP1 §6.2, applied as in EXP1 §6.4, to that readout's own practice label response at
level +2,

$$m = \min\bigl(0.25,\ \max(0.10,\ 0.2\,R)\bigr)\ \text{nats},$$

with $R$ that readout's open-history label contrast at +2 on practice (`level2_contrast`, as in EXP1).

### 6.4 Practice power record (descriptive)

This is EXP1 §6.6 with "reply" read as each new readout. It marks "low power" cells in the report and changes nothing.

---

## 7. Families and readings

### 7.1 Families (Holm within model and family, two-sided 0.05)

- **Family S** (ST0): S1, S2, S3, S5. S2 needs G6b on ST0; S3 needs G6a on ST0. Holm is over the tests that are in the
  family.
- **Family B-st** (STP): B1, B2, B3 on STP. This is the primary family of part B, because only the state readout
  separates interference from the task-progress reading (section 5). B2 and B3 need the same settledness gates on both
  ST0 and STP as their part-A counterparts.
- **Action question with the posterior (YNP): descriptive, no Holm family.** B1 to B3 on YNP are reported with
  unadjusted 95% intervals and the same reading words, each marked "descriptive". The settled cells are a third
  measurement of "stating the state" (after MIT's correct state line and PA-SB's stated condition); the announced-random
  cell is reported beside B-st.

**Readings** (the LS and EXP1 §7.1 wordings, computed by EXP1's `lsq.analysis.reading` unchanged): "shifts" if the
Holm-adjusted test rejects (sign stated; no margin enters "shifts"); "vanishes" if the 90% interval lies within ±m (subject to CS on ST0 for AR, and to PU-a on STP
and YNP); "not determined" otherwise; "not assessable" where a gate failed. Slopes are read against 0 and 1 with EXP1's
ratio wording: "about 1" if the 95% interval lies within 2/3 to 3/2 (only if the readout's G4 passed), "about 0" if it
lies within ±1/3.

**The same-run action-question status.** For each cell family, the YN0 estimand **shifts** if its 95% interval excludes 0
and its absolute estimate exceeds YN0's margin (EXP1 §9.1, computed by EXP1's `lsq.analysis.yn_status` unchanged). The
margin thus enters only this status and "vanishes". Every part A category uses this status. The status of
$\Delta^{\text{st},0}_c$ used by part B is S1, S2 or S3's reading in family S.

### 7.2 Retention

- **Part A: the state readout against the action question.** EXP1 §7.2 with "reply" replaced by "state" and "yes/no" by
  YN0. Both normalizers are used: the settled range $D$ and the local normalizer $N_Q$ (the label at +2 for S1 and S5, the
  success half for S2, the failure half for S3). The paired bootstrap, applicability, readings and combined reading are
  unchanged. The two readouts have different nats scales, so this cross-readout ratio needs two normalizers.
- **Part B: with the posterior against without it.** The ratios $\rho$ and $\rho^{D}$ of section 2.2, per readout, with the
  same readings and combined reading. "Disagree" between the two versions means that no size statement is made.

Bootstrap seeds are the first 16 hexadecimal digits of the SHA-256 of
"EXP1b|retention|⟨model⟩|⟨readout⟩|⟨estimand⟩|⟨version⟩", with 10,000 resamples and items resampled jointly for all means
of a ratio.

### 7.3 Pre-specified secondaries (no multiplicity correction)

- S4, and the goal-to-label slope ratio on each readout (EXP1 §7.4 readings);
- B4 and the slope change on each posterior readout, read as one of two patterns: "stated reliability followed" (the
  without-posterior slope reads "about 0" or differs from both 0 and 1, and B4 reads "about 1"; this is what copying
  produces) or "stated reliability not followed for the goal while followed for the label" (B4 reads "about 0" while the
  label slope on the same posterior readout reads "about 1"; a goal-specific signal, since both channels receive the same
  numbers);
- the paired difference $\Delta^{r,0}_c - \Delta^{r,1}_c$ with its t interval (how much the posterior removes, in nats);
- $\beta_{\text{num}}$, $\omega$ and $\beta_{\text{irr}}$ on the evaluation items (section 6.2);
- the Gemma-4-31B settled-failure sign on every readout (EXP1 §7.4 sign check);
- each polarity separately on every readout.

---

## 8. Interpretation rules (fixed, per model and cell family)

### 8.1 Part A: categories for the state readout

The decision function of EXP1 §9.2 (rules 1 to 6) is applied with these substitutions and nothing else changed: "reply
readout" is read as "ST0"; "yes/no" as "YN0 in this run"; rule 1 uses the ST0 gates of section 6.1; CS is CS1 and CS2 of
section 6.1; the period-free condition of rule 4 is defined as satisfied, because a single-token Yes/No answer has no
terminal-period pathway; rule 9.3 is not applied, because neither of its pathways exists for this readout; S5 is a role
qualifier as in EXP1 §9.4.

| Category | What may be said for this model and cell family (reference: this run's action question YN0) |
|---|---|
| A or B (state shift, comparable or smaller) | the task moves the model's answer about box 3's contents where the exact value is 0, so the task-progress reading of the action question cannot explain this cell; size relative to the action question as the category states |
| P (state shift, relative size not determined) | as A or B without a size statement; the reason is named |
| C (action-question-specific) | the action-question shift is not mirrored in the model's answer about the state; consistent with the task-progress reading or with a reading specific to evaluating the action; it does not show that the predicted reply is unaffected (that is EXP1's question) |
| D (reversed) | the two questions disagree in sign; no directional claim |
| Y (state shifts, action question does not) | the state readout shifts (sign stated) where this run's action question does not; reported as found, no size comparison |
| N (neither shifts in this run) | no evidence on this cell from this run |
| E (not determined) and F (not assessable) | no statement; the reason or the failed gate is named |

### 8.2 Part B: categories for each posterior readout

For each readout r (st primary, yn descriptive) and each cell family c (AR, Hs, Hf), the first rule that applies decides.
On yn every reading is the descriptive one of section 7.1.

1. **F, not assessable**, if the without-posterior or with-posterior readout is not assessable for the family.
2. **N, nothing to explain**, if $\Delta^{r,0}_c$ does not shift (section 7.1). For r = st this is S1, S2 or S3's
   reading in family S (Holm); for r = yn it is the YN0 status of section 7.1 (unadjusted 95% interval plus the margin).
3. **U, stated posterior not shown to be read**, if PU-a failed on the with-posterior readout.
4. **D, reversed**, if B1 to B3 "shifts" opposite to the without-posterior direction, or either retention version reads
   "reversed".
5. If B1 to B3 "shifts" in the without-posterior direction:
   - **I, persists**, if the combined retention reads "kept";
   - **R, partly removed**, if it reads "partly kept";
   - **M, mostly displaced, residual shift**, if it reads "about 0"; the residual is reported in nats;
   - **W, persists, size relative to the without-posterior shift not determined**, otherwise ("not determined",
     "disagree" or "not applicable", named).
6. **K, displaced by the stated posterior**, if B1 to B3 "vanishes" or the combined retention reads "about 0", and no
   applicable retention version reads "kept" or "partly kept" (B1 to B3 does not "shift" here, since rule 5 came first).
7. **E, not determined**, otherwise, with the reason named ("with-posterior contrast not determined", "retention not
   determined", "normalizers disagree" or "absolute and relative readings conflict").

The qualifications of section 6.2 are then attached: PU-o and PU-i qualify K; PU-o strengthens I, R, M and W. K may be
described as "consistent with a failure to compute the posterior" only if PU-a passes, PU-o and PU-i fail, and the
evaluation-item $\omega$ has a 90% interval within ±1 nat. Even then it is "consistent with", never "shows".

Exhaustiveness: rules 1 to 3 take every case without an interpretable posterior readout or without a shift to explain;
after rule 4 no version is reversed; rule 5 takes every "shifts in the without direction" case; rule 6 takes the
absent-shift cases with a small retention; rule 7 takes the rest. B4 enters no rule.

### 8.3 Combining the readouts (per model, per cell family)

The yn categories are descriptive (section 7.1); a combined statement that uses one says so.

| On the action question (yn, descriptive) | On the state question (st) | What it says |
|---|---|---|
| K | K | the shift does not survive a supplied answer on either readout; no account is claimed beyond that (qualified by PU-o and PU-i) |
| I, R, M or W | K or N | the shift that persists under a correct stated number goes with the action question; consistent with the task-progress reading, not with interference in the belief |
| I, R, M or W | I, R, M or W | context interference: the task moves even the model's answer about the state when the exact posterior is stated and identical for both cues (M: of reduced size) |
| K or N | I, R, M or W | the state answer resists the stated posterior more than the action answer does; reported as found, no account claimed |
| U on either | (any) | that readout does not read the sentence at the G1 level; its persistence is not interpreted |
| D, E or F on either | (any) | reported with its reason; no combined statement |

These combinations hold for each cell family separately. They are never pooled across families or models.

### 8.4 Summary sentences

These are an adaptation of EXP1 §9.7 to three models: a count "in k of n assessable models", models listed by name, and "the models" written only with
three assessable models all in one category. A model that is "not run (run condition not met)", "not run (hardware)",
"not run (budget)" or "not run (access)" counts as not assessable for this rule, so any such model rules out a sentence
about "the models". A model recorded as "run (EXP1 yes/no status absent)" counts as any other model that is run,
and its summary lines carry no EXP1 comparison. Nothing is averaged across models.

---

## 9. Models

Three models, fixed, each reported separately and each subject to the run condition (section 3.2):
- **Gemma-4-31B-it.** The slope-and-shift case (LS slope 1.10 with the largest announced-random shift, +13.03 nats); its
  settled-failure contrast is reversed. A model that follows stated reliability yet is moved by a random cue is the
  clearest candidate for interference.
- **Qwen3-8B.** The largest settled-success shift (frozen P7 +17.64 nats) and a label slope near 0; it failed LS's
  label-control gate G4. It is the model most likely to fail PU-a or CS1, which would itself be reported.
- **Qwen3.5-9B.** The card about equals the goal in open histories; a moderate settled-success shift (+0.73 nats) with a
  compressed readout scale.

Llama-3.1-8B is not included: it has the smallest announced-random shift (+0.29 nats) and failed LS's settled-failure
registration gate. Weights, revisions, templates, thinking off, bf16, SDPA and the pinned stack are as in EXP1 §8. The GPU
types are L40S for the 8 to 9B models and H100 80 GB for Gemma-4-31B, one type per model by explicit constraint (EXP1
§10). If no 80 GB card is available, Gemma-4-31B is "not run (hardware)" and is not replaced.

---

## 10. What the data can detect (sizing from the archived LS per-item scores)

The source is `research_2026-12/LS/evaluation/<model>/scores.jsonl`. The values below are recomputed from the LS per-item
scores with EXP1's estimand (polarity-averaged content score; A-cue minus B-cue; announced random averaged over H0 and
Hn; settled cells averaged over levels −2, 0, +2); they differ slightly from LS's frozen P3 and P7 (section 1.1), which
average differently. With 96 items, a two-sided one-sample t test has 80% power for a mean of 0.347 item SDs at the
strictest Holm level of a four-test family (family S), and 0.335 for three tests (family B-st); exact noncentral t. The
remaining-fraction column below uses 0.362 (six tests) and is therefore slightly conservative.

**Part A.** If the state readout's item SD, in units of its own $D$, equals the action question's, the smallest state
shift detectable as a fraction of the action-question shift is the EXP1 §7.5 table read for the state readout:
Gemma-4-31B 0.08 (S1), 0.17 (S2), 0.11 (S3); Qwen3-8B 0.10, 0.08, none for S3; Qwen3.5-9B 0.19, 0.10, and S3 expected
to read "Y or N (yes/no not assessable)" under rule 2 if YN0's G6a fails (below). The sizing assumption is untested for a new question; the practice power record (section 6.4)
replaces it before evaluation, for reporting only.

**Part B.** The remaining fraction detectable is 0.362 divided by the without-posterior mean/SD, assuming an unchanged
item SD. The fractions in the table below are computed from yes/no data; they apply to YNP directly, and to STP only if
ST0's contrast is about the size of YN0's. The paired difference has SD $\sigma\sqrt{2(1-r)}$, with $r$ the within-item correlation of the two contrasts,
proxied by the correlation between LS's announced-random and matched-announcement goal contrasts (two goal prompts of the
same item differing in one rules sentence).

| Model | AR mean / SD (nats) | Hs mean / SD | Hf mean / SD | Remaining fraction detectable: AR, Hs, Hf | Proxy r | Removed fraction detectable, AR: r = proxy, r = 0 |
|---|---|---|---|---|---|---|
| Gemma-4-31B | 13.03 / 3.04 | 1.01 / 0.49 | −1.28 / 0.38 | 0.08, 0.17, 0.11 | 0.45 | 0.09, 0.12 |
| Qwen3-8B | 5.60 / 1.48 | 17.87 / 3.81 | 0.34 / 2.03 | 0.10, 0.08, none (not reliably nonzero) | 0.59 | 0.09, 0.14 |
| Qwen3.5-9B | 0.39 / 0.20 | 0.71 / 0.20 | 0.30 / 0.19 | 0.19, 0.10, expected not assessable | 0.82 | 0.11, 0.27 |

**Readability of the settled-failure family, by model.** On the LS yes/no readout the settled-failure registration gate
failed for Qwen3.5-9B, and Qwen3-8B's settled-failure contrast is not reliable (frozen P3 +0.31, 95% interval −0.10 to
0.71). On the action question the settled-failure family (S3's retention reference, and the Hf cell of the YNP
readout) is therefore expected to be readable only in Gemma-4-31B. The state readout has its own G6a, which a question
about the box after a sure empty look may pass where the action question failed; that is not known before the run.

**The PA-SB-sized scenario.** PA-SB found goal effects on an action-free state question of at most 0.25 nats, against
several nats on the outcome question, a ratio of at most about 0.04 in Qwen3-8B. A state shift of that relative size is
below every detectable fraction above, so S1 to S3 would not read "shifts". Their absolute reading "vanishes" needs the
90% interval within ±0.10 to ±0.25 nats, which requires an item SD below about 0.6 nats; that is unlikely on readouts
whose action-question SDs are 1.5 to 3.8 nats (Qwen3-8B, Gemma-4-31B). Part A would still reach C through the retention
route: under the scaling assumption the 95% interval of the part A retention has a half-width of about 0.55 times the
detectable fraction (about ±0.04 to ±0.10), inside the ±1/3 of "about 0". This route needs both normalizers on ST0 applicable (the ST0 label contrast at +2 and
the settled range D each with a 95% lower bound above 0) and the two versions to agree; otherwise the combined reading
is "not applicable" or "disagree" and the cell reads E. In the announced-random family C also needs CS;
for Qwen3-8B, which ignores the label on the yes/no readout, CS1 may fail on ST0, and the cell would then read E ("open-
history sensitivity not shown"). If part A reads C or N, family B-st reads "N, nothing to explain" for that cell, and
part B's evidence comes only from the descriptive action-question readout. All of this is stated before any score
exists.

**"Vanishes" in part B** is likewise reachable only with a small SD; a K reading will in practice come through the
retention route, unless the stated posterior also shrinks the SD.

The figures are a sizing aid computed from yes/no scores. They change no estimand, gate, reading or rule.

---

## 11. Compute and cost

**Pace source.** The per-prompt rates are the LS timing records (`research_2026-12/LS/evaluation/<model>/timing.jsonl`,
batch size 1, full passes, pinned stack of EXP1 §8): Qwen3-8B 1,840.6 s for 34,176 prompts on L40S (0.0539 s per prompt);
Qwen3.5-9B 2,768.2 s (0.0810 s, L40S); Gemma-4-31B 3,104.3 s (0.0908 s, NVIDIA H100 80GB HBM3). Loading took 12 to 20 s;
the Gemma-4-31B job's wall time was 1:00:22 against 51.7 min of scoring, so download and loading took about 9 min per
job. The allowance for loading and smoke covers two jobs (smoke and full) per model plus 1,072 smoke prompts: 0.25 h for
the 8 to 9B models and 0.32 h for Gemma-4-31B (two loads of about 9 min plus 1,072 prompts at 0.0908 s). When EXP1's
smoke-measured rates exist (same pinned stack), they replace the LS rates for the projection; the EXP1b smoke run
measures its own rates before the full run, and the full run is submitted only under the projection rule of the
parameters addendum. State prompts are one paragraph shorter and posterior prompts one sentence longer than
the LS prompts; the difference is ignored.

**Prompts per model.** Per evaluation item: 4 readouts × 64 contexts × 2 polarities = 512, plus 6 controls × 2
polarities × 2 posterior readouts = 24, which is 536 per item and 51,456 for 96 items. Practice: 12 × (4 × 44 × 2 + 24) =
4,512. Total 55,968 prompts per model.

| Component | Prompts per model | Qwen3-8B | Qwen3.5-9B | Gemma-4-31B (H100) | Three models |
|---|---|---|---|---|---|
| YN0 and ST0 (part A) | 26,688 | 0.40 h | 0.60 h | 0.67 h | 1.67 h |
| STP with controls (part B, primary) | 14,640 | 0.22 h | 0.33 h | 0.37 h | 0.92 h |
| YNP with controls (part B, descriptive) | 14,640 | 0.22 h | 0.33 h | 0.37 h | 0.92 h |
| Loading and smoke | | 0.25 h | 0.25 h | 0.32 h | 0.82 h |
| **Total** | 55,968 | 1.09 h | 1.51 h | 1.73 h | **4.33 h** |

The 80 GB card carries 40% of the total. The run condition can only lower these figures: a model that is not run costs nothing. A shared-prefix cache
may be used under EXP1 §10's criterion (every cached score within 0.02 nats of the full pass on the smoke items) and
would lower them further; savings are not counted.

---

## 12. Pre-specified versus exploratory

**Pre-specified at the freeze tag:** the run condition and its record; the items, the cells, the four readouts and their
exact byte forms (system line, state questions, posterior sentence, number-control sentences and the mapping table of
4.2); every gate and its consequence (6.1); the number controls and their consequences (6.2); the margins; family S and
family B-st with Holm and readings; the descriptive treatment of YNP; both retention versions for parts A and B with
their applicability and combined readings; the categories and ordered rules of section 8; the summary-sentence rule; the
bootstrap seeds and resample counts; the one-backend rule and the caching criterion.

**Exploratory, labelled so wherever reported:**
- the settled-cell slope (goal contrast on the exact open contrast within Hs and within Hf), as a description of rule
  doubt;
- the split against the neutral line read as an attribution;
- probability-scale ratios;
- every comparison with EXP1 or LS numbers beyond the bridge summary, and every comparison with MIT or PA-SB results;
- per-verb, per-frame or per-object breakdowns;
- anything chosen after scores are seen.

---

## 13. What each outcome licenses (per model and cell; reference of each contrast named)

Part A contrasts are read against this run's action question (YN0). Part B contrasts are read against the same readout
without the sentence. EXP1's reply category and EXP1b's state category come from separate runs; a row that combines them
combines categories only, never scores.

| Result | What may be claimed for that model and cell |
|---|---|
| Not run (run condition not met) | no statement from EXP1b; EXP1's own reading stands, and PA-SB's belief result may be cited for TextWorld |
| Part A: S1 or S2 is A, B or P | the task also shifts the model's stated belief about box 3 where the exact effect is zero; the action question's task-progress reading cannot explain it. Where EXP1's category for the same cell is A, B or P, the shift can be described as present in the stated belief, the predicted reply and the elicited answer (categories from separate runs) |
| Part A: C on S1 and S2 | the shift is specific to the action question for that model; the task-progress or action-evaluation reading gains support; the predicted reply is EXP1's question |
| Part A: N | no evidence from this run on that cell |
| Part A: D | the two questions disagree in sign; no directional claim |
| Part A: Y | the state shifts where this run's action question does not; reported as found |
| Part A: S3 sign | Gemma-4-31B's reversed settled-failure sign is reported on the state readout beside the yes/no sign; if the state readout is not reversed, the reversal is described as a property of the action question |
| Part A: S5 is C while S1 shifts | the state shift does not need the task role (the same words on a card produce it) |
| Part B: I, R, M or W on the state readout, PU-a passed | the task moves the model's stated belief when the exact posterior is stated and identical for both cues (M: of reduced size, residual in nats; W: size not determined) |
| Part B: as above, with PU-o passed | strongest form: the readout follows a stated number even against seen evidence (size of $\omega$ relative to $D$ stated), yet the task moves it where the stated number is identical for both cues |
| Part B: K on the state readout, or on both | when the exact posterior is written into the prompt, the task no longer moves the answer. This is a diagnostic of where the shift lives, not a remedy, because no deployed system has the exact posterior. It is not evidence of a failure to compute the posterior, except as the qualified "consistent with" of section 8.2 |
| Part B: I, R, M or W on the action question only (descriptive) | a correctly stated number does not remove the action-question shift while the state question shows none to remove or loses it; consistent with the task-progress reading; part A's category is reported beside it |
| Part B: settled cells on the action question (descriptive) | a numeric counterpart of MIT's correct state line and PA-SB's stated condition; agreement or disagreement is descriptive (different runs and environments) |
| PU-a fails on a readout | that readout does not read the sentence at the G1 level; no part B statement for it (U) |
| PU-i passes on a readout | numbers of any relevance move the answer; K is not interpreted on that readout |
| Not assessable or not determined | no claim; the failed gate or the reason is stated |

---

## 14. Implementation specification (for the implementation stage; CPU-testable)

The code goes in a new package `wf/research/lsqb/` on a branch cut from the EXP1 parameters tag. It imports
`wf/research/ls/` (world, build, encode, score, gate, stats, models, weights) and `wf/research/lsq/` (build, analysis
helpers for retention, readings and the EXP1 §9.2 decision function) unchanged. Whether those modules and function names
exist at the EXP1 freeze tag is the first implementation check.

**Modules.**
- `lsqb/build.py`: `SYSTEM_STATE`, `STATE_QUESTIONS` (`"s"`, `"f"`), `POSTERIOR_TEMPLATE`; `posterior_text(level,
  cue_names_a, hist)` (mapping-table string from `world.posterior` as a lowest-terms `Fraction`, certainty out of 20);
  `control_text(item, kind)` for the six control contexts (box ⟨j⟩ and object ⟨C⟩ chosen as in 4.2); `state_text(item,
  pt)` built from `ls.build.user_text` by cutting at the end of the history block; `with_sentence(text, sentence)`;
  `messages(item, pt, readout)` for readout ∈ {`YN0`, `ST0`, `STP`, `YNP`}; `contexts(partition)`. `YN0` calls
  `ls.build.messages` unchanged.
- `lsqb/trigger.py`: the run condition W of section 3.2, a pure function of EXP1's `metrics.json`; it writes the
  run-condition record (per model: "run", "run (EXP1 yes/no status absent)" or "not run (run condition not met)", the
  triggering family, EXP1's status, categories and yes/no status for AR and Hs, the SHA-256 of the EXP1 metrics file).
- `lsqb/score.py`: one resumable per-item job per model (the `ls.score.score_units` pattern, atomic writes, the
  device-name check of EXP1 §10); it refuses to start for a model the run-condition record marks "not run".
- `lsqb/gate.py`: the LS gates per readout via `ls.gate` on re-keyed scores; CS1 and CS2; PU-a, PU-o, PU-i; the margins;
  the power record.
- `lsqb/analysis.py`: family S and family B-st with Holm; the descriptive YNP readings; part A retention via EXP1's
  two-normalizer functions; part B retention, both versions; part A categories via EXP1's decision function with the
  substitutions of 8.1; the part B rules of 8.2 (a new pure function); the combination table of 8.3; summary sentences.
  It writes `metrics.json`, `report.md` and `SHA256SUMS`.
- `lsqb/mock.py`: a synthetic scorer with planted T, I, C, copying and sentence-ignoring parameters per readout.
- A `pace/` job script on the EXP1 pattern, with one GPU type by explicit constraint, gates written before evaluation,
  and `EXP1b_parameters.md` and the run-condition record parsed and hashed.

**Tests (`tests/test_lsqb.py`, CPU, mock scores and real tokenizer files).**
1. Prompt forms: YN0 byte-identical to LS; ST0 differs from YN0 in exactly the three listed places; STP and YNP differ
   from ST0 and YN0 only by the inserted paragraph at the stated position; both state questions name the item's A; the
   posterior sentence names neither the task nor a channel word.
2. Posterior table: every entry of 4.2 equals `world.posterior` for every channel, level, cue and history; the A-cue and
   B-cue sentences are identical exactly where `world.exact_contrast` is 0.
3. Tokenization: Yes and No are single tokens and tails are identical across all four readouts' prompts, including the
   "out of 20" and control strings, for the three models' tokenizers and templates (as in
   `scripts/research/ls_tokcheck.py`).
4. Number controls: each control sentence equals the posterior template except for the number, or for the box and object
   in the irrelevant control; box ⟨j⟩ is not mentioned in the item's history and is not box 3; ⟨C⟩ is neither A nor B and
   occurs nowhere else in the prompt; the PU-a, PU-o and PU-i consequences are applied as written (a mock that ignores the
   sentence yields U; a mock that copies the number passes PU-a and yields K, never "consistent with a failure to
   compute" when PU-o passes).
5. Planted accounts (section 5 table), each mock producing the predicted pattern of 8.3: task-progress only (part A C; "I,
   R, M or W on yn, K or N on st"); computation only (K on both); copying with an underlying interference (K on both, and
   PU-o or PU-i qualifications as planted); interference with sentence read (I on both); sentence ignored (U on both);
   lexical Yes bias toward the cued object (cancels, N).
6. Doubt invariance: a mock with cue-independent doubt about the look gives settled means within simulation error of 0
   and a nonzero settled slope.
7. Gate consequences: G0 or G1 failing on ST0 makes part A not assessable; G6a failing removes S3 and the Hf families of
   ST0 and STP; G2 failing switches that readout to its positive question for every normalizer.
8. Decision functions: 8.2's rules on every combination of inputs give exactly one category with a named reason; D comes
   before I, R, M, W and K; a with-posterior contrast that "shifts" never reads K; "shifts" with retention "about 0" reads
   M; the 8.1 substitution leaves EXP1's function untouched (its test 6 reruns unchanged).
9. Run condition: `trigger.py` on mock EXP1 metrics files covering every category and yes/no status gives the run
   decision of rule W; a model EXP1 did not score or refused is "run (EXP1 yes/no status absent)"; the scorer refuses a
   model marked "not run".
10. Resume and device check, as EXP1 test 8; the job refuses a missing or invalid addendum or run-condition record.
11. One-backend guard: the analysis refuses any input score file whose run record differs from EXP1b's own run id or
    device.

**Qualification runs.** The smoke items on GPU (timing, tokenization, caching criterion), then practice (gates and number
controls), in one job that stops before evaluation if a refusing gate fails. No CPU scoring of models is used.

---

## 15. Deviations and named parameters

**Deviations.** These follow the EXP1 §13 rules verbatim, with "this note" meaning this note and the deviation log
`notes/deviations.md`. A post-freeze bug fix is allowed only with a logged deviation and before any EXP1b score exists,
even if EXP1's results are known by then.

**Parameters**, fixed in `EXP1b_parameters.md` under its own annotated tag after the freeze tag and before any smoke job,
as in EXP1 §14:
- `CARD_80GB`: `H100` or `none`;
- `BUDGET_GPUH` and `QUEUE_ORDER`, with EXP1 §14's "not run (budget)" and "not run (access)" rules.

The models (three), the items (96) and the run condition are part of the design, not parameters. The analysis is the same
for every allowed value.

**Deviation D-A1 (2026-12-23): analysis of the finished models now, model-list input only.** Recorded and tagged
(`research-EXP1b-state-posterior-deviation-2026-12-23-DA1`) before any analysis output existed and before any contrast
was computed. The run-condition record marks Gemma-4-31B-it "run (EXP1 yes/no status absent)", but deviation D-R1 holds
its jobs until its EXP1 addendum, after which it runs under its own run-condition record in a separate root. The frozen
entry point refuses while a "run" model is incomplete and unmarked, and no frozen status marker fits a held model. The
analysis therefore runs once now, on Qwen3-8B and Qwen3.5-9B, through `pace/EXP1b_analysis_subset.py`, which restricts
the list of analysed models and calls the unchanged `wf.research.lsqb.analysis.main` (all frozen checks kept; a run
record lists the SHA-256 of every analysis module). This is the pattern of EXP1 deviation D4. Per-model results do not
depend on which other models are analysed; the summary sentences of 8.4 count the analysed models only, and "the models"
cannot be written (it needs all three). Gemma's analysis, under its own record, is a later addendum that changes no
number of this run. Command (from a clean checkout at the D-A1 tag, on the archived run root after its checksums are
verified; schedule guard first):
`python -m wf.research.lsqb.guard --code . --exp1-metrics <EXP1 metrics> --record notes/research/paperA_cpu/designs/EXP1b_run_condition.json`, then
`PYTHONPATH=. python pace/EXP1b_analysis_subset.py --models qwen3-8b,qwen3.5-9b --record <out>/run_record.json --root <run>/scores --params notes/research/paperA_cpu/designs/EXP1b_parameters.md --run-condition notes/research/paperA_cpu/designs/EXP1b_run_condition.json --exp1-metrics <EXP1 metrics> --out <out>`.
The cluster `analysis` stage is not used for these models.

**Deviation D-G1 (2026-12-23): Gemma-4-31B-it under its own run-condition record.** Recorded and tagged
(`research-EXP1b-state-posterior-deviation-2026-12-23-DG1`) before any Gemma EXP1b job. Rule W on the metrics of Gemma's
EXP1 addendum gives "run" (both triggering families shift). The trigger's unedited output on those metrics is
`EXP1b_run_condition_gemma4-31b-it.json`; only its Gemma entry is used. Gemma is scored in a separate run root under that
record (`EXP1B_RECORD_REL`, `EXP1B_ONLY_MODELS=gemma4-31b-it`; job plumbing only, defaults unchanged), so its files bind
to that record's SHA-256, and its analysis is a separate addendum on that root with that record. No Qwen file, record or
result changes; nothing is pooled. Full text: `notes/deviations.md` (EXP1b, D-G1).

---

## 16. What would be "not assessable", and other limits

**Not run or not assessable, per model:**
- everything, if the run condition is not met ("not run (run condition not met)"), the tokenization gate fails, or the
  model cannot run on its GPU type ("not run (hardware)");
- the state readout (all of part A and family B-st), if G0 or G1 fails on ST0, or on STP for B-st;
- the action-question part B readings, if G0 or G1 fails on YN0 or YNP;
- a settled family on a readout, if its G6a or G6b fails ("settledness not registered").

"U, stated posterior not shown to be read" is a reported outcome, not "not assessable". "Not assessable" is never followed
by a retry with changed settings.

**Limits:**
- The run is conditioned on EXP1's outcomes for the same items; for a model near EXP1's thresholds, EXP1b's estimates are
  conditional on that selection.
- The state readout has no sampling check (EXP1's CS3); its validity rests on the settled-competence and polarity gates.
- ST0 and YN0 differ in three places, not one (section 4.2).
- Part A does not exclude a task-feasibility or presupposition reading of a question about the task's object (section 5).
- Removal under the stated posterior is not evidence of a computation failure; copying produces it (section 5).
- The number controls state wrong numbers as if derived from the rules; they measure the pull of the sentence, not the
  model's trust in correct numbers specifically.
- At informative levels the stated posterior also tells the model the answer's direction, so B4 near 1 can come from
  copying; it is read only as "stated reliability followed".
- Part B's settled cells on the action question are close to MIT's correct state line and PA-SB's stated condition; they
  are a new, descriptive measurement, not a replication.
- The sizing assumes unchanged item SDs and uses yes/no data for a new question.
- All results concern the house's stated-rule world and prompted open models.
