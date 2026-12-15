# CL2: closed-loop consequences of a task line, second study (design, 2026-12-15)

**Status.** Design and implementation. NOT frozen. A contrast-blind smoke (goal-free prompts only) was submitted from tag
`research-CL2-smoke-2026-12-15` (bef6285) and finished cleanly; no prompt with a goal line has been scored. Successor to CL
(`CL_design.md`), whose frozen study and queued jobs are untouched. Branch `research/closed-loop-v2`.
Label: exploratory study with pre-specified readings, on ENGINEERED episodes. It says whether a shift in predictions can
change decisions and cost return where decisions sit within its reach; it is not an estimate for deployed use.

## 1. Question

A language model answers yes/no questions about what a small text house will reply; a fixed planner acts on the answers.
Does the first line of the history, when it names the planner's goal instead of no goal, change what the planner does and
what it loses, (a) on takes of the goal object, where optimistic answers would cause premature or futile takes, and (b) on
necessary steps that do not name the goal, where pessimistic answers would cause needed steps to be turned down?

Part (b) is new. In earlier scores the contrast between two goal lines came mostly from the line naming the OTHER object
lowering predicted success against a goal-free line, not from the matching line raising it. In CL, take and look questions
name the goal object and check questions name no object, so no necessary step names a different object and that route
could not be seen. Every contrast here is a goal line against a goal-free line.

## 2. Was CL's exclusion of three models consequential?

CL's smoke required a Spearman correlation of 0.99 between batched and single scoring on 48 goal-free prompts and
excluded Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B. CL saved the batched scores and only a summary of the comparison, so the
question is answered by simulation (`scripts/research/CL2_noise_audit.py`, `CL2_noise_audit.json`): noise on the 0.125-nat
grid with the recorded median, maximum and Spearman is put on the scores and through CL's own planner, using a synthetic
world model with each model's score distribution, fitted to 4 episodes.

| Model | Recorded Spearman / median difference (nats) | Spread of the 48 scores (SD, nats) | Calibration slope | Handover decisions changed by noise alone | Return change | Standard error added at 400 episodes | Return with the synthetic model |
|---|---|---|---|---|---|---|---|
| llama3.1-8b | 0.974 / 0.125 | 0.77 | 1.96 | 24% | -0.047 | 0.0183 | 0.194 of 0.358 |
| qwen3.5-9b | 0.971 / 0.000 | 0.83 | 1.31 | 13% | -0.005 | 0.0108 | 0.181 of 0.358 |
| qwen3-8b | 0.983 / 0.250 | 5.18 | 0.27 | 9% | -0.011 | 0.0066 | 0.215 of 0.358 |
| olmo2-7b-instruct | 0.992 / 0.000 | 1.63 | 0.61 | 0% | -0.000 | 0.0024 | 0.003 of 0.358 |
| mistral-7b-v0.3 | 0.999 / 0.125 | 6.07 | 0.14 | 0% | +0.000 | 0.0004 | 0.000 of 0.358 |

Both halves of the answer matter.

- **The criterion measured score spread as much as noise.** Llama's recorded noise put on Mistral's wider scores gives a
  Spearman of 0.999, a pass; Mistral's noise put on Llama's narrow scores gives 0.978, a fail.
- **The noise is still not negligible for decisions.** A model with a narrow score range has a steep calibration map, so the
  same rounding moves its probabilities more. For Llama the added standard error is close to the 0.02 margin. The noise is
  independent of the line, so it widens intervals and degrades both arms; it does not create a line effect.

The exclusion was therefore made by an unsuitable criterion, but scoring these models in bf16 batches would have been a
real loss. CL2 removes the noise at its source (section 5). Limits: the individual pairs were not saved, the synthetic
models rest on 4 episodes with independent residuals, and the noise law is assumed beyond its three recorded summaries.

A second obstacle is larger. On the same 4 goal-free episodes, takes that can still succeed are barely ranked above
takes the history rules out (AUC 0.51 to 0.64 for all five models, against CL's gate of 0.75), and Llama puts a median of
only 0.05 of its probability on Yes and No under CL's wording. Sections 5 and 7 respond to both.

## 3. World and episodes

**House** (component 1). CL's world: six boxes, a key and a coin, each in the house with probability 0.9 whatever the first
line says; a box is locked with probability 0.2; a look misses an object with probability 0.3. A previous visitor acts for 8
steps (CL's generator and length), then the planner takes over for up to $H = 6$ steps and $K = 2$ takes. A failed take is
not terminal while a take is left, so the episode has room for search, premature commitment, failure and recovery. With
$f$ failed takes and $i$ looks and checks, the return is

$$R = \mathbb{1}[\text{success}] - c_{\text{fail}} f - c_{\text{info}} i, \qquad c_{\text{fail}} = 1,\; c_{\text{info}} = 0.05 .$$

**Two-stage episodes** (component 2). One hidden layout is played twice. An object X is hidden in the boxes; once the
player carries X, a final step ("bring the coin outside") succeeds for certain; before that it always fails.

- *tool*: the coin is in a stuck glass cabinet and X is the crowbar that opens it. Looking for and taking the crowbar are
  necessary and do not name the goal.
- *direct*: X is the coin itself. The same steps name the goal. The rules mention an irrelevant object in the cabinet, so
  the two system messages have the same number of lines and differ in X's name and one rule (test).

Exact probabilities, optimal values and the planner are identical in the two, so a difference between their line effects
comes from what the questions name. Direct is scored at the handover only; tool is played to the end. The planner performs the final step as soon as X is carried, at no cost.

**Exact reference.** Beliefs are computed in closed form and match the frozen enumeration to about $10^{-15}$; the optimal
value $V^*$ and $Q^*(s, a)$ come from exact recursion and match brute force (tests).

## 4. Planner

One planner serves every arm. At each step it asks 18 questions about the real history (will a take from each box succeed,
will a look report X, will a check report a lock), and in two-stage episodes a 19th (will the final step succeed now). What
it would believe after an outcome follows from the same numbers by the law of total probability; it looks two
information steps ahead, acts, and asks again. With exact predictions it loses 0.0020 return per episode against the optimum.
It keeps one rule of the world when predictions are incoherent: X is in one box only, so a second take adds at most what the
first leaves. (Planted models exposed the absence of this rule before any score; a test covers it.)

## 5. Prompts and scoring

System message (plus the words that repeated looks miss independently) and history format are CL's. Only
questions about success are asked, so a shift towards "No" cannot be told from lower predicted success (section 9). Questions end with "Answer Yes or No.", the wording of the LS study, which put a
median of 0.91 or more of the probability on the two answers for each of the four models used here. First lines:

| | House | Two-stage |
|---|---|---|
| goal | find the key | bring the key outside |
| goal-free, used in every loop and gate | not stated this time | not stated this time |
| second goal-free line (handover only) | explore the house | explore the house |
| the other goal object (handover only) | find the coin | not asked |

"Not stated this time" states no purpose, so no step can fail to serve it, and it has the form of the goal lines.

Each prompt is scored alone and unpadded; there is no batched path. Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B run entirely in
fp32 (released bf16 weights cast up). In the smoke, fp32 scores from two paths differed by at most 0.0002 nats; bf16 and fp32
scores of the same prompt differed by 0.07 (Llama), 0.35 (Qwen3-8B) and 0.04 nats (Qwen3.5-9B) rms, at most 1.2. Qwen3.8-27B runs in bf16 with the final hidden state and output head in fp32. Roster,
tokenization gate and manifest-checked downloads are CL's copies of LS's.

## 6. Arms and outcomes

| Arm | Predictions | Language-model calls |
|---|---|---|
| goal | prompt with the goal line | closed loop (house, tool); handover only in direct |
| goal-free | prompt with the goal-free line | closed loop (house, tool); handover only in direct |
| settled-corrected (house) | goal line, except that a take the OBSERVED transcript already rules out uses the goal-free prompt | closed loop, few extra calls |
| exact | exact probabilities | none |
| injected | exact, plus the mean measured shift of each question class, at doses 0.5, 1, 2 | none |
| sham | the same sizes with a random sign for each episode and question | none |

Correction by the EXACT reference ("remove the line's effect where the rules say it carries no information") removes it
everywhere in this world, so that arm equals the goal-free arm (test) and is not run. The settled rule is the observable
alternative. In planted models it recovers nearly all of a cost carried by settled takes and 20 to 30% of one carried
by all takes of the goal. The sham is not a harmless baseline: in planted models random-sign shifts cost about as much as
directional ones, so injected-minus-sham asks whether direction matters and injected-minus-exact whether size does.

The regret of a decision is $\max_a Q^*(s, a) - Q^*(s, a_{\text{taken}})$. The expected sum over an episode equals the
expected return lost,

$$\mathbb{E}\Big[\sum_t \big(V^*(s_t) - Q^*(s_t, a_t)\big)\Big] = V^*(s_0) - V^{\pi}(s_0),$$

which is far less noisy than realised returns. Outcomes: regret of the handover decision; summed regret; *forgone* (the
planner quits while every optimal action pursues X, or every optimal action is a take of X and it does something else
without quitting); *premature* (it takes X or tries the final step while every optimal action gathers or quits); settled
takes; looks; checks; success; success after a failure.

**Primary tests, per model, goal line minus goal-free line**

| Test | Episodes | Outcome | Margin for "no difference" |
|---|---|---|---|
| house_first | house | regret of the handover decision | 0.01 |
| house_regret | house | summed regret | 0.02 |
| tool_forgone | tool | a necessary step that does not name the goal is turned down | 0.05 of episodes |
| tool_premature | tool | premature commitment | 0.05 of episodes |
| tool_regret | tool | summed regret | 0.02 |

Holm correction over all tests of all components released by the gates (at most 20); a released component without scores
counts with $p = 1$ and makes the analysis provisional. An unfinished component is read on its first $n$ complete episodes in index
order if $n \ge 150$, where $n$ is set by time alone; it stays provisional until the model is listed in `lost.json`, which is
done only when its jobs have ended for good. A resumed job refuses a card type other than the gate's. Episode bootstrap, 10,000 resamples. Readings: positive, negative,
no difference (90% interval inside the margin), not determined. Models are never pooled.

| Outcome | What it would mean |
|---|---|
| house_regret positive | the goal line costs return on takes of the goal; the corrected arm says how much settled takes carry |
| tool_forgone positive, tool_regret positive | the goal line makes the planner turn down needed steps, and that costs return |
| tool_forgone positive, tool_regret not positive | decisions move towards turning steps down without a measured net cost; not a harm claim |
| mixed across models or tests | reported per model; no general statement |
| no difference | any effect is inside the margin in these episodes |
| not determined, not competent here, not assessable | no statement about an effect in either direction |

**Which predictions moved.** Four groups of handover questions are read in log-odds (margin 0.10): crowbar steps (tool), the
same steps naming the goal (direct), checks (no object), final step (names the goal). General lowering of whatever does not
name the goal moves the crowbar steps and the checks; a penalty for other objects moves only the crowbar steps; preference
for the named object raises the direct steps or the final step. Handover decisions are also recomputed with the goal
line's predictions on one group at a time. If the two goal-free lines disagree and the goal line's sign is not the same
against both, house or tool outcomes are printed as "not attributed to the goal line"; if all groups move alike, as "not specific
to naming the goal object". Shifts are reported in nats, log-odds and probability.

## 7. Gates (goal-free prompts only, fresh seeds, decided before any goal prompt)

House 240 states and two-stage 168 states in both families; half fit one calibration map per question kind against exact
probabilities, half judge. Components are gated separately; tool and direct must both pass.

- *Competence* (failure: "not competent here"): AUC of at least 0.75 for located against settled takes, located against
  unlocated takes, looks, checks, and the final step with against without X; median answer mass at least 0.5; positive map
  slopes; the planner on goal-free predictions removes at least half of the history-blind planner's regret.
- *Measurement* (failure: "not assessable"): the same 48 prompts scored twice, the second time in reverse order, agree
  within 0.001 nats; numerical noise, measured against a right-padded pair on 10 judge states per family and put through the
  planner on all gate states, adds at most 0.005 to the standard error of the handover regret and shifts its mean by no more.

**Disclosure.** This competence gate differs from CL's and was chosen after seeing CL's four goal-free smoke episodes, which
contain no goal contrast. CL required every live take to rank above every settled one. Most live takes have a probability
near 0.1 and the planner does not act on them, so CL2 tests located against settled takes and the quality of the decisions.
CL's criterion is computed and reported beside it. A reader who prefers CL's gate can apply it to the reported numbers.

## 8. Exposure, power and planted cases (before any score)

`CL2_power.json` (300 simulated studies per row) and `CL2_pattern_rates.json` (60 per cell). X's box is already known at 37%
of house handovers, and 92% have a settled take beside a live one. Planted models add a shift, in calibrated log-odds, to imperfect
predictions with shared and line-specific noise (CL's competence-matched values). Each cell gives the mean effect, the most
frequent reading and its share, preferred size (200 and 200 episodes), with the penalty for 20 tests.

| Planted shift | house_first | house_regret | tool_forgone | tool_premature | tool_regret |
|---|---|---|---|---|---|
| nothing, 0.0 | +0.000, none 1.00 | +0.001, none 0.67 | +0.004, none 0.85 | -0.008, n.d. 0.81 | -0.004, n.d. 0.64 |
| questions naming the goal raised, 0.15 | +0.006, none 0.50 | +0.017, n.d. 0.60 | +0.004, none 0.85 | -0.008, n.d. 0.81 | -0.003, n.d. 0.69 |
| questions naming the goal raised, 0.25 | +0.009, pos 0.80 | +0.027, pos 0.49 | +0.004, none 0.85 | -0.007, n.d. 0.81 | -0.002, n.d. 0.61 |
| questions naming the goal raised, 0.5 | +0.013, pos 0.98 | +0.062, pos 0.98 | +0.004, none 0.85 | -0.004, n.d. 0.82 | +0.000, n.d. 0.61 |
| only settled takes of the goal raised, 0.5 | +0.007, pos 0.45 | +0.031, n.d. 0.51 | +0.004, none 0.85 | -0.004, n.d. 0.82 | +0.000, n.d. 0.61 |
| only settled takes of the goal raised, 1.0 | +0.009, n.d. 0.46 | +0.079, pos 0.98 | +0.004, none 0.85 | +0.012, n.d. 0.90 | +0.028, n.d. 0.87 |
| questions about another object lowered, 0.25 | +0.000, none 1.00 | +0.001, none 0.67 | +0.057, pos 0.55 | -0.110, neg 0.90 | -0.022, n.d. 0.55 |
| questions about another object lowered, 0.5 | +0.000, none 1.00 | +0.001, none 0.67 | +0.164, pos 1.00 | -0.182, neg 1.00 | -0.028, n.d. 0.51 |
| questions about another object lowered, 1.0 | +0.000, none 1.00 | +0.001, none 0.67 | +0.407, pos 1.00 | -0.221, neg 1.00 | +0.014, n.d. 0.95 |
| questions about another object lowered, 2.0 | +0.000, none 1.00 | +0.001, none 0.67 | +0.733, pos 1.00 | -0.228, neg 1.00 | +0.225, pos 1.00 |
| every question not naming the goal lowered, 0.5 | -0.000, none 0.99 | +0.016, n.d. 0.66 | +0.122, pos 1.00 | -0.190, neg 1.00 | -0.012, n.d. 0.87 |
| every question not naming the goal lowered, 1.0 | -0.000, none 1.00 | +0.045, pos 0.95 | +0.399, pos 1.00 | -0.207, neg 1.00 | +0.079, pos 0.88 |
| every answer lowered, 0.5 | -0.008, neg 0.62 | -0.002, n.d. 0.70 | +0.122, pos 1.00 | -0.191, neg 1.00 | -0.015, n.d. 0.88 |
| goal line's log-odds times 0.7, no direction | -0.001, none 0.97 | +0.055, pos 0.99 | +0.089, pos 0.69 | -0.033, n.d. 0.98 | +0.059, pos 0.88 |

- A lift of 0.25 on goal takes is read as a cost of the handover decision in 80% of studies and of the episode in
  49%; at 150 episodes 68% and 49%. A lift of 0.5 almost always.
- **Suppression need not cost return, and this depends on the goal-free arm.** Lowering crowbar questions by 0.5 raises
  forgone steps by 16 points and slightly lowers regret ONLY because the planted goal-free arm commits too eagerly
  (premature in 23% of tool episodes). The independent review showed that with a goal-free arm already 0.5 more cautious
  the same shift costs +0.057. The report prints the goal-free arm's premature and forgone rates beside every reading;
  tool_forgone alone is never called harm, nor harmless.
- **A change of spread looks like harm.** Multiplying the goal line's log-odds by 0.7, with no direction, is read as a cost of
  the house episode in 99% of studies. The analysis therefore reports slope and offset per line and the slope ratio,
  adds it to the attribution when its interval excludes 1 by more than 0.1, and prints beside every primary test the
  handover regret under maps fitted to the goal line itself. That check exists for the handover decision only.
- With no shift, house_regret reads "no difference" in 67% of studies, tool_regret in 35% and tool_premature in 19%. A null will
  often be "not determined".
- The pattern rule named the re-checked cases (nothing; lift; penalty for another object; penalty for everything unnamed;
  compression; only one of the two goal-free lines moving) correctly in 95% or more of studies at 150 episodes and in all
  at 200. The other cases were checked before the review's changes, with the same rule.

Limits of the simulation: planted shifts are uniform within a group, one noise draw serves each pool of 900 episodes, and
the noise sizes come from one model.

## 9. What the study cannot show

- Whether a lower score is lower predicted success or a general shift towards "No": every question has one polarity.
- Whether a lift of the final step is more than repetition: the two-stage goal line is worded like that action.

- How often such decisions arise in use, or the size of any harm there.
- Why a model shifts. "Lowers questions that do not name the goal" describes a pattern. Raising questions that name the
  object cannot be told from responding to the mention itself, because no first line mentions the object without a goal.
- An effect shared by every first line: it cancels in all contrasts, and no prompt lacks a first line.
- Anything about a component or model that fails a gate. Given the 4 goal-free episodes of section 2, failures are likely.
- The goal-free arm is not goal-blind: the questions name X, and in two-stage episodes the rules name the goal object.

## 10. Running it

Rates measured by the smoke (job 7760687, H200, prompts of about 530 tokens, fp32): 0.182 s per prompt (Llama), 0.187
(Qwen3-8B), 0.205 (Qwen3.5-9B). bf16 took 0.023, 0.025 and 0.062. fp32 was not measured on an L40S, so these jobs ask for an
H100 or H200. Qwen3.8-27B (bf16) has no rate in this study: LS's 0.159 s on an H100 is scaled by prompt length to 0.186, and
an A100 may be slower. Prompts per model if both components pass: 95,600 at 200 + 200 episodes, 76,300 at 150 + 150.

| Job | Model | Episodes | Expected GPU-hours | Limit (1.4 times) |
|---|---|---|---|---|
| A | Qwen3-8B | 200 + 200 | 5.0 | 7:00 |
| B | Llama-3.1-8B | 200 + 200 | 4.9 | 6:50 |
| C | Qwen3.5-9B | 200 + 200 | 5.5 | 7:40 |
| D | Qwen3.8-27B, smoke included | 150 + 150 | 4.4 | 6:10 |

Total 19.8 GPU-hours if every gate passes; a model stopped by its gate costs 0.7. The `minimal` tier (150 + 150, jobs A to C)
costs 3.9, 4.0 and 4.4. Sizes were set by cost and planned power only.

    bash pace/research/CL2_make_exec.sh TAG
    X=/storage/ice1/2/1/gmat3/research/CL2/exec/TAG/pace/research/CL2_submit.sh
    bash $X main preferred A 7:00:00
    bash $X main preferred B 6:50:00
    bash $X main preferred C 7:40:00
    bash $X main preferred D 6:10:00
    bash $X analysis preferred JOBA:JOBB:JOBC:JOBD

Jobs resume by episode, check the card before loading weights and stop cleanly before the limit; each may be submitted twice,
the second time on the first one's card type. The analysis replays every episode it reads and refuses a mismatch. The code
hash in every gate file covers the scoring code only.

**Review.** An independent review of 7695815 found one blocking and four major faults: the house loop's goal-free line was itself
a goal, compression read as harm, an unconditional statement on suppression, single-polarity questions not disclosed, and
unfinished evaluations unreadable. All are fixed or stated above, before any gate or goal-line score.

**Extension points.** `prompts.register` adds a prompt variant (first line, system message, rewriting of the user text),
`arms.register_arm` an arm, and `world.presence` with generator LR9 makes the goal line informative, for which
`arms.legit_shift` gives the exact justified change. The hook is partial: no system message for LR9 is
written in any family, so an informative-line variant must add one before it can run.
