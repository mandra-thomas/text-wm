# W9: iterated learning from agent-generated experience (specification, version 2, 2026-12-11)

**Status.** A specification and CPU-only infrastructure. Exploratory, not frozen, no scientific data, no GPU use.
Substantive iterated experiments are deferred: they run only if compute remains **and** the single-round studies justify
them, by the rule in section 8. Version 1 was reviewed independently
([review_W9_2026-12-11.md](review_W9_2026-12-11.md), verdict "needs fixes before use"); version 2 answers every point
(section 12).

**Branch and code.** `research/W9-iterated`, cut from `research/B-house` at e740aae. The package
`wf/research/iterated/` imports the frozen house-environment modules (`wf/research/house/`) and changes none of them.

## 1. The question

### 1.1 In plain words

A *predictor* (world model) is trained on an agent's experience to say what an action will do. The agent then uses the
predictor to choose actions. Its choices decide what experience is collected next, and that experience trains the next
predictor. Every training study in this project so far runs this cycle once, with a fixed policy. W9 asks what happens
over repeated cycles.

The quantity followed is the *task effect*: how much the predicted chance that an action succeeds changes when only
the one-line task changes, from one naming the action's object (*aligned*) to one naming another object (*other*). On a
*settled* action, one the history already proves will fail, any task effect is an error. On an *unsettled* action, the
error is the *excess*: the task effect beyond the exact warranted one. Over rounds these errors can grow
(amplification), shrink (correction) or stay put.

Three distinctions have to be kept apart:

1. **Where observations come from:** the real environment, or the previous predictor's own simulated rollouts.
2. **Why the data change when the policy changes:** *selection* (the policy's choice carries information about hidden
   facts the history does not show) or *state distribution* (different situations are visited).
3. **Whether errors are amplified or corrected.**

### 1.2 Existing evidence

- **Workstream B** (`research/B-house`, `B_results.md`, d9d596a) is the one-round anchor. It trained OLMo-2-1B on
  20,000 logged episodes of a small simulated house in which every exact probability can be computed. Training on
  episodes of a *privileged* player (one that sees the hidden layout) produced about 1.4 to 1.6 nats (natural-log odds)
  more excess than training on the same actions *replayed* on fresh layouts, a pre-specified difference. The same
  contrast on settled actions was not determined with three seeds. Descriptively, training on exact probabilities
  instead of realised replies removed the excess and kept part of the warranted task use (0.34 of 0.48 nats).
- **The theory note** (`research/theory-invariance`, `theory_task_invariance.md`, 8d2bb8e) shows that selection by the
  logging policy cannot itself create a task effect on settled actions; a learner that reads the history imperfectly
  can still carry one over from unsettled actions (its section 3.3).
- **The selective-invariance pilot** (`research/selective-invariance`, `SI_pilot_runs.md`, 31901a9) found no task effect
  where training data were plentiful and one where they were thin. Which situations are plentiful is exactly what a
  changing policy changes.
- **Agent harm and D** (`research/agent-harm`, `research/D-exposure`) found that in ALFWorld the situations that matter
  were too rare to test. In the house they occur by construction, so W9 starts there.

Existing agent loops (agent harm; Option C on `main`) used a predictor inside an agent but never retrained it.

## 2. Formal setup

### 2.1 World, policies, data

The house (B's `world.py`) has a hidden state $s$, one of 3,136: where each of two objects is, if anywhere, and which of
six boxes are locked. The task line $g$ is "find the key", "find the coin" or "explore the house". A generator draws
$s \sim p(s \mid g)$: under **LR1** the task line says nothing about the state; under **LR9** a named object is present
with probability 0.9 instead of 0.5. Actions $a$ look in, take from or check a box; the observation $o$ does not depend
on $g$.

Round $k$ has a policy $\pi_k$, data $D_k$ and a predictor $q_k$. A policy is *history-only* if it never reads $s$.
Each round retrains from the same starting point (a *cold start*) on that round's data alone (*fresh* mode):

$$\pi_k = \Pi(q_{k-1}), \qquad D_k \sim \mathcal{D}(\pi_k,\, q_{k-1}), \qquad q_k = \mathcal{A}(D_k).$$

Here $\Pi$ is the policy rule, $\mathcal{A}$ the learner, and $\mathcal{D}$ depends on $q_{k-1}$ beyond the policy only
when observations are simulated. In fresh mode the previous predictor reaches the next one through the policy and, with
rollouts, through the observations; nothing else is remembered. (The code also has an *accumulate* mode, training on
all rounds so far. It answers a different question and is not planned.)

With a finite sample $q_k$ is random, so the round map has no exact fixed point. Two things are meant instead: the
*population* map, with $\mathcal{A}(D_k)$ replaced by the exact conditional the data follow, may have a fixed point; and
a finite-sample run may become *stationary*, its round-to-round change no larger than that of a run whose policy never
changes.

### 2.2 The policy rule

For a task naming an object not yet carried, with probability 0.2 the policy acts uniformly at random. Otherwise it
draws among the six takes of that object and looking into an unopened box, with weights

$$\text{take from box } b:\ \exp\!\left(q_{k-1}(\text{success})/0.05\right), \qquad \text{look (in total)}:\ \exp(0.2/0.05).$$

Once the object is carried, and for "explore the house", it acts as B's same-information policy. Round 0, with no
predictor, uses that policy throughout.

The rule is smooth on purpose. Version 1 used a threshold, which did not respond to errors below about 1 nat and jumped
above it, so errors could not feed back. The two constants were chosen on exact probabilities only, before any trained
predictor was run through the rule. Two checks are required of any policy rule. First, with exact predictions it must
beat the same-information policy: it does (over about 4,040 goal episodes per generator, the goal object is taken in
22.6% against 19.1% at LR1, difference 3.6 points with standard error 0.7, and 52.0% against 37.1% at LR9, 14.9 points
with standard error 0.9). Second, it must respond to small errors: section 7.1 gives the measured response.

A *privileged component* is added in some arms: at each non-random step, with probability 0.5, the choice is made by
B's privileged player. It is the only way hidden state enters a policy.

### 2.3 Exact references

Let $\mathrm{lik}(h \mid s)$ be the probability of the history's observations in state $s$. The *interventional*
probability, the one a planner needs, treats actions as set:

$$p^{\text{int}}(\text{success} \mid h, g, a) = \frac{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,\mathbf{1}[a \text{ succeeds in } s]}{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)}.$$

The *logged* probability under policy $\pi$ also weights each state by how likely $\pi$ was to choose those actions:

$$p^{\text{log}}_{\pi}(\text{success} \mid h, g, a) = \frac{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,c_\pi(s)\,\mathbf{1}[a \text{ succeeds in } s]}{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,c_\pi(s)}, \qquad c_\pi(s) = \pi(a \mid h, g, s) \prod_t \pi(a_t \mid h_{<t}, g, s).$$

For a history-only policy $c_\pi$ is the same for every state and cancels, so the two agree. (This is the standard
result for selection on observed variables. It needs the policy's predictor not to have been trained on the outcomes of
the very episodes being collected.) What each kind of data teaches a perfect learner is therefore known exactly:

| Data | What a perfect learner of it would predict |
|---|---|
| Real, history-only policy | the interventional probability |
| Real, privileged component | the logged probability of that round's policy |
| Real, with take replies redrawn (section 4.2) | the interventional probability |
| Single decisions (section 4.2) | the logged probability with the prefix policy for the history and the round's policy for the last choice |
| Simulated | the previous predictor itself |

### 2.4 What follows before any experiment

Three consequences narrow the question.

1. **Real feedback and a history-only policy.** Every action has positive probability, so a perfect learner predicts
   the interventional probability in every round, starting from round 0. In the population nothing is amplified and
   nothing needs correcting. Any dynamics come from finite data and imperfect learning.
2. **A privileged component.** The logged probability depends on the round's policy only through its choice
   probabilities along the queried history. How often a situation is visited cancels. So a changing state
   distribution cannot change what a perfect learner would predict. Whether the excess grows or shrinks as the predictor
   feeds back is a calculation, not a guess (milestone M1a). The reviewer's check under version 1's rule found it
   shrinking: an over-optimistic predictor makes the history-only part choose the same takes as the privileged part,
   which dilutes the information in the choice. On settled actions the logged probability is 0 in every round, so any
   settled effect is the learner's.
3. **Simulated observations.** A perfect learner reproduces the previous predictor, errors included. What a finite
   learner adds is open: its own sampling noise (errors wander with no preferred sign), or its built-in preferences. A
   learner that shrinks thin estimates toward ignoring the task would *lose* excess over generations.

### 2.5 Splitting the excess

Let $E(q)$ be the excess of section 5 and $r_k$ the exact reference of round $k$'s data. Then, as an identity,

$$E(q_k) = E(r_k) + \bigl[E(q_k) - E(r_k)\bigr].$$

The first term is what the data contain. The second is everything else: imperfect learning, thin support, and also
selection that is present but under-learned. Only the second is called a *shortcut* here; in a privileged arm the first
is the correct answer to the wrong question.

## 3. Hypotheses

- **Amplification.** Repeated updating makes the errors larger than a single update does.
- **Correction.** Repeated updating makes them smaller, because real failures come back as data.
- **Stability.** After the first update, further updating changes nothing of useful size.

Each may hold in one setting and not another, so each is tested separately in three settings: *support* (history-only
policy, real feedback), *selection* (privileged component, real feedback) and *generations* (history-only policy,
simulated observations). In every setting the test is the same: the arm that keeps updating against an arm that updated
once. That makes the three hypotheses mutually exclusive outcomes of one contrast.

| Outcome of "keeps updating minus updated once" | Reading in that setting |
|---|---|
| Determined, positive | amplification |
| Determined, negative | correction |
| Interval inside the margin | stable after one update |
| Anything else | not determined |
| Either arm incompetent in any round used | uninterpretable |

## 4. Arms and controls

### 4.1 Arms

All arms share, within a seed and round, the same tasks and hidden layouts. Rounds run from 0 to 5: round 0 has no
predictor, round 1 is the first update, and rounds 2 to 5 are where repeated updating differs from one update. Each arm
uses its own kind of policy from round 0, so no component is switched on by hand mid-run.

| Arm, in plain words | Role |
|---|---|
| History-only policy, updated every round, real feedback | support setting |
| The same, but the policy stays at its round-1 version while predictors retrain on fresh data | its one-update control |
| Policy with a privileged component, updated every round, real feedback | selection setting |
| The same, policy frozen at round 1 | its one-update control |
| History-only policy, updated every round; from round 1, observations simulated by the previous predictor | generations setting |
| The same, but every round's observations simulated by round 0's predictor, under the policy that predictor gives | its one-generation control |
| Same-information policy in every round (fixed policy) | noise floor: how much a predictor changes from round to round when nothing is coupled |

### 4.2 Controls that isolate a channel

- **Selection, with the state distribution held fixed.** Yoked to the privileged arm: the same policies, histories and
  actions, episode by episode. The only change is the reply the learner sees for each take, redrawn from the exact
  interventional probability. Any difference from the privileged arm is selection, whether seen in the data or
  mislearned.
- **State distribution, with the amount of data held fixed.** Two arms learn exactly one decision per episode, made by
  the round's policy. In one, the situations leading up to it come from the round's own policy; in the other, from
  round 0's policy, in every round. New layouts are drawn each time. (Version 1 reused round 0's episodes. That let a
  predictor trained on their outcomes steer choices on those same layouts, leaking hidden state.)
- **Replayed actions** (B's control). Secondary: it removes selection but also changes the histories.
- **Positive control for simulation.** Rollouts from the exact interventional probabilities must look like real data,
  including never letting a failed take succeed on retry.
- **Negative control.** A uniformly random policy in every round.
- **Unlimited learner.** The predictor is set to the exact reference of its data, showing the population map alone.

Two differences stay *total effects*, and are reported as such: real against simulated feedback, and own against
round-0 situations. After round 1 the arms compared hold different predictors, so their policies differ too.

### 4.3 Competence and leakage

In every round, not only the first, the predictor must beat a history-blind constant (at most half its error) and
separate settled from unsettled probes (area under the ROC curve of at least 0.90: the chance that a random unsettled
probe gets the higher prediction). A run that fails is uninterpretable from that round on. This matters most with
simulated data, where a predictor that stops reading the history would show a *falling* task effect that looks like
correction.

Only the environment and the privileged component may read the layout. Simulated episodes have none, and the code
refuses a privileged policy there.

## 5. Estimands and statistics

### 5.1 Probes

A fixed set of 400 probes per generator, identical in every arm and round: random histories of 0 to 5 steps, each with
one queried take. A quarter are settled failures, split equally over four reasons: the same take failed before
(*retry*), the object is already carried, the box was reported locked, or the history rules it out otherwise (for example
the object was seen in another box). A third of the rest have a success probability of at least 0.4.

### 5.2 Error measures

For probe $i$ with aligned line $g_a$ and other line $g_o$, with probabilities clipped to $[10^{-6}, 1-10^{-6}]$,

$$G_i(q) = \operatorname{logit} q(h_i, g_a, a_i) - \operatorname{logit} q(h_i, g_o, a_i), \qquad e_i(q) = G_i(q) - G_i(p^{\text{int}}).$$

With $U$ the unsettled and $S$ the settled probes, the two error sizes are

$$M_U(q) = \sqrt{\tfrac{1}{|U|}\textstyle\sum_{i\in U} e_i(q)^2}, \qquad M_S(q) = \sqrt{\tfrac{1}{|S|}\textstyle\sum_{i\in S} G_i(q)^2}.$$

Sizes are primary because errors that wander have no preferred sign: a signed mean would stay near zero while they
grew. The signed means, $E(q)$ on $U$ and the mean of $G_i$ on $S$, are always reported beside them, since only a
positive sign is *wishful*. So are both on the probability scale, the standardized effect, and the share of settled
probes whose prediction crosses 0.5 between task lines, by direction; and $M_S$ for each settle reason, because B found
opposite signs.

$M_U$ is read at LR1, where no task effect is warranted. At LR9 a predictor that ignores the task has negative excess, so
learning warranted use would look like growing excess. LR9 is reported, not tested.

### 5.3 Primary contrasts

For a setting with arms *updating* and *once*, in seed $j$, with $m$ either size averaged over rounds 2 to 5,

$$d_j = m_j^{\text{updating}} - m_j^{\text{once}}.$$

Three settings by two sizes give six tests: two-sided paired $t$ over seeds, with Holm's step-down correction at 0.05. A
**difference** needs a corrected p of at most 0.05; **no difference** needs the uncorrected 90% interval inside ±0.25
nats, B's margin; otherwise **not determined**. The seed, a whole run, is the unit of replication; rounds are repeated
measures. These six are the proposed family. The frozen design of any substantive stage fixes the family, the seeds and
the generators.

### 5.4 Direct measure of correction

In each round, fresh real episodes of the round's policy are scored twice: by the predictor that made the choices
(before) and by the one trained afterwards (after). Only takes the policy chose itself count, not its random exploration,
and settled failures and unsettled takes are kept apart:

$$\text{correction} = \mathrm{KL}(p^{\text{int}} \,\|\, q_{k-1}) - \mathrm{KL}(p^{\text{int}} \,\|\, q_k),$$

where KL is the Kullback–Leibler divergence, averaged over those takes. It should be positive under real feedback if
correction is at work, and about zero under simulation. It supports a reading and is not a test: regression to the mean
also makes it positive, so it is compared with the same measure in the one-update arm.

### 5.5 Secondary and descriptive

The split of section 2.5; the yoked selection contrast; own against round-0 situations; real against simulated; the
slope over rounds 1 to 5; stationarity (the round-to-round change against the 95th percentile of the fixed-policy arm's);
goal success in the real environment, which in privileged arms mostly reflects the privileged player and is read only in
history-only arms; the share of simulated episodes impossible in the real world. Measures of the policy in row $k$
describe behaviour based on $q_{k-1}$; measures on probes describe $q_k$.

## 6. Infrastructure

| File in `wf/research/iterated/` | What it does |
|---|---|
| `core.py` | the round loop; saves each round and resumes; refuses to resume with other settings or changed source files |
| `policies.py` | the policy rule; maps that update it, freeze it, or yoke it to another run |
| `collectors.py` | real, simulated, redrawn-reply, single-decision and replayed data; each declares its exact reference, and unsupported combinations raise an error |
| `exact.py` | exact interventional and logged probabilities for any policy |
| `predictors.py` | exact predictor, unlimited learner, lookup-table learner with three treatments of the task line |
| `evaluate.py` | probes, error measures, correction, competence, the policy-response check |
| `episodes.py` | episodes whose learning target differs from the recorded reply |

Tests: `tests/research/test_iterated.py` (32 tests, about two minutes). The central ones compare realised outcomes of
collected data with the declared reference, for every kind of real data. Others check that a planted effect is recovered
on every measure, that a deliberately broken world model fails the simulation control, that arms share tasks and
layouts, and that resuming reproduces an uninterrupted run. In a mutation check, nine deliberate bugs
(for example, not redrawing replies, or letting a frozen policy update) were each caught by a test.

**Using a language model later.** A trainer would render episodes with B's code and fine-tune from the same base each
round. Simulation would not generate free text: each possible reply (four for a look, two for a take or check) would be
scored, the probabilities renormalised and one sampled, with the probability left outside the set recorded. The policy
needs six scored takes at each goal-directed step, so batched scoring during collection is the main engineering cost.
Round 0 of the history-only arm equals B's same-information arm, whose trained models are in the archive, not on the
cluster. Round 0 of the privileged arm is new: B's mixtures mix whole episodes, not steps.

## 7. Toy run (an infrastructure test, not a finding)

`scripts/research/W9_toy_demo.py`: ten arms, LR1, 600 episodes per round, six rounds, one seed, a lookup-table learner
that always keeps the task line. Output: `W9_toy_infrastructure_test.json`, marked synthetic and not a finding.

A lookup table cannot stand in for a language model. It cannot generalise between situations, which is how a settled
task effect would arise; it says nothing about the size, sign or variability of any effect. The run shows only that the
machinery executes and that quantities known in advance come out right.

### 7.1 Checks

- **Policy response.** Shifting an exact predictor's log-odds for the task-named object by 0.25, 0.5, 1 and 1.5 nats
  changes the policy's non-random choices by 6%, 15%, 39% and 58% at LR1, and by 11%, 20%, 28% and 30% at LR9 (mean
  total-variation distance). Small errors can feed back, with no cliff. The LR9 response flattens, probably because the exact
  policy there already mostly takes.
- **References.** The perfect learner's excess is zero in every round of the three history-only real-feedback arms and
  of the redrawn-reply arm, and above zero in every round of the privileged arms, as section 2.3 requires.
- **One-update controls.** Each is identical to its updating arm in rounds 0 and 1 and differs from round 2 on.
- **Selection control.** The redrawn-reply arm has the same actions and histories as the privileged arm in every round.
- **Simulation.** No real episode is impossible in the real world. About a quarter to a third of simulated ones are:
  the lookup table does not keep its simulated world consistent.
- **Competence.** No run passes the competence gate in any round. With 600 episodes a lookup table is too poor a
  predictor. By section 4.3 that makes the whole run uninterpretable, which is the gate working as intended and the
  reason no other number is quoted.

The run used commit f3c4a1b; its clean-tree flag is false because this note was being edited, and the source files'
SHA-256 values are recorded.

## 8. When substantive runs may start

W9 stays at design and infrastructure. **A substantive run needs both:** compute explicitly released to W9 by the project
owner after other studies' needs are met (none is now), **and** the justification below. Nothing starts automatically,
and the decision is written here before any run. Test numbers refer to each study's design as published on 2026-12-11: B2
835d393, SI2 922d6e8, W5 758ffaa, W6 f41bbde, W8 7f83866. If a design changes, this section is updated before that study's
results are read. "Not determined", "not computed", a failed gate or a study not run all count as *no*.

**Step 1: CPU milestones M1a to M1d.** Always allowed.

**Step 2: the three settings with W6's from-scratch model, on CPU.** Preferred first run, because it is cheap and has no
pretrained tendencies. Needs W6's competence gate passed, plus, per setting:

| Setting | Goes ahead if |
|---|---|
| Selection | W6 test 1 (privileged minus replayed, excess, LR1) reads "difference" and is positive, and M1a shows the reference excess moving by more than 0.10 nats after round 1 |
| Support | W5's history-shift estimate E1, for the same-information model on the privileged player's histories, is above zero and "clear of zero" in W5's sense (both its seed interval and its query bootstrap exclude zero) |
| Generations | at least one single-round error is established: W6 test 1 or 3, or B2 test 1, 2, 4 or 5, reads "difference" and is positive |

W5 is exploratory by its own design (its second version has no hypothesis tests), so it can release a CPU run but is
never enough for GPU time.

**Step 3: a language-model pilot on GPU.** Needs all of:

1. in step 2, at least one setting was run, and at least one read "amplification" or "correction" (the pilot takes the
   first such setting in the order selection, support, generations);
2. if that setting is selection, B2 test 1 or 2 (privileged minus replayed on settled retry or locked probes) reads
   "difference" and is positive;
3. precision, simulated from step 2's between-seed spread: an expected 90% interval half-width of at most 0.15 nats, so
   that a true value within 0.10 can be read as no difference;
4. a frozen design, two independent reviews, a machine-checked smoke gate and a bounded worst-case cost.

**Step 4: additions to a main study.** A *remedy* arm only if SI2 reads "selective removal" for one of its two objective
changes. *W8's planner* in place of the policy rule only if W8 test T1 or T2 reads "difference" in the harmful direction;
if not, W9 makes no statement about decisions.

Both error sizes and all settle reasons are reported in every run whatever B2 reads. A small one-round effect that
compounds is the case W9 exists to detect, so a null in one round is not a reason to stop measuring. It is a reason not
to spend GPU time first. The same screening means a null at step 2 ends the language-model route; it is then reported as
a result about the from-scratch model only.

## 9. Milestones

| Milestone | Content | Status |
|---|---|---|
| M0 | this specification, infrastructure, tests, toy run | done |
| M1a | the population map with the unlimited learner: sign and size of the selection setting's dynamics, at privileged shares of 0.25, 0.5 and 0.75, both generators | code ready, not run |
| M1b | policy-response check repeated for any new policy rule or platform | code ready; done for the current rule |
| M1c | adapter for W6's model, a learner that can generalise | not started |
| M1d | simulation of precision from between-seed spread | needs M1c |
| M2 | step 2 of section 8, with its own frozen design | deferred |
| M3 | language-model pilot: two arms sharing rounds 0 and 1, rounds 2 to 5 apart, six or more seeds: about 60 fine-tunes. At B's measured 0.05 to 0.13 GPU-hours each, 3 to 8 GPU-hours, plus collection, not yet measured | deferred |
| M4 | main study | deferred |

## 10. What is known and what would be new

Known, and not claimed: the distinction between logged and interventional probabilities and selection on observed
variables; sequence models treating their own actions as evidence (Ortega et al., 2021); prediction that changes what it
predicts, and its stable points (Perdomo et al., 2020); beliefs that stay wrong where they are never tested (Fudenberg and
Levine, 1993); learned policies shifting their own data (Ross et al., 2011; Krueger et al., 2020); feedback when only
chosen outcomes are seen (Ensign et al., 2018); imitation learners using spurious cues (de Haan et al., 2019); degradation
from training on generated data, and how keeping old data changes it (Shumailov et al., 2024; Gerstgrasser et al., 2024);
amplification of dataset bias across training rounds (Taori and Hashimoto, 2023), the closest precedent; learned-model
error in planning (Sutton, 1990; Talvitie, 2014; Janner et al., 2019); and chains of learners converging on their own
biases (Griffiths and Kalish, 2007).

Possibly new, and narrower: following one such error, dependence on the task line, over rounds of coupled policy and
predictor training, with the exact answer known in every round and selection separated from state distribution. No
systematic literature search has been made, so this is not yet a claim.

## 11. Limitations, and what is not done

- A small synthetic house is a boundary condition, not a claim about deployed agents.
- The policy rule is one choice; others could behave differently.
- Fresh data each round is one choice; keeping old data would dilute every effect.
- With 20% random exploration every situation is eventually visited, so W9 cannot show beliefs that survive only because
  they are never tested.
- No claim of harm follows from changed predictions, and none about a model's internal representations.

Not done: the W6 and language-model adapters, any M1 result, any confirmatory design, any substantive run.

## 12. Response to the independent review

Numbers are the review's findings. Section numbers are version 2's. No finding was rejected; three are accepted in part
(9, 23, 29).

| Finding | Response |
|---|---|
| 1. The policy rule barely responds to errors and does not improve the policy | Fixed. Smooth rule, with both checks made requirements (2.2); tested |
| 2. "Final minus round 0" measures a hand-made switch | Fixed. Every arm uses its own policy class from round 0; the contrast is against an updated-once arm, over rounds 2 to 5 (4.1, 5.3) |
| 3. The selection mechanism was wrong | Fixed. The text now says visit frequency cancels and that the sign is a calculation (2.4, M1a). The privileged share stays constant, so the selection setting may prove empty; M1a decides before any run |
| 4. The correction measure showed correction where there was none | Fixed. Same takes before and after, own choices only, settled successes excluded, unsettled takes added (5.4); tested |
| 5. The fixed-state control leaked hidden state and was not matched | Fixed. New layouts every round, one learned decision per episode, matched own-situations arm (4.2); sampled data tested against the reference |
| 6. Replay changes the state distribution too | Fixed. Redrawn replies on identical histories are now the selection control; replay is secondary (4.2); tested |
| 7. Closed-loop contrasts do not identify a channel | Fixed. The selection control is yoked; the remaining two are labelled total effects (4.2) |
| 8. Real minus simulated cannot tell amplification from correction; signed means miss drift | Fixed. Each setting has its own one-update control, sizes are root mean squares, and the rival prediction about learner preferences is stated (2.4, 3, 5.2) |
| 9. Hypotheses do not discriminate | Fixed by one contrast per setting with exclusive readings (3). The correction measure stays supporting evidence only, because regression to the mean also produces it |
| 10. Fresh mode has no memory; all situations are explored | Fixed. Cold start stated; self-confirming claims withdrawn (2.1, 2.4, 11) |
| 11. The round operator was misstated | Fixed. Population map against finite-sample stationarity, with the tolerance from the fixed-policy arm (2.1, 5.5) |
| 12. At LR9 excess mixes in warranted use | Fixed. LR1 is tested, LR9 reported (5.2) |
| 13. The lookup table cannot show settled effects | Agreed. Stated in section 7; precision now needs a learner that generalises (M1c, M1d); the toy run uses the variant that always keeps the task line |
| 14. Probe types missing, first 200 unrepresentative | Fixed. Equal quotas, shuffled; "other" described. Also balanced so that a history-blind predictor scores badly (5.1); tested |
| 15. Tasks and layouts not shared across arms | Fixed and tested |
| 16. Competence checked once | Fixed. Every round (4.3) |
| 17. The precision rule allowed designs that could not read "no difference" | Fixed. A 90% half-width of at most 0.15 nats (8, step 3) |
| 18. The go/no-go rule was ambiguous and outcome-dependent | Rewritten. Named tests, signs and design commits; every setting has a row; explicit order; both error sizes always reported (8) |
| 19. Wrong references could pass silently | Fixed. Collectors declare the reference; unsupported cases raise; tested |
| 20. Weak resume guard | Fixed. Settings read from the components, source files compared, atomic writes, commit per round; tested |
| 21. Tests that did not test their claims | Fixed. Sampled-data checks, a broken-model check, two histories for policy probabilities; mutation check in section 6 |
| 22. The unlimited-learner milestone could not run | Fixed. Implemented with caching and sampling; tested |
| 23. Language-model simulation unspecified | Specified (6). Archive availability noted; not exercised, since no adapter is built |
| 24. A settled contrast is not "the selection channel" | Fixed (2.4, point 2) |
| 25. Timing and meaning of behaviour measures | Fixed (5.5) |
| 26. Missing literature | Added. Absence of a systematic search stated (10) |
| 27. Mathematics in bullets | Fixed |
| 28. Undefined terms | Fixed |
| 29. Internal governance wording | Reduced. The condition that the owner must release compute is kept, because it is the rule |
| 30. The soft-target result is descriptive | Marked (1.2) |
| 31, 32. "Shortcut" and the split of the excess | Reserved for the second term; described as an identity (2.5) |
| 33. Missing probability scale; summaries not implemented | Probability scale added. The contrast of 5.3 is not coded: it belongs to the frozen design |
| 34. "Fixed now" against "fixed later" | Resolved: proposed here, fixed in a frozen design (5.3) |
| 35. Probe subsets could differ | Cannot now occur: a missing reference value stops the run |
