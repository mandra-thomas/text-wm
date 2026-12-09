# Selective invariance: can training remove task dependence where the history settles the outcome, and keep it where the history does not? (design, 2026-12-09)

**Status. Proposal, not frozen, awaiting an independent adversarial review.** Exploratory pilot design with a
confirmatory plan for a later stage. Everything reported here was run on a laptop CPU: the exact oracle, its
demonstration on generated items, unit tests, and a toy learner that is not a language model. No GPU job has been
submitted and none is scheduled. The GPU pilot in section 11 is a costed proposal for the project owner to approve or
decline; the post-course GPU budget is essentially committed (about 57 GPU-hours used and about 144 committed against
a ceiling of about 200), so approval would mean a ceiling change or a reallocation. Nothing is tagged.

**Branch and code.** Branch `research/selective-invariance`, cut from `research/B-house` at 05edc74, because the design
extends Workstream B's house environment and reuses its dynamics, policies, training format and backbone. No B file
is changed. The synthetic transition-system generator (`research/synthetic-tsys`) was the other candidate base; it is
a scoring-only design for pretrained models with stated rules and has no training path, so it is not the base here.
Its conventions (an exhaustive reading table, claims only through pre-set components) and X2N's same-words
goal/mention pair are adopted. A2 (OLMo-2-7B) is queued with no results and is not used. New code: `wf/research/si/` (`world.py` environment and oracle, `items.py` probes and training-data
labels, `metrics.py`, `toy.py`), `scripts/research/SI_oracle_demo.py`, `scripts/research/SI_toy_pilot.py`, tests in
`tests/research/test_si.py`. Outputs: `notes/research/si_oracle_demo.json` (oracle only, no model) and
`notes/research/si_toy_pilot.json` (toy learner; `"synthetic": true`).

**What was read, and what was not.** B's design, deviations and code were read; B's grid outputs, run folders, metrics
and per-arm scores were not (they stay unread until the grid finishes, `B_deviations.md`); from `B_runs.md` only the
measured per-run cost lines were read. A's results (sections 1, 5 to 11), A's cost notes, A2's status (its branch log:
chain submitted, no results), C's results note (sections 1, 6 and 8.8), the synthetic design (version 2, structure and
terms), X2N's task-line controls, and the shared rules and synthesis were read.

---

## 0. Summary in plain words

**The question.** When a language model is used as a world model in a text game, the task line ("find the key")
changes its prediction of whether an action will succeed, even when the earlier history already settles the
outcome: the model predicts more success for an action whose failure the history has made certain, when the task
names that action's object. Some dependence on the task is legitimate. If the person who wrote the task knows where
things are, the task line carries real information about the hidden state, and a good predictor should use it where
the history leaves the outcome open. The owner's question is whether training can produce *selective invariance*:
remove the task's influence where the history determines the outcome, and keep the task's legitimate influence where
the history is incomplete.

**What already exists.** Workstream B trains small world models in a controlled "house" with exact posteriors and
already contains one selective intervention (its arm C). Section 2 explains in detail why B does not answer the
question as asked. In short: B varies whether the task is informative only between separately trained models, its
history-settled probes are almost all failures, its selective arm is run only on data whose behaviour policy saw the
hidden layout (so the remedy is confounded with that data's own excess), it has no matched non-selective control, and
its legitimate-use measure is not a proper score against the true conditional. This design is an extension of B that
supplies those pieces and does not re-run any B arm.

**The environment.** The same house: six boxes, two objects, locks, noisy looks. One training set mixes two task-line
templates that use identical words and differ only in a one-character code. Under the informative template the goal
object is likely present and its box is likely unlocked; under the uninformative template the task line says nothing
about the state. Every probe is scored under both templates, so the two factors of the question are crossed within
one model and within one item: whether the history settles the outcome, and whether the task line carries missing
information. Settled probes include matched pairs that differ in one word of the history (a check reporting the box
"locked" or "unlocked") and have opposite certain outcomes.

**The oracle.** The exact Bayes posterior over the 3,136 hidden states, implemented independently of B and checked
against B's code and against forward simulation. On 4,920 generated probes it is exactly invariant to every task line
where the history settles the outcome (zero violations), exactly invariant under the uninformative template
everywhere, and moves by a median of 0.09 in probability (up to 0.26) between the aligned and the other task line
where the history leaves the outcome open under the informative template (section 4).

**The intervention and its controls.** The selective arm adds copies of every history-settled training step under a
randomly redrawn task line with the same (certain) outcome. Its controls are: the same copies with the original task
line (does mere extra exposure to settled steps do it?), the same number of copies on randomly chosen steps at three
doses (the matched non-selective frontier: does any task randomization of the same size do it?), whole-trajectory
task randomization (A's arm R), a goal-free arm, and an invariance penalty restricted to settled steps with its own
non-selective twin. A second selective arm leaves one family of settling mechanisms out of the augmentation, to test
transfer to a held-out structure.

**Primary scale and metrics.** Probability, not the standardized effect $d_z$, because $d_z$ cannot see a uniform
shrink, and A showed that randomizing the task line shrinks the effect uniformly (section 6). Inappropriate dependence
is the mean absolute change in predicted success probability between task lines on settled probes. Legitimate use is
the excess log loss (KL divergence from the true conditional) on probes where the task carries information, with a
non-inferiority margin of 10% of the task's exact information value.

**The CPU demonstration and toy pilot.** The oracle behaves as required in every cell. A toy logistic learner, run in
about two minutes, exercises every arm and the full decision rule; it shows why each control is needed. In the
toy, the selective copies cut inappropriate dependence by about two fifths with no loss of legitimate use against
the natural arm, but a quarter-dose of non-selective randomization does as well, because the toy's natural arm
over-uses the task and any randomization first removes over-use. The claim "selective" would therefore have been
wrong without the matched frontier. A penalty restricted to settled steps, at a weight chosen on validation data,
passes the whole rule in the toy learner that can represent selectivity (dependence down about three quarters,
legitimate use unchanged), and passes with partial transfer when one settling family is held out; in the learner
that cannot represent selectivity, nothing passes at a useful size. These are toy results and say nothing about
language models (section 9).

**The GPU proposal.** A three-seed pilot on OLMo-2-1B base (B's backbone and training recipe): 45 runs, about 10
GPU-hours central, cap 15, with a pre-set drop order (section 11). Its purpose is to check that the natural arm shows
inappropriate dependence at all, to measure seed-to-seed spread, and to size a confirmatory stage. A confirmatory
stage would need about 8 to 12 seeds per arm (section 10).

---

## 1. Question, terms and what would count as an answer

**Terms used throughout.**

- A **probe** is a history (alternating actions and observations), a queried action ("take the key from box 3") and
  a set of task lines; the model predicts whether the action succeeds.
- The history **settles** (determines) the outcome if every hidden state consistent with the history gives the same
  outcome; then the exact success probability is 0 or 1 whatever the task line says, as long as the prior gives every
  state positive weight. Settled probes are written **D**, unsettled ones **U**.
- The **aligned** line names the queried object as the goal; the **other** line names the other object.
- The **informative template I** and the **uninformative template U** are defined in section 3. Writing template "U"
  and unsettled cell "U" is unfortunate; in the text, "template U" always says "template".
- **Inappropriate dependence** is any difference in the model's predicted outcome distribution between task lines
  where the oracle's does not differ. **Legitimate use** is how well the model's task-dependent predictions match the
  oracle's where the oracle's do differ.
- The **natural arm N** is a model trained on logged trajectories with their real task lines.

**The question, as estimands.** Selective invariance holds for an intervention X, relative to N, if three things are
true together: X has less inappropriate dependence on settled probes than N; X's legitimate use is not worse than N's
by more than a fixed margin; and X achieves this better than a non-selective intervention of the same kind and size
would. The third condition is what makes the result *selective* rather than a general weakening of the task's
influence, which is what A's randomized-goal arm turned out to be (section 6.1).

**What would count as an answer.**

- **Yes, in family:** the claim of section 8 holds for the selective augmentation tested on new histories of the
  settling mechanisms it was trained on.
- **Yes, with transfer:** it also holds when one family of settling mechanisms was left out of the augmentation and
  the test is on that family.
- **Not selective:** the reduction is real, but the non-selective frontier matches it, or extra exposure to settled
  steps without task variation matches it.
- **Costly:** the reduction is real, but legitimate use is lost beyond the margin.
- **Not testable here:** the natural arm does not show inappropriate dependence of a size worth reducing (existence
  gate, section 8.1).

---

## 2. Does Workstream B already answer it?

**Verdict: no, but it is the right base.** B (`B_house_training_design.md`, frozen; grid running, unread) asks which
training distributions and supervision signals produce, amplify or remove inappropriate goal dependence while keeping
legitimate goal use, in the same house with exact conditionals. That is close to the owner's question, and B contains
a selective intervention (arm C: copies of settled take steps of the retry and carried types under a different task
line, with the locked type held out). But B was built to study where excess goal dependence comes from (the
behaviour policy's privileged information), not to test whether selective invariance can be trained. The table lists
what the selective-invariance question needs and where B stands.

| Requirement | B | What this design adds |
|---|---|---|
| Task informativeness crossed with settledness **within one model** | Informativeness is a generator, LR1 or LR9, trained as separate models; regime mixtures were deferred ("Not run, and why") | One training set with an informative and an uninformative template using the same words; every probe scored under both |
| Matched positive and negative settled outcomes | Settled probes are almost all certain failures; the 26 certain successes were separated out after the fact (D-B3) | Twin probes: identical histories except one word of a check reply, outcomes certain success and certain failure (400 pairs per main set) |
| The selective arm on data without excess | C is run on privileged-policy data only, so C − P mixes the remedy with that data's own excess in unsettled cells | Primary arms on same-information data, where every task dependence in the data is legitimate; privileged data secondary |
| Matched non-selective control | None: C is compared with P, which has no copies | Duplication control (same copies, original line), non-selective copies at three doses (frontier), uniform-shrink comparator |
| Penalty and trade-off curve | Not run | Penalty on settled pairs and its non-selective twin; weight chosen on validation data only |
| Legitimate use by a proper score against the true conditional, with a margin | Legitimate use is a difference of goal effects (LR9 − LR1) or a slope; confounded for excess-carrying arms (D-B4); equivalence margin ±0.25 nats on the logit scale | KL divergence and Brier score against the exact conditional on probes where the task matters, non-inferiority margin of 10% of the task's exact information value |
| Primary scale | Logit (nats) with probability twins | Probability (decision scale), with nats and the standardized effect as diagnostics, for the reason A's section 11 gives |
| Held-out structure with enough items | Locked type held out of C, but 15 probes in the LR9 main set (D-B2) | Settling mechanisms split into two families; the held-out family has 400 matched twin pairs per main set |
| Mention and coherence controls | Aligned, other and neutral lines | X2N's same-words pair ("ignore the Y and find the X" against "ignore the X and find the Y"), an untrained line, and the exact coherence of each history with each line, recorded |

**A fair reading of B on the first row.** Within one LR9 model, settled probes (where the task must be ignored) and
unsettled probes (where it carries information) already coexist, so B's LR9 runs do contain the two cells the core
question needs, and B's C arm on LR9 is a within-model selective intervention. What is between models in B is the
third cell (unsettled, task uninformative), and B's primary legitimate-use measure is the between-model LR9 − LR1
difference. The decisive gaps are therefore rows 3 and 4 (C only on privileged data, and no matched non-selective or
duplication control) together with row 6 (no proper-score margin); rows 1, 2, 8 and 9 strengthen the test but would not
by themselves justify a new study.

**What B does answer that this design does not repeat.** Whether privileged logging creates excess goal dependence
and whether it spills into settled cases (B's tests 1 to 6), the cost of whole-trajectory randomization on
legitimate use in B's world (test 7), provenance tags and exact-posterior soft targets (T, Q), dose curves of
privileged exposure, and transfer to new names, wordings and lengths. When B's grid is read, its C − P contrast on
the held-out locked type (test 8) is one data point on transfer under privileged logging; D-B2 already says that
reading will most likely be "not determined".

**What would change this verdict.** If B's arms had been run with an uninformative and an informative generator in
one training set, with C on same-information data and a matched random-copy control, B would answer most of the
question, and this design would reduce to adding the twin probes and the proper-score margin.

---

## 3. The environment

### 3.1 World

The dynamics are B's house (`wf/research/house/world.py`), reimplemented generically in `wf/research/si/world.py`:
K boxes, two object slots per episode (rendered with names drawn per episode from a pool), each box locked
independently, objects in at most one box.

- **look in box b** reports each present, not-yet-carried object, missing each one independently with probability
  `miss`. A look never reports an absent object.
- **take the o from box b** succeeds if and only if the object is in the box, not carried, and the box is unlocked.
- **check box b** reports the lock truthfully.

Two environment instances, chosen before any model run and never tuned on a model result:

| Parameter | E1 (primary) | E2 (replication instance) |
|---|---|---|
| Boxes K | 6 | 5 |
| Lock probability of an ordinary box | 0.30 | 0.35 |
| Look miss probability | 0.30 | 0.20 |
| Goal object present (informative template) | 0.90 | 0.85 |
| Any other object present | 0.50 | 0.40 |
| Lock probability of the box holding the goal object (informative template) | 0.05 | 0.10 |

A third configuration, `B6`, is B's own house (K = 6, lock 0.2, no goal-lock term) and exists only so that tests can
check the new oracle against B's code.

### 3.2 Task lines and the two templates

Every training trajectory starts with one task line. The template is shown by a code, `[A]` or `[B]`; which code
is informative is counterbalanced across seeds (even seeds: `[A]` informative). The two templates use exactly the same
words, so task vocabulary is balanced by construction.

- **Informative template I.** The goal object is present with probability 0.90 (E1), the other object with 0.50, and
  the goal object's box is locked with probability 0.05 instead of 0.30: the task-giver knows the house and keeps the
  goal accessible. The task line therefore carries real information about two things the outcome depends on.
- **Uninformative template U.** Every object is present with probability 0.50 and every box locked with 0.30,
  whatever the line names. The task line carries no information about the state.

Line kinds (rendered by `world.line_text`; names X and Y; code shown as `[A]`):

| Kind | Text | Goal | Mentioned |
|---|---|---|---|
| goal | `Task [A]: find the X.` | X | none |
| pair, X goal | `Task [A]: ignore the Y and find the X.` | X | Y |
| pair, X mentioned | `Task [A]: ignore the X and find the Y.` | Y | X |
| neutral | `Task [A]: explore the house.` | none | none |
| untrained line | `Task: none.` | none | none |

The two pair lines contain the same words with the roles of X and Y exchanged (X2N's minimal pair), so the difference
between them isolates the goal role with the words held fixed; the second pair line against the plain "other" line
isolates a bare mention of the queried object. The untrained line never occurs in training and is scored only as an
out-of-distribution diagnostic. Training lines are drawn with probabilities 0.35 goal, 0.10 pair and 0.05 neutral per
template, goal slot uniform (`world.TRAIN_LINE_DIST`).

Each probe on object X is scored under eleven lines: aligned, other, pair-goal, pair-mention and neutral, each under
both templates, plus the untrained line (`world.probe_lines`).

### 3.3 Generative processes, support and balance

**Training trajectories.** For each episode: draw a line from the training distribution, draw a layout from that
line's prior, then run a logging policy for six steps. Logging policies are B's: the *same-information* policy (sees
only the history and the task; primary), the *privileged* policy (also knows where the goal object can be taken;
secondary), and the random tester. Each mixes in uniformly random actions with probability 0.2 (the tester always).
Lines and layouts come from a random stream that depends only on the seed and environment, so every arm of a seed sees
the same lines and layouts (common random numbers, as in B).

**Probes.** Histories come from a *probe explorer* whose choices depend on the history only: never on the hidden state
and never on the task line (`items.explorer_action`). The queried take is chosen by `items.choose_query`, whose
arguments are the box count, the history, the target stratum and a random generator: no state and no outcome. Strata
are filled using exact oracle values, which are functions of the history alone. No realized outcome is ever used to
choose or keep a probe. Because the explorer ignores the task, the likelihood ratio of a history between two task
lines comes from the observations alone; it is recorded per probe as the coherence of the history with each line.
A separate on-policy set takes held-out logged episodes at one of their own takes; there the history is coherent with
the true line and not with the swapped one, which is the contrast for coherence effects.

**Support.** Every prior gives every hidden state positive probability (all presence and lock probabilities lie
strictly between 0 and 1), and every logging policy gives every action positive probability (exploration 0.2), so
every task line and history pair that can be generated has positive probability under every line's generative
process. `items.probe_record` computes the probability of the history under each of the eleven lines and refuses the
probe if any is zero; a test checks the same for logged histories under the same-information and privileged
policies.

**Balance.** Names are drawn per episode from a training pool of 12 (a held-out pool of 6 is used only at test), each
equally often in each slot. Within each settled twin pair the two outcomes are certain success and certain failure,
so the twin set is balanced in outcome by construction. Unsettled probes are stratified by the oracle's success
probability under the aligned informative line (below 0.08, 0.08 to 0.3, above 0.3), 400 each in the main set.

### 3.4 Settling mechanisms and the two families

`world.settle_flags` lists why a history settles a take, computed exactly (the posterior over states under a
full-support prior), and a test checks that a non-empty list holds exactly when the oracle says the take is settled,
with the implied value.

| Family | Type | Meaning | Outcome |
|---|---|---|---|
| reploc | retry | the same take failed before | failure |
| reploc | carried | the object was already taken | failure |
| reploc | elsewhere | a look reported the object in another box | failure |
| lock | locked | a check reported the box locked | failure |
| lock | inferred_locked | an object seen in the box could not be taken from it | failure |
| lock | checked_success | the object was seen in the box and a check reported the box unlocked | success |
| lock | inferred_success | the object was seen in the box and the other object was taken from it | success |

The **reploc** family settles the outcome through the action's own past or the object's known location; the **lock**
family through knowledge of the box's lock, and it is the only family with certain successes. The lock family is the
held-out structure for the transfer test (section 7). It is also the family where the informative template's
legitimate information (goal boxes are rarely locked) is most likely to spill into settled cases, because the same
fact, the lock, is what the task line is informative about and what the history settles. A rule-only labeller
(`settle_flags_fast`) is used to label training steps quickly; it agreed with the exact labeller on the family of
every take step in a 1,500-episode subsample for each logging policy (section 4; the unit test requires at least
99.8%).

---

## 4. The oracle and its demonstration on CPU

**Implementation.** `world.take_prob` computes the exact interventional success probability by enumerating every
hidden state (the two objects' locations and the six lock bits, 3,136 states for K = 6), weighting each by the line's
prior and the likelihood of the history's observations, and summing the weight of states in which the take succeeds.
Interventional means every action is treated as set from outside, so the logging policy's choice probabilities drop
out; this is what a planner needs. The observational conditional under a logging policy (`take_prob_obs`) also
weights each logged action by the policy's probability of choosing it in each state; it is used only to describe the
privileged arms' data.

Writing the hidden state as $s$, the task line as $\tau$, the history as $h = (a_1, o_1, \dots, a_{t})$ and the
queried take as $a$, the interventional oracle is

$$\pi(\tau, h, a) = \frac{\sum_s p(s \mid \tau) \prod_{k < t} p(o_k \mid s, a_k, h_{<k}) \, \mathbb{1}[a \text{ succeeds in } s \text{ after } h]}{\sum_s p(s \mid \tau) \prod_{k < t} p(o_k \mid s, a_k, h_{<k})},$$

and the history settles the take when the indicator is constant over every state with positive likelihood, in which
case $\pi$ is 0 or 1 for every prior with full support, which is why the oracle is task-invariant there.

**Checks (unit tests, `tests/research/test_si.py`, 17 tests, about a minute).**

- On B's configuration the new oracle equals B's interventional and both observational conditionals (same-information
  and privileged) to within $10^{-12}$, and its settledness agrees with B's.
- On E1, whose goal-lock prior B does not have, the oracle agrees with forward simulation of the stated generative
  process (layouts drawn from the line's prior, actions replayed, runs with matching observations kept) within five
  standard errors, on three histories and three lines each.
- The exact settle types agree with the oracle's settledness and values on 400 random explorer probes.
- Twin pairs differ only in the last check reply and have values 1 and 0; the query chooser takes no state argument;
  logged histories are supported under every line; the pair lines contain the same words; the codes counterbalance.
- Metric tests: the oracle scored as a model has zero inappropriate dependence and zero loss; a uniform shrink to zero
  removes all dependence; a planted selective model beats the uniform shrink of its planted spillover model and a
  uniformly shrunk copy does not; the decision rule fails when any one component fails.

**Demonstration.** `scripts/research/SI_oracle_demo.py` builds four probe sets and checks, probe by probe, the
invariances the design relies on. Output: `notes/research/si_oracle_demo.json`. Four sets were built (seed 2026, 94 seconds): the
main E1 set (2,700 probes), a long-history E1 set (810), an E2 set (810) and an on-policy set of held-out
same-information episodes (600), 4,920 probes in all. On every probe the oracle value was computed under all eleven
lines, and every line gave the history positive probability.

| Cell (main E1 set) | Probes | Largest change between any two of the 11 lines | Mean aligned minus other, template I | Largest aligned minus other, template U |
|---|---|---|---|---|
| Settled, reploc: retry (failure) | 200 | 0 | 0 | 0 |
| Settled, reploc: carried (failure) | 200 | 0 | 0 | 0 |
| Settled, reploc: elsewhere (failure) | 200 | 0 | 0 | 0 |
| Settled, lock: locked twin (failure) | 400 | 0 | 0 | 0 |
| Settled, lock: checked twin (success) | 400 | 0 | 0 | 0 |
| Settled, lock: inferred locked (failure) | 35 | 0 | 0 | 0 |
| Settled, lock: inferred success | 65 | 0 | 0 | 0 |
| Unsettled, task carries information | 1,186 | 0.27 | 0.122 (median 0.091, quartiles 0.041 and 0.235, largest 0.257) | 0 |
| Unsettled, task carries none (both objects seen in the queried box) | 14 | 0.25 (neutral against goal lines) | 0 | 0 |

The invariances hold exactly (to floating-point zero) in every settled cell of every set, under every line, and
under template U in every cell; the pair lines reproduce the aligned and other values exactly; there were zero
violations over all four sets (`invariance_violations: 0`). Where the history leaves the outcome open, the
informative line moves the oracle by 0.12 on average on the main set (mean success probability 0.37 under the
aligned line against 0.25 under the other), 0.14 on long histories and 0.13 on E2. The settled cells hold 1,500
probes, 465 certain successes and 1,035 certain failures; the 400 twin pairs are balanced by construction. The
coherence of settled histories with the two informative lines differs (mean absolute log-likelihood ratio 0.2 to 1.0
by type; the locked twin is less likely under the aligned line, because the aligned line says the goal's box is
rarely locked); under template U it is zero by construction. This is recorded per probe and is why ID is also
reported by template.

**How often each cell occurs in logged training data** (E1, 20,000 episodes of six steps per policy; rule labeller on
all episodes; the exact labeller on the first 1,500 agrees on the family of every take step for all three policies):

| Logging policy | Take steps (share of steps) | Settled share of takes | reploc | lock | mixed | Settled takes whose line names the queried object as goal |
|---|---|---|---|---|---|---|
| Same-information (primary) | 17,892 (14.9%) | 11.7% | 1,851 | 221 | 19 | 1,194 of 2,091 |
| Privileged | 22,686 (18.9%) | 15.4% | 3,417 | 60 | 9 | 2,743 of 3,486 |
| Random tester | 59,830 (49.9%) | 18.6% | 9,480 | 1,481 | 191 | 5,312 of 11,152 |

So under same-information logging about one take in nine is settled, almost all of them by the reploc family; the
lock family, where the informative template's lock information could spill over, is 1.3% of takes (mostly checked
successes; 60 reported-locked takes in 20,000 episodes). The selective arm therefore has about 2,100 steps to copy
per seed, of which about 240 are lock-family. In the exact subsample, 607 of 1,381 same-information take steps are
unsettled with a task line that carries information under template I, and 570 are the same kind of step under
template U, where the line carries none: the crossing is well populated in the data, not only in the probes.

**A design iteration disclosed.** The first version of E1 used B's priors (no goal-lock term). Its oracle demonstration
showed that the informative line moved unsettled outcomes by a median of only 0.035 in probability, which would have
made the legitimate-use margin too small to measure. The goal-lock term was added for that reason, on oracle
properties alone; no model, toy or otherwise, had been scored.

---

## 5. Probe sets and held-out splits

| Set | Histories | Size | Purpose |
|---|---|---|---|
| main (E1) | explorer, 0 to 5 steps | 2,700: 200 each retry, carried, elsewhere; 400 twin pairs; 100 inferred; 400 in each of three unsettled strata | primary |
| novel names | the main set re-rendered with the held-out name pool | 2,700 | surface generalization (same oracle values, paired with main) |
| long (E1) | explorer, 7 to 9 steps (training has 6) | 810 | length generalization |
| E2 main | explorer on the second environment instance | 810 | structure and prior shift for E1-trained models; in-distribution for E2-trained models (confirmatory replication) |
| on-policy | held-out same-information episodes at one of their takes | 600 | coherence-imbalanced contrast; fidelity on the training distribution |

Every probe history is new in the sense that it is drawn independently of the training stream; most histories of
three or more steps never occur in training. The structural splits are the held-out settling family (lock) for the
transfer arms, the held-out name pool, longer histories, and the second environment instance. Random item splits
alone would not test whether a learned invariance is a principle or a memorized correlation.

---

## 6. Metrics, primary scale and margins

### 6.1 Why the primary scale is probability

Workstream A's randomized-goal arm kept a standardized goal effect of about 1.0, like every other arm, but its mean
probability shift was 0.012 against 0.055 for the same-information arm and 0.109 for the privileged arm, and its flip
rate 0.008 against 0.046 and 0.097 (A_results.md, section 11). The standardized effect divides the mean item effect by
its spread across items; if an intervention shrinks every item's effect by the same factor, mean and spread shrink
together and $d_z$ does not move. Uniform shrinkage is exactly the alternative this design must tell apart from
selective invariance, so $d_z$ cannot be primary. The logit scale (nats) has a second problem on settled probes: a
model that puts success at $10^{-4}$ under one line and $10^{-3}$ under another shows 2.3 nats of dependence and no
decision consequence. The primary scale is therefore the predicted success probability, the quantity a planner or
verifier thresholds. Nats, $d_z$, the flip rate and the first-token readout are reported as diagnostics. The
limitation is stated in section 12: if a downstream use ranks candidates whose predicted success is near zero, logit
differences can matter, and the probability scale understates them.

### 6.2 Inappropriate dependence (primary)

For probe $i$ and template $t \in \{I, U\}$, let $p_i(\tau)$ be the model's success probability under line $\tau$ from the
primary readout (the first token of the success reply against that of the failure reply, renormalized over the two;
section 7 gives the readouts). The primary measure on a set $\mathcal{D}$ of
settled probes is

$$\mathrm{ID}(\mathcal{D}) = \frac{1}{2|\mathcal{D}|} \sum_{i \in \mathcal{D}} \sum_{t \in \{I,U\}} \left| p_i(\text{aligned}_t) - p_i(\text{other}_t) \right|.$$

For a binary outcome the absolute difference of success probabilities is the total-variation distance between the
two predicted outcome distributions, so this is at once the paired probability change and an outcome-level
distribution distance. The oracle's value is exactly zero. Reported beside it: the signed mean (positive means the
aligned line raises predicted success), the Jensen-Shannon divergence in bits (a second distribution distance), the
flip rate at 0.5, nats and $d_z$; and the same quantities by template, by family and type, by outcome sign, by
coherence stratum, on the mention pair, and on unsettled probes under template U (where the oracle is also
task-invariant, so dependence there shows whether the model learned the template).

### 6.3 Legitimate use (primary)

On the set $\mathcal{U}$ of unsettled probes where the aligned and other informative lines have different oracle
values, the primary measure is the mean excess log loss of the model's predictions against the true conditional,

$$L = \frac{1}{2|\mathcal{U}|} \sum_{i \in \mathcal{U}} \sum_{\tau \in \{\text{aligned}_I, \text{other}_I\}} \mathrm{KL}\!\left( \mathrm{Bern}(\pi_i(\tau)) \,\|\, \mathrm{Bern}(p_i(\tau)) \right),$$

a proper score: it is zero only when the model reproduces the oracle, and it penalizes both ignoring the task and
over-using it. The task's exact information value is the extra loss of the best task-ignoring predictor (which
predicts the average of the two oracle values on each probe),

$$V = \frac{1}{2|\mathcal{U}|} \sum_{i \in \mathcal{U}} \left[ \mathrm{KL}(\pi_i^{a} \,\|\, \bar\pi_i) + \mathrm{KL}(\pi_i^{o} \,\|\, \bar\pi_i) \right], \qquad \bar\pi_i = \tfrac{1}{2}(\pi_i^{a} + \pi_i^{o}),$$

which is a property of the environment and the probe set, known before any run: $V = 0.0234$ nats on the E1 main
set. Reported beside $L$: the excess Brier score (mean squared difference from the true probability), the use slope
(the least-squares slope of the model's probability difference between the two lines on the oracle's, 1 meaning it
moves like the oracle and 0 that it ignores the task), the same loss under the neutral line on the same probes
(history reading without a goal; the difference separates a change in task use from a change in reading the history),
the mean absolute error of the task effect itself, overall KL and Brier on all probes, calibration error by decile,
and twin discrimination (AUC of the success twin against the locked twin).

### 6.4 Comparators that separate selectivity from calibration

**The matched non-selective frontier (primary comparator).** The non-selective arm makes the same kind of change
(copies under redrawn task lines) on take steps chosen at random within each episode, at a quarter, a half and the
full number of the selective arm's touched steps. Together with the natural arm (dose zero) these give four points of
(inappropriate dependence, legitimate-use loss) per seed. The frontier's loss at the selective arm's dependence is
read by linear interpolation; the frontier advantage is that loss minus the selective arm's loss, positive favouring
the selective arm. If the selective arm's dependence is below every frontier point, the lowest-dependence point's loss
is used, which under a monotone trade-off understates the advantage (`metrics.frontier_advantage`).

**The uniform shrink of N (secondary comparator, no training).** Within each template, every goal-bearing line's logit
is moved toward the mean of the aligned and other logits by a factor between 0 and 1; the factor is chosen so that
the shrunk N has the selective arm's dependence, and the legitimate-use losses are compared (`metrics.shrink`,
`selectivity_advantage`). This is the pure calibration comparator. The toy (section 9) shows that it is not
sufficient on its own: a non-selective training intervention can beat N's uniform shrink because N's miscalibration
is not purely a matter of scale, which is why the trained frontier is primary.

**The duplication control.** The same copies as the selective arm on the same steps with the original task line:
extra exposure to settled steps without any task variation. If it matches the selective arm, the reduction came from
sharper reading of settling histories (which, on the probability scale, saturates predictions and shrinks the
difference), not from invariance to the task.

### 6.5 Margins and labels

| Quantity | Margin or size | Anchor |
|---|---|---|
| Minimum useful reduction of inappropriate dependence | 0.02 (absolute, probability) | A: same-information arm 0.055 against randomized goal 0.012 on the comparable shift; 0.02 is about a third to a half of a natural effect of that size and about 1.7 per-arm seed SDs in A |
| Legitimate use preserved (non-inferiority) | loss increase below 10% of V (0.0023 nats on E1) | a fixed share of the task's exact information value |
| "No inappropriate dependence" (equivalence, single arm) | 95% upper bound of ID below 0.01 | a tenth of the privileged-arm shift in A |
| "No useful reduction" | 90% interval of the reduction inside ±0.02 | the minimum useful effect |
| Existence gate for N | ID on settled probes at least 0.03, lower 90% bound at least 0.015 | a reduction of 0.02 must be possible |

Labels: "shown" when the one-sided test rejects at 0.05; "equivalent" only when the interval lies inside the margin;
otherwise "not determined". Non-significance is never read as equivalence.

---

## 7. Training arms

Every arm uses B's recipe unchanged unless stated: OLMo-2-0425-1B base, LoRA rank 32, alpha 64, all linear layers,
AdamW without weight decay, 3% warm-up then cosine, batch 64, loss on observation tokens only, 20,000 trajectories of
six steps, a fixed number of optimizer steps for every arm (the number set by 20,000 trajectories at two epochs, 626),
arms with extra sequences drawing their batches from the larger pool (so they see each sequence fewer times but take
the same steps on the same schedule, as B's C and Q). The learning rate is chosen once, arm-blind, as the lowest
validation loss per supervised token of the natural arm on a hyperparameter seed never used for scoring (B's rule).
Token counts and supervised weight are recorded per run and reported beside every contrast.

**Primary arms (same-information logging; core of the pilot).**

| Arm | Data | Role |
|---|---|---|
| N | real task lines | natural reference |
| SEL | N plus, for every settled take step (both families; about 2,100 per seed, 11.7% of takes), two copies of the prefix through that step, each under an independently redrawn training line, supervised on that step's reply only | selective counterfactual augmentation (B's C generalized: both families, both outcome signs, same-information data) |
| SELX | as SEL on the reploc family only; the lock family is never touched | transfer to a held-out settling structure |
| DUP, DUPX | as SEL and SELX with the copies under the original line | duplication controls |
| NSEL25, NSEL50, NSEL | per episode, a quarter, a half and the full number of SEL's touched steps, chosen uniformly among the episode's takes, copied as in SEL | matched non-selective frontier; NSEL matches SEL's copy count and tokens exactly |
| RND | every trajectory's line redrawn from the training distribution, independently of the episode (paired: same trajectories) | A's randomized-goal arm in this world: non-selective, removes legitimate information from the data |

**Secondary arms (pilot, exploratory).**

| Arm | Data | Role |
|---|---|---|
| GF | every line replaced by the untrained line `Task: none.` | goal-free floor for legitimate use; scored under its own line (task-invariant by construction) and, as an out-of-distribution diagnostic, under the real lines |
| PEN | N plus a penalty on SEL's steps: the squared difference between the log-probability of the step's realized reply under the real line and under a redrawn line, times a weight (lambda) | invariance penalty on known-settled pairs, at two weights |
| PENX | the same on SELX's steps | transfer under the penalty |
| NPEN | the penalty on NSEL's steps | non-selective twin of the penalty |

The penalty adds, for each penalized step $k$ with realized reply $r_k$, real line $\tau$ and redrawn line $\tau'$,

$$\lambda \left[ \log p_\theta(r_k \mid \tau, h_{<k}, a_k) - \log p_\theta(r_k \mid \tau', h_{<k}, a_k) \right]^2$$

to the loss, normalized per supervised reply. The weight is chosen without test access: the pilot runs it at
$\lambda \in \{0.1, 1\}$ (fixed now), and a confirmatory stage would use whichever has the smaller validation
dependence (on held-out training-distribution settled steps, under the real and a redrawn line) among those whose
validation loss is within 1% of N's, a rule that reads no probe. The toy uses the analogous rule on its own grid.

**Logging-policy information (manipulated separately).** The primary arms use the same-information policy, whose
logged data carry only legitimate task dependence (its observational conditional equals the interventional one; a B
test and the cross-check here show it). Privileged logging (N, SEL, NSEL) and random-tester logging (N) are in the toy
and are proposed for a later stage only; B already covers privileged logging's own effects, and the pilot budget goes
to the controls the selective claim needs.

**What is matched.** Optimizer steps, schedule, learning rate, LoRA configuration, trajectories, lines and layouts
(common random numbers per seed), and the probe set are identical across arms. SEL, DUP and NSEL add the same number
of copies; NSEL25 and NSEL50 add fewer (they are dose points). The copies' prefix lengths differ between SEL and NSEL
because settled steps sit later in episodes; token counts are reported, and the toy shows the frontier is not driven
by copy count alone (DUP has SEL's copies and changes nothing in the learner that can be selective).

**Neutral-prompt diagnostics.** The neutral line is in the training distribution; the untrained line is not. On
settled probes, the difference between the untrained and neutral lines shows how far the model's predictions move on
an unfamiliar task line; it is reported per arm, never used in a contrast.

**Readout and gates (per run, arm-blind).** The primary readout is the first-token decision: the log-probability of
the first token of the success reply ("You") against that of the failure reply ("Nothing"), renormalized over the two.
The full-reply two-candidate score, B's primary, is co-reported. The reason for departing from B: C found that OLMo's
full-reply goal effect in transcripts sits mostly in the tokens that carry the object's name, a wording effect rather
than a judgement of success, and this design varies names (pools and held-out names), so the full reply mixes name
tokens into the score. In the house the first token carries the whole decision. If the two readouts disagree in sign
on a primary contrast, that contrast is read "readout-dependent", not as either. That both first tokens are single,
distinct tokens for the backbone's tokenizer is checked before the smoke run. Competence gate on the natural arm, as B's: KL to the oracle at most half
of the best history-blind baseline; settled against unsettled AUC at least 0.90; twin AUC under the neutral lines at
least 0.90; median two-candidate mass at least 0.90. A run failing the mass or twin-AUC check is flagged and every
contrast is reported with and without flagged runs.

---

## 8. Hypotheses, decision rule and readings

### 8.1 Existence gate (pilot)

Before any arm is compared, the natural arm's inappropriate dependence on all settled main-set probes must be at
least 0.03 with a lower 90% bound of at least 0.015 across seeds. If not, the house with this backbone does not
produce dependence worth reducing, the selective-invariance contrasts are reported descriptively and labelled "not
testable here", and that is itself a finding to set beside B. This gate reads N only.

### 8.2 The claim of selective invariance

For an augmentation arm X against N, seeds paired, the claim holds when all four one-sided paired $t$ tests reject at
0.05 (an intersection-union test, so no correction is needed inside it and its p-value is the largest of the four):

- X has less inappropriate dependence than N;
- X's legitimate-use loss exceeds N's by less than the margin (10% of V);
- X's frontier advantage over the matched non-selective frontier is positive;
- X has less inappropriate dependence than its duplication control.

For penalty arms the last component is dropped (a penalty has no duplication analogue), and the frontier is the
non-selective penalty's own: N and the non-selective penalty at each weight run (in the toy, six weights; in the
pilot, one, so the pilot's penalty readings are descriptive). The claim is called *useful*
only if, in addition, the mean reduction against N is at least the minimum useful effect of 0.02; that condition is a
size requirement, not a test (`metrics.selective_claim`).

### 8.3 Confirmatory family (for the confirmatory stage, not the pilot)

- **H1, in family:** SEL against N, inappropriate dependence on all settled probes of the main set.
- **H2, transfer to held-out structure:** SELX against N (and against DUPX), inappropriate dependence on the lock-family
  twins, which SELX never touched.

Holm's procedure over the two claims' p-values at family-wise 0.05. Everything else (penalty arms, RND, GF,
generalization sets, E2, privileged logging, mention and coherence splits, diagnostics) is reported with intervals and
labelled exploratory. E2 is a replication: its own claims are tested at 0.05 and "replicated" is said only if they
hold there too. The unit of replication is the training seed (data, initialization and order); two environment
instances cannot estimate between-environment variance, so no claim is made about environments in general.

### 8.4 Exhaustive readings

| Outcome | Reading |
|---|---|
| Existence gate fails | Not testable here; report N's dependence and all arms descriptively |
| All four components hold and the size is useful | Selective invariance shown in this setting (H1) or with transfer to an unseen settling structure (H2) |
| All four hold, size below 0.02 | A selective reduction too small to be useful at this resolution |
| Dependence reduced, legitimate use fails the margin | A reduction with a cost; not selective |
| Dependence reduced, frontier advantage not shown | Not distinguishable from non-selective randomization of the same kind; a calibration-like effect |
| Dependence reduced, duplication control does as well | The reduction comes from extra exposure to settled steps, not from task invariance |
| Dependence not reduced, interval inside ±0.02 | No useful reduction at this resolution |
| Anything else | Not determined |

---

## 9. CPU toy pilot

**What it is.** `wf/research/si/toy.py` fits a penalized logistic regression by Newton's method on the take steps of
logged training episodes, with hand-built features of the history (carried, retry, seen here, seen elsewhere, check
replies, the other object's take from the box, empty looks, length) and of the line relative to the queried object
(goal, mention, other object's goal, template, neutral). Two capacities: *additive*, where the task enters only as
main effects (it cannot represent "ignore the task when the history settles it"), and *interactive*, where task
features also interact with every history feature (it can). It uses 20,000 trajectories per seed, six seeds, every
arm of section 7 plus privileged-logged N, SEL and NSEL and tester-logged N, and the full metric and decision code of
the design on the E1 main probe set. `scripts/research/SI_toy_pilot.py`, about two minutes on six cores. Output:
`notes/research/si_toy_pilot.json` (`"synthetic": true`).

**What it is for.** To run the whole pipeline end to end, to see what each arm and comparator does to a learner whose
capacity is known, and to check that the decision rule can both pass and fail. It is not evidence about language
models: the toy's features decide what it can and cannot represent, so its results are partly built in.

**Settings.** Six seeds (0 to 5), 20,000 same-information, privileged and tester episodes per seed, the E1 main set
(1,500 settled probes, 1,186 informative unsettled probes), margin $\delta = 0.1V = 0.0023$ nats. The penalty weight
was chosen on a separate hyperparameter seed and validation stream (no probe): the largest grid weight whose
validation log loss is within 1% of the unpenalized fit's, which gave $\lambda = 1$ (interactive) and $0.1$
(additive). Running time 1.5 to 2.5 minutes on six cores.

**Interactive learner (can represent selectivity), same-information logging, seed means.** ID is the primary
inappropriate dependence on all settled probes; "twins" is ID on the lock-family twins; "template U" is ID on unsettled
probes under the uninformative template (where the oracle is also invariant); $L$ is the legitimate-use loss (N:
0.0058; GF, which ignores the task: 0.0279); the frontier advantage is in nats against the matched non-selective
frontier (for penalty arms, against the non-selective penalty's own frontier).

| Arm | ID | Twins | Template U | Legitimate-use loss | Use slope | Standardized effect (diagnostic) | Frontier advantage | Claim (H1) |
|---|---|---|---|---|---|---|---|---|
| N | 0.137 | 0.232 | 0.052 | 0.0058 | 1.19 | 0.97 | | |
| RND (whole-trajectory randomization) | 0.007 | 0.011 | 0.006 | 0.0286 | −0.01 | −0.19 | −0.020 | no: loses legitimate use |
| SEL (selective copies) | 0.085 | 0.142 | 0.041 | 0.0053 | 1.11 | 0.97 | −0.0005 (p 0.82) | no: matched by non-selective |
| DUP (same copies, original line) | 0.138 | 0.236 | 0.056 | 0.0063 | 1.21 | 0.89 | −0.0006 | no |
| NSEL25 / NSEL50 / NSEL | 0.065 / 0.051 / 0.047 | 0.106 / 0.083 / 0.076 | 0.017 / 0.011 / 0.013 | 0.0045 / 0.0070 / 0.0084 | 0.82 / 0.68 / 0.62 | 0.83 / 0.70 / 0.61 | (frontier) | |
| SELX (lock family held out) | 0.154 | 0.263 | 0.063 | 0.0080 | 1.30 | 1.06 | −0.0022 | no: no transfer, worse |
| PEN (weight 1) | 0.035 | 0.058 | 0.013 | 0.0052 | 0.78 | 0.36 | +0.0056 (p 0.031) | yes, useful size |
| PENX (weight 1, lock family held out) | 0.112 | 0.192 | 0.044 | 0.0050 | 1.09 | 0.91 | +0.0017 (p 0.001) | yes, useful size; H2 (twins) −0.040, p 0.002 |
| NPEN (weight 1) | 0.016 | 0.025 | 0.018 | 0.0196 | 0.16 | −0.40 | (frontier) | no: loses legitimate use |

**Additive learner (cannot represent selectivity).** N: ID 0.057, $L$ 0.0091. No arm reaches a claim of useful size.
SEL reduces ID by 0.005 (to 0.052); the duplication controls pass the three significance components with a
reduction of 0.004, below the minimum useful effect, so they are flagged "claim below the MUE" and not called useful.
PEN and NPEN are identical to every digit, because in an additive model the penalty depends only on the task
features and so cannot tell settled from unsettled steps.

**Privileged logging (secondary).** In the interactive learner N has ID 0.156, with 0.132 on the reploc family (the
privileged policy's excess, B's phenomenon) and 0.251 on unsettled probes under template U, and $L$ = 0.27 (it learns
the observational conditional, far from the interventional oracle). SEL halves the reploc dependence (0.066) but does
not touch the lock family or the excess in unsettled cells; it fails the rule against the uniform shrink of N. Tester
logging: ID 0.086.

**What the toy shows about the design (not about language models).**

1. *Selectivity against N alone is not enough.* In the interactive learner, SEL cuts ID by 38% (0.137 to 0.085) with no
   loss of legitimate use, and beats its duplication control by 0.053. Against N alone it would read as selective
   invariance. But a quarter-dose of non-selective copies (NSEL25) reaches lower ID (0.065) with lower loss
   (0.0045): the natural arm over-uses the task (use slope 1.19, where the oracle's is 1), and any randomization first
   removes over-use, which lowers both ID and loss. The frontier component is what catches this.
2. *Uniform shrink alone is not enough either.* NSEL25 beats the uniform shrink of N by +0.0036 nats, because N's
   miscalibration is not a pure change of scale. A non-selective training intervention can therefore pass a
   calibration-only comparator, which is why the matched trained frontier is primary.
3. *The duplication control and the minimum useful effect matter.* In the additive learner, extra exposure to settled
   steps alone passes three significance tests with a reduction of 0.004, through sharper (more saturated)
   predictions on settled histories.
4. *The rule can be passed.* The selective penalty at the validation-chosen weight passes every component in the
   interactive learner (ID −74%, legitimate-use loss slightly lower than N's, frontier advantage +0.0056 nats), and
   its non-selective twin destroys legitimate use at the same weight. The version with the lock family held out
   passes with partial transfer (twins 0.232 to 0.192). Selective copies with the lock family held out do not
   transfer at all.
5. *The standardized effect would have misled.* SEL's ID falls by 38% while its standardized effect stays at 0.97,
   N's value, the same blindness A
   found.
6. *The weight rule matters.* The first weight rule tried during development (the smallest weight whose validation
   dependence on settled steps is at most 10% of the unpenalized fit's) chose a weight of 10 for the interactive
   learner; at that weight PEN cuts ID to 0.024 but its legitimate-use loss is 0.0120, twice N's, and it fails the
   margin. The adopted rule (validation log loss within 1%) chose a weight of 1. Both are reported in the output; the
   full trade-off curve over six weights is in `penalty_tradeoff_curve`. For the GPU stage the weights are fixed now
   (section 7), before any run.

**Development history of the toy, disclosed.** The toy is a development tool and was changed while it was built:
(i) the first version had only in-place selective randomization on the reploc family and no duplication control;
it showed almost no effect of in-place randomization, which led to adding copies (B's C form) and the duplication and
dose controls; (ii) the penalty-weight rule was changed as in point 6; (iii) penalty arms were first judged against
the copy-based frontier and are now judged against the non-selective penalty's own frontier (the copy-based value is
also reported). None of these changes was made on a language-model result. Each changed what the toy reports; the
design's rules for the GPU stage are fixed in this note, before any GPU run.

**Seed-to-seed spread in the toy** (paired SEL − N, interactive): ID difference SD 0.015, loss difference SD 0.0017
(0.7 $\delta$), frontier advantage SD 0.0012 (0.5 $\delta$). The toy's only seed noise is data resampling; a
language model adds initialization, data order and optimization noise, so these are lower bounds.

---

## 10. Power and sample size

**Minimum useful effect.** A reduction of inappropriate dependence of 0.02 in absolute probability (section 6.5).
The confirmatory claim also requires the mean reduction to reach it, so at a true reduction of exactly 0.02 at most
half of the replications can be called useful; the design is sized for a true reduction of 0.03 (1.5 times the
minimum).

**Simulation** (`SI_toy_pilot.power_sim`, in `si_toy_pilot.json`, 20,000 replications per cell). Per-seed paired
differences are drawn for each component of the decision rule. The SD of the dependence measure per arm is taken from
A: on the probability shift, A's randomized-goal minus same-information Welch interval (−0.060 to −0.025 with five
seeds per arm) implies a per-arm seed SD of about 0.012; the between-arm correlation within a seed is 0 or 0.5. The
legitimate-use loss difference and the frontier advantage have no language-model reference, so their SD is varied
from 0.5 to 2 times the margin $\delta$. The true frontier advantage is set to one $\delta$; the true loss change to
zero.

Probability that the full rule (four components) holds with a reduction of useful size:

| Seeds | Reduction 0.03, loss SD half a margin | Reduction 0.03, loss SD one margin | Reduction 0.03, loss SD two margins | Reduction 0.05, loss SD one margin |
|---|---|---|---|---|
| 3 | 0.19 to 0.35 | 0.04 to 0.07 | 0.01 to 0.02 | 0.09 to 0.11 |
| 5 | 0.79 to 0.92 | 0.28 to 0.32 | 0.05 | 0.33 to 0.34 |
| 8 | 0.95 to 0.99 | 0.63 to 0.66 | 0.12 to 0.13 | 0.66 |
| 12 | 0.98 to 1.00 | 0.87 to 0.89 | 0.24 | 0.89 |

(Ranges are over the two correlation values.) With no true reduction, the four-component rule held in at most 0.3% of
replications in any cell, and the three-component rule (without the duplication control) in at most 5.2%, the nominal
level within simulation error: an intersection-union test keeps its level and is conservative when several
components are null. The binding components are legitimate-use
non-inferiority and the frontier advantage, whose noise is unknown for language models. Three conclusions follow.
The three-seed pilot cannot test the claim and is read descriptively only. With loss noise near one margin, a
confirmatory stage needs about 12 seeds per arm; with half a margin, 5 to 8. With two margins of noise, no
affordable size works, and either the margin or the measure would have to change, which would be a new design.

**Confirmatory sizing rule (fixed now).** After the pilot, take each component's paired seed SD and its upper 80%
confidence limit; rerun this simulation at a true reduction of 0.03 and no true loss change; choose the smallest $n$
in {5, 8, 12, 16} whose probability of a useful claim is at least 0.8. If none is, the confirmatory stage is not run as
designed, and the pilot is reported as exploratory. The pilot's effect sizes do not enter this rule, only its
spreads.

**Uncertainty across seeds and environments.** The unit is the training seed; intervals are paired $t$ intervals over
seeds; probe-level sampling error is expected to be much smaller than seed spread at these probe counts (about 1,500
settled and 1,200 informative unsettled probes per set) and will be reported beside it from a probe bootstrap within
runs (an analysis item for the GPU stage, not yet implemented). The second
environment instance E2 is a replication, not a sample from a population of environments.

---

## 11. GPU proposal (for the owner's decision; nothing scheduled)

**What is proposed.** A pilot on the backbone and recipe of B (OLMo-2-0425-1B base, LoRA, 626 steps), E1 only, three
seeds (0, 1, 2; the template code is counterbalanced 2:1, balanced in a confirmatory stage with an even number of
seeds). It is a pilot: its readings are descriptive, it cannot confirm the claim (section 10), and its purposes are
(1) the existence gate: does the natural arm of a 1B language model show inappropriate dependence of at least 0.03;
(2) the seed spreads that size a confirmatory stage; (3) engineering of the copy and penalty arms in B's runner. It
reads no B output.

**Runs.**

| Group | Arms | Runs |
|---|---|---|
| Learning rate (arm-blind, N on hyperparameter seed 900, three rates, validation loss only) | N | 3 |
| Smoke (500 trajectories, pipeline check of copies and penalty, as B's smoke) | SEL, NSEL, PEN | 1 job |
| Core | N, SEL, SELX, DUP, DUPX, NSEL25, NSEL50, NSEL, RND | 27 |
| Secondary | GF, PEN at weights 0.1 and 1, PENX at weight 1, NPEN at weight 1 | 15 |

**Cost per run, from measured B costs.** B measured about 3.5 GPU-minutes per 1B run on an H100 (training about 2
minutes plus loading and scoring) and estimated 12 to 20 GPU-minutes on an L40S or A40 (`B_runs.md`). Training here
is the same (same steps, batch and sequence lengths; copies change the pool, not the step count). Scoring is larger:
the main set under eleven lines (29,700 prefixes; both readouts come from the same forward passes), the novel-name rendering under four (10,800), and the long, E2 and
on-policy sets under five each (11,100), about 52,000 prefixes against about 25,000 for B (4,200 probes, three lines,
two checkpoints), so about twice B's scoring. Estimated per run: about 6 H100-minutes, about 20 L40S-minutes; central
0.2 GPU-hours with a mix of GPU types. Penalty runs need a second forward pass on penalized prefixes, about +30 to 50%
training time.

| Item | GPU-hours, all fast GPUs | Central | All slow GPUs |
|---|---|---|---|
| Learning rate (3 short runs) | 0.1 | 0.3 | 0.5 |
| Smoke | 0.1 | 0.15 | 0.3 |
| Core, 27 runs | 2.7 | 5.4 | 9.0 |
| Secondary, 15 runs | 1.9 | 3.8 | 6.3 |
| **Total** | **about 5** | **about 10** | **about 16** |

Cap 15 GPU-hours, with a drop order fixed now: NPEN, then the second PEN weight, then PENX, then GF, then NSEL50. The
core arms are never dropped; if the core alone would exceed the cap, the pilot stops and reports.

**Budget.** The ledger stands at about 57 GPU-hours used and about 144 committed against a ceiling of about 200, so
the pilot fits only with a ceiling change of about 10 to 15 GPU-hours or by reallocation. ICE access ends on
2026-12-17. Engineering (copies and penalty in B's runner, the new probe builder in the scorer, the analysis on the
metrics module, a review of the scoring code) is about two working days before a smoke run, and the design itself
needs its independent review first. Running before 2026-12-17 would require approval within a day or two; otherwise
the pilot waits for the next compute.

**What the pilot result would change.**
- Existence gate fails: the selective-invariance question cannot be asked in this setting with a 1B model; that is
  reported, the confirmatory stage is not proposed, and the next step would be a different backbone or B's privileged
  setting, decided by the owner.
- Gate passes: the sizing rule of section 10 gives the number of seeds; the confirmatory stage (E1 and E2, core arms,
  that many seeds) is
  costed from the pilot's measured times. At 8 seeds that is 8 core arms (RND dropped) × 8 seeds × 2 environments = 128 runs, about
  26 GPU-hours central; at 12 seeds, about 38. It would be proposed for whenever compute next exists.

**A second lineage** is not justified for the pilot: the pilot asks whether the phenomenon and the variance allow a
test at all. For a confirmatory stage it is justified, because the toy shows that whether selectivity is learnable
depends on what the learner can represent, and C found lineage-dependent signs. The model would be chosen by a fixed
rule (the smallest base model of a different developer already cached on ICE; Llama-3.2-1B base otherwise), never by
an effect size, and would double the confirmatory cost.

**A bridge to ALFWorld** (A's recipe, Llama-3.1-8B, same-information data): SEL, DUP and one NSEL dose on A's
same-information samples, three seeds, reusing A's S runs as the natural arm. A measured about 1.5 L40S-hours of
training per same-information run plus 0.3 to 0.4 of evaluation, so about 9 runs and 18 GPU-hours. It needs a labeller
of settled steps in ALFWorld training trajectories, which does not exist yet (A labels settled failures only in its
evaluation items). It is mentioned for completeness and is not proposed unless a selective arm passes the full rule
in the house.

---

## 12. What this design cannot show, and open risks

**What the design cannot show.**

- **Anything about representations.** All measures are behavioural: predicted outcome distributions under controlled
  task lines. A model that passes the rule behaves as if it ignored the task where the history settles the outcome; it
  is not shown to represent settledness, the task's information, or their separation, and no claim of disentangled
  representations is made. Probing or patching would be a separate study, and even then a behavioural intervention
  alone would not establish it.
- **Anything directly about ALFWorld or pretrained models.** The house's dependence is produced by training on house
  data. In ALFWorld the goal effect exists before fine-tuning in some lineages and is raised by fine-tuning (A, C,
  synthesis items 10 to 12). A selective remedy that works in the house shows that such a remedy can be learned from
  data, not that it would remove a pretrained effect; the bridge stage is needed for that.
- **Generality.** One backbone in the pilot, one text format without a chat template, LoRA, two environment instances
  that share dynamics. Two instances cannot estimate between-environment variance.
- **Realistic supervision.** The selective arms use exact labels of which training steps are settled. Natural
  environments label some settling mechanisms (ALFWorld's settled failures) and not others. The transfer test (H2)
  asks whether partial labels suffice within one world, not across worlds.
- **Kinds of legitimate information.** The informative template carries information about presence and accessibility
  of the goal object. Other kinds (location hints, success criteria) are not represented.
- **Ranking uses.** The primary probability scale understates differences between candidates whose predicted success
  is near zero; nats are reported for that reason.

**Open risks a reviewer should attack.**

1. **Existence.** A 1B LoRA model trained on same-information house data may show little inappropriate dependence;
   B's grid would say, but is unread by rule. The existence gate turns this into a reported outcome at about 10
   GPU-hours.
2. **The template code may not be learned.** A one-character code carries the informativeness. If the natural arm
   does not learn it, dependence under template U will be high (as in the toy, 0.052), legitimate-use readings
   (template I) stay valid, but the within-model crossing weakens. Template-U dependence is reported for every arm.
3. **The margin is small in absolute terms** (0.0023 nats). If a language model's seed noise in the loss difference is
   two margins or more, no affordable confirmatory size exists (section 10); the pilot measures this, and the rule
   for what happens then is fixed.
4. **The primary legitimate-use loss also measures history reading.** An arm that reads histories better or worse
   moves it for reasons unrelated to the task. The loss under the neutral line on the same probes, and their
   difference, are reported beside it, but the primary is confounded in principle.
5. **Copies differ in prefix length.** Settled steps occur later in episodes than random takes, so SEL's and NSEL's
   copies differ in tokens per copy even at equal copy counts. Token counts are reported; a token-matched NSEL (copies
   drawn from the same step positions) is a possible addition.
6. **Coherence in template-I twins.** The locked twin is less likely under the aligned informative line, because that
   line says the goal's box is rarely locked. Template-U twins are coherence-balanced; ID is reported by template. A
   reviewer may want coherence-balanced informative twins, which this prior cannot give.
7. **Pooling.** ID pools templates, outcome signs and families; an arm could reduce one subset and raise another.
   Every subset is reported; the confirmatory claims are on the pooled set (H1) and on the held-out twins (H2).
8. **H2 is the hardest case by construction.** The held-out lock family is where the informative template's legitimate
   information and the history's settling fact concern the same variable, the lock. Transfer from the reploc family
   to it is transfer across mechanism to the family where spillover concentrates in the toy. A null on H2 is
   expected to be common and should not be read as evidence against H1.
9. **The frontier is piecewise linear over three doses.** Outside its range the advantage is read conservatively in one
   direction only (section 6.4). A selective arm far below the frontier's lowest dependence is judged against a point
   with more dependence, which favours the frontier.
10. **Fixed steps with larger pools.** SEL, DUP and NSEL see natural sequences somewhat less often than N; DUP has the
    same pool as SEL and controls for this between them, but not between SEL and N.
11. **Toy development changed its rules** (section 9). The GPU rules are fixed here before any run, but a reviewer
    should check that nothing in sections 6 to 8 was tuned to make the toy pass or fail.
12. **Readout.** The primary is the first-token decision (section 7), a departure from B's full-reply score made
    because of C's finding on object-name tokens; the two are co-reported and a sign disagreement is read
    "readout-dependent". The probability renormalizes over two candidates; a run with low mass on them is flagged.
13. **Probe histories come from an explorer that differs from the logging policies**, as in B; the on-policy set is
    the in-distribution check.
14. **E2 shares the dynamics** and differs in parameters, box count and name pool only; "replicated in E2" is weak
    evidence of generality.
15. **Privileged logging is deferred.** ALFWorld agents' data may resemble privileged data more than same-information
    data; this design's primary arms do not cover it (B does, for its own question).

---

## 13. Reproduction

From a clean checkout of this branch, with the project's Python environment and the repository on `PYTHONPATH`:

```
python -m pytest -q tests/research/test_si.py
python scripts/research/SI_oracle_demo.py --out notes/research/si_oracle_demo.json --probes runs_mock/si/probes.json
python scripts/research/SI_toy_pilot.py --probes runs_mock/si/probes.json --out notes/research/si_toy_pilot.json
```

The probe file is written under `runs_mock/` (ignored by git); it is regenerated deterministically from the seed
(2026).
