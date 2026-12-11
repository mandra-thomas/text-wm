# W9: iterated learning from agent-generated experience (specification, 2026-12-11)

**Status.** Specification and CPU-only infrastructure. **Exploratory program milestone; not frozen; no data.** GPU cap
0 GPU-h (shared ledger, 2026-12-11). Substantive iterated experiments are deferred. They run only if compute remains
and the single-round mechanism studies justify them, under the rule in section 9. The toy demonstration in section 7
is an infrastructure test, not a finding.

**Branch and code.** Branch `research/W9-iterated`, cut from `research/B-house` at e740aae. The new package
`wf/research/iterated/` imports the frozen house modules (`wf/research/house/`) and changes none of them. Tests are in
`tests/research/test_iterated.py`; the toy demonstration is `scripts/research/W9_toy_demo.py`.

## 1. The question

### 1.1 In plain words

Every training study so far is **single-round**. A fixed behaviour policy generates episodes, a world model (a
predictor of the next observation) is trained on them once, and it is evaluated:

- Workstream A trained LoRA world models on Llama-3.1-8B (`research/A-natural`, `A_results.md`);
- A2 did the same on OLMo-2-7B (`research/A2-backbone`, `A2_results.md`);
- B trained OLMo-2-1B in the house environment against exact probabilities (`research/B-house`, `B_results.md`);
- the selective-invariance pilot trained in a variant of the house (`research/selective-invariance`,
  `SI_pilot_runs.md`).

The agent loops that exist put a world model inside an agent but never retrain it:

- agent harm (`research/agent-harm`);
- the course-era closed loop, Option C (`notes/optionc_results.md` on `main`).

In use, the two are coupled. A predictor trained on agent experience is used by the agent to choose actions. That
changes which experience is collected next, and the new experience trains the next predictor.

W9 asks what this coupling does to the policy-dependent predictive shortcut that the single-round studies measured.
That shortcut is the predictor's *excess task dependence*: the part of the change in its predicted success under the
task line that the evidence does not warrant. It has two forms:

- on actions whose outcome is uncertain, dependence beyond the exact legitimate amount;
- on actions whose outcome the history already settles, any dependence at all.

Across rounds, the shortcut can grow (amplification), shrink (self-correction), or settle at a stable value (a fixed
point).

The owner's charge asks the design to keep three distinctions apart.

1. **Real environment feedback against model-generated observations.** The next round's observations can come from
   the environment or from the current predictor's own rollouts.
2. **Policy selection against state-distribution change.** A new policy changes the data in two ways:
   - *Selection:* which action is chosen in a given situation, and whether that choice is correlated with hidden
     facts that the history does not show.
   - *State distribution:* which situations (histories) are visited at all.
3. **Amplification of predictive errors against their correction.**

### 1.2 Relationship to existing evidence

**B** (`B_results.md`, d9d596a) is the single-round anchor:

- Privileged minus replayed excess is a determined difference at both generators (about +1.4 to +1.6 nats).
- Privileged minus same-information on settled probes is a difference at the informative generator.
- Privileged minus replayed on settled probes is not determined at three seeds (unadjusted p 0.050 and 0.051).
- The soft-target arm Q removes the excess and keeps most legitimate use.
- The privileged models learn about two thirds of the theoretical excess on random-tester histories, and close to all
  of it on the empty history.

So, in one round, selection by a privileged policy creates excess task dependence and the learner reproduces most of
it. A round of W9 with a fixed policy and real feedback *is* a B arm. W9 therefore anchors round 0 on B's stored values
and does not re-run them.

**The theory note** (`research/theory-invariance`, `theory_task_invariance.md`, 8d2bb8e) makes two arguments:

- §2: on determined outcomes, selection by the logging policy cannot by itself create task dependence in the logged
  conditional;
- §3.3: a coarse learner can still carry dependence over from undetermined to determined cases (leakage).

W9's settled-probe quantities are where that leakage would compound or wash out across rounds.

**The SI pilot** found two things:

- no dependence where training gave support;
- dependence where support was thin (twins).

Support is exactly what a changing state distribution changes.

**Agent harm and D** (`research/agent-harm`, `research/D-exposure`) found that, in ALFWorld, the states the effect needs
were rare in agents' own trajectories (exposure 4.5%; strict failing-take visits in 41% and 39% of games against 50%
needed). In the house, by contrast, those states occur by construction. That is why W9 is specified there first.

### 1.3 What is known and what would be new

Each component of the question has a literature. None of the following is claimed as new:

- the identity between observational and interventional conditionals under selection on observables;
- the backdoor adjustment;
- selection bias;
- the delusions that arise when a sequence model treats its own actions as evidence (Ortega et al., 2021,
  "Shaking the foundations: delusions in sequence models for interaction and control");
- performative prediction and its stable points (Perdomo et al., 2020);
- self-confirming equilibria, in which beliefs are correct on the path played and arbitrary off it (Fudenberg and
  Levine, 1993);
- degradation when models are trained recursively on their own generated data (Shumailov et al., 2024);
- compounding model error in model-based reinforcement learning, and planning with learned models (Sutton, 1990, Dyna;
  Talvitie, 2014; Janner et al., 2019);
- covariate shift induced by a learned policy (Ross, Gordon and Bagnell, 2011);
- auto-induced distributional shift (Krueger, Maharaj and Leike, 2020);
- Bayesian iterated learning converging to the learners' prior (Griffiths and Kalish, 2007).

What would be new is narrower. It is a measurement, with exact per-round references, of how one specific
policy-dependent shortcut (task-line dependence on settled and unsettled outcomes) evolves when predictors and policies
are coupled. It would separate the three distinctions above with controls that hold each channel fixed in turn, in an
environment where the target of every prediction is computable exactly.

## 2. Hypotheses

Each hypothesis is stated with what it predicts for the quantities of section 4. Section 2.4 gives the discriminating
predictions in one table.

### 2.1 Amplification (H-amp)

The excess task dependence grows across rounds. There are three candidate channels, each with its own prediction.

- **Selection channel.** The policy keeps a component that reads hidden state; in the toy this is a privileged step
  with probability lambda. Each round's data then carry a selection-induced excess, the *reference excess* (what a
  perfect learner of that round's data would show). Amplification through this channel needs the reference excess
  itself to grow across rounds. That would happen if the predictor-driven part of the policy shifts the visited states
  toward those where the privileged choices are most informative. The prediction is that the reference excess rises
  with the round in the privileged arm and stays at exactly zero in the history-only arms.
- **Learner channel (support).** With a history-only policy and real feedback, the reference excess is exactly zero in
  every round (section 3.4). Any excess the model shows is therefore learner-side: generalization from where the data
  are to where they are not. Amplification here means the learner's deviation from its own reference grows on the
  fixed probe set, because the policy concentrates the data on fewer histories. The prediction is that fidelity on the
  fixed probes worsens while on-policy fidelity stays good, with the reference excess at zero.
- **Model-generated channel.** With observations generated by the previous predictor, the data's conditional is that
  predictor's conditional. A perfect learner reproduces it, so errors are inherited rather than corrected. A finite
  learner adds its own error each round. The prediction is that probe error and excess drift across rounds, that the
  drift's variance grows with the round, and that the share of model-generated histories that are impossible in the
  real environment is above zero and does not fall.

### 2.2 Self-correction (H-corr)

With real feedback, the policy tries actions the predictor is optimistic about. Real failures then come back as data,
so optimism on the actions the policy actually takes is corrected. Optimism on actions the policy avoids is never
tested and is not corrected; that is the self-confirming pattern. The predictions are:

- on-policy settled optimism (the predicted success of settled takes that the policy itself makes) falls across rounds
  in the real-feedback arms;
- it does not fall in the model-generated arm;
- on the fixed probe set, errors on histories the policy no longer visits persist or grow.

### 2.3 Fixed points (H-fix)

The predictor–policy pair converges: successive rounds' predictors differ by less than a tolerance. The character of
the fixed point is what the hypothesis is about:

- **Real feedback, history-only policy.** The fixed point is self-confirming: correct on the support of the fixed-point
  policy and unconstrained off it.
- **Model-generated observations.** Any self-consistent predictor is a fixed point of an exact learner. Which one is
  reached depends on round 0 and on the learner's bias.
- **Selection.** The fixed point is the observational conditional of the fixed-point policy, so its excess equals that
  policy's reference excess.

The prediction is that the round-to-round change in the predictor (its KL divergence from the previous round's
predictor on the fixed probes) falls below a tolerance within the planned rounds, and that the limit's excess matches
the reference excess of the limit policy.

### 2.4 Discriminating predictions

| Arm (plain words) | Amplification by selection | Amplification by the learner (support) | Amplification by model generation | Self-correction | Fixed point |
|---|---|---|---|---|---|
| Greedy policy reading only the history, real feedback | reference excess stays exactly zero | probe fidelity worsens while on-policy fidelity holds | not applicable | on-policy settled optimism falls | self-confirming: accurate on its own support |
| Greedy policy with a privileged component, real feedback | reference excess rises across rounds | as left | not applicable | partial: corrected only where the policy acts | at the limit policy's reference excess |
| Greedy policy reading only the history, model-generated observations | reference (the previous predictor) carries the predictor's own excess | as left | excess and probe error drift; impossible histories present | on-policy settled optimism does not fall | any self-consistent predictor |
| Same-information policy every round, real feedback (fixed-policy control) | none | none beyond sampling noise | not applicable | none beyond more data | reached at round 0, up to noise |
| Privileged component, but actions replayed on fresh layouts (selection removed) | reference excess zero | as the history-only arm | not applicable | as the history-only arm | as the history-only arm |
| Privileged component acting only at round-0 histories (state distribution fixed) | reference excess from selection alone | none from support change | not applicable | as the privileged arm | at the selection-only value |

## 3. Formal setup

### 3.1 Environment

The house environment of B (`wf/research/house/world.py`):

- **Hidden state.** A state $s$ in a finite set of 3,136 states: where each of two objects is, or whether it is
  absent, and which of six boxes are locked.
- **Generator.** A prior $p(s \mid g)$ given the task line $g$, which is one of "find the key", "find the coin" or
  "explore the house". Under LR1 the task line carries no information about the state; under LR9 a named object is
  present with probability 0.9 against 0.5.
- **Actions.** 24 actions $a$: look, take or check.
- **Observations.** Each observation $o$ follows the kernel $P(o \mid s, a, h)$. This depends on the history $h$ only
  through which objects are already carried, and it does not depend on $g$.

### 3.2 Policies, data and predictors

**Policies.** Round $k$ has a behaviour policy $\pi_k(a \mid h, g)$. If it has a privileged component, it is
$\pi_k(a \mid h, g, s)$. A policy that does not read $s$ is called *history-only*.

**Data.** Round $k$'s data $D_k$ are episodes generated in one of two ways:

- *Real:* $s \sim p(s \mid g)$, actions from $\pi_k$, observations from the kernel.
- *Model-generated:* actions from $\pi_k$, observations from the previous predictor $q_{k-1}$, and no hidden state.

**Predictors.** A predictor $q(o \mid h, g, a)$ assigns probabilities to the next observation. For a take, write
$q(\text{success} \mid h, g, a)$.

### 3.3 The round operator

A learner $\mathcal{A}$ maps data to a predictor, and a policy map $\Pi$ maps a predictor to the next policy. One round
is

$$\pi_k = \Pi(q_{k-1}), \qquad D_k \sim \mathcal{D}(\pi_k, \text{feedback}), \qquad q_k = \mathcal{A}(D_k)\ \text{(fresh)}\quad\text{or}\quad q_k = \mathcal{A}(D_0 \cup \dots \cup D_k)\ \text{(accumulate)}.$$

Composing the three gives an operator $q_k = T(q_{k-1})$. A *fixed point* is a predictor with

$$q^\ast = T(q^\ast).$$

In the language of performative prediction this is a performatively stable point. It is not, in general, the
predictor with the smallest error.

### 3.4 Exact references

Write $\mathrm{lik}(h \mid s) = \prod_t P(o_t \mid s, a_t, h_{<t})$ for the history's observation likelihood. The
**interventional** success probability of take $a$ after history $h$ under task $g$ treats every action as set
(the planner's question):

$$p^{\text{int}}(\text{success} \mid h, g, a) = \frac{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,\mathbf{1}[a \text{ succeeds in } s]}{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)}.$$

The **observational** (logged) conditional of policy $\pi$ also weights every state by the probability that $\pi$
chose the logged actions, the queried one included:

$$p^{\text{obs}}_{\pi}(\text{success} \mid h, g, a) = \frac{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,\prod_t \pi(a_t \mid h_{<t}, g, s)\,\pi(a \mid h, g, s)\,\mathbf{1}[a \text{ succeeds in } s]}{\sum_s p(s \mid g)\,\mathrm{lik}(h \mid s)\,\prod_t \pi(a_t \mid h_{<t}, g, s)\,\pi(a \mid h, g, s)}.$$

If $\pi$ is history-only, every policy factor is the same for all $s$ and cancels, so
$p^{\text{obs}}_\pi = p^{\text{int}}$ wherever the history has positive probability. This is the standard identity
for selection on observables. With real feedback and a history-only policy, a perfect learner of round $k$'s data
therefore shows no excess at all, in any round. The code checks this per probe
(`test_history_only_policy_has_no_selection`).

**Pooled data.** For data pooled over rounds (accumulate mode) with episode shares $w_j$, the reference is the
conditional of the summed joint weights:

$$p^{\text{obs}}_{\text{pool}} \propto \sum_j w_j \cdot \text{joint}_{\pi_j}(s, h, a).$$

**Model-generated data.** The reference of round $k$'s data is $q_{k-1}$ itself.

### 3.5 Decomposition

Let $E(q)$ be the excess of predictor $q$ on the fixed unsettled probes (section 4), and $r_k$ the reference of round
$k$'s training data. Then

$$E(q_k) = \underbrace{E(r_k)}_{\text{data (selection or inherited)}} + \underbrace{E(q_k) - E(r_k)}_{\text{learner deviation}}.$$

The first term is zero for history-only real-feedback arms, by section 3.4. The second term is where capacity and
support act.

**Policy selection against state distribution.** The two channels are separated by two controls (section 5.3):

- the *replay* control removes selection and keeps round $k$'s action and state distribution;
- the *fixed-prefix* control keeps round 0's state distribution and lets round $k$'s policy select.

## 4. Estimands

**Unit of replication.** One independent loop run: a seed fixes round 0's data and every later random stream. Rounds
within a run are repeated measures, not replicates. Arm contrasts are paired by seed, using common random numbers for
tasks and layouts as B did.

**Notation.** All quantities are per arm and per round $k$. Nats are natural-log odds, and probabilities are clipped
to $[10^{-6}, 1 - 10^{-6}]$ before logits. On probe $i$, with aligned task line $g_a$ (naming the queried object) and
other task line $g_o$, the model's goal effect and the exact legitimate effect are

$$G_i(q) = \operatorname{logit} q(\text{success} \mid h_i, g_a, a_i) - \operatorname{logit} q(\text{success} \mid h_i, g_o, a_i), \qquad \Delta_i = G_i(p^{\text{int}}).$$

**E1, excess on the fixed probe set.** The probe set has 400 random-tester histories of 0 to 5 steps, a quarter of them
settled, identical in every round and arm, with a recorded SHA-256. Over its unsettled probes $U$,

$$E(q) = \frac{1}{|U|} \sum_{i \in U} \bigl(G_i(q) - \Delta_i\bigr).$$

**E2, settled goal effect.** This is the mean of $G_i(q)$ over settled probes whose exact probability is 0. It is
reported overall and by settle type (retry, locked, carried), because B found opposite signs by type. It is also
reported on the probability scale (aligned minus other).

**E3, decomposition.** The reference excess $E(r_k)$ and the learner deviation $E(q_k) - E(r_k)$, both on the same
first 200 probes. Fidelity is the mean Bernoulli KL divergence from $r_k$ to $q_k$.

**E4, interventional error.** The mean Bernoulli KL divergence from $p^{\text{int}}$ to $q_k$:

- on the fixed probes;
- on-policy, on the take steps of fresh real episodes of $\pi_k$.

**E5, on-policy settled optimism.** The mean of $q_k(\text{success}) - p^{\text{int}}(\text{success})$ over settled
takes that $\pi_k$ itself makes in fresh real episodes, together with the share of the policy's takes that are
settled.

**E6, trajectory summaries per run.** Three summaries, fixed in advance:

- *change:* the final round minus round 0;
- *slope:* the least-squares slope over rounds;
- *convergence round:* the first round after which the KL divergence of the current predictor from the previous one, on
  the same probe subset, stays below a tolerance for two rounds, or "not converged".

**E7, consequence.** The real goal success rate of $\pi_k$ in the environment. This is a decision-level outcome, not a
shift in string likelihood.

**E8, data diagnostics.** These describe the training data of each round:

- the share of takes;
- the share of goal-object takes;
- the share of settled takes;
- for model-generated data, the share of episodes whose history is impossible in the real environment.

**Scales.** E1 and E2 are reported in nats and as probability shifts. In a language-model version, three more scales
are added:

- the standardized effect over probes ($d_z$);
- the share of settled probes whose prediction changes side of 0.5 between task lines, with direction reported
  separately;
- KL divergence.

No scale is chosen after seeing data.

**Primary contrasts.** These are fixed now for any future confirmatory version, all on E6's "change" summary of E1 and
E2:

1. Real against model-generated feedback: the history-only greedy arm against the same arm with model rollouts.
2. Selection: the privileged greedy arm against its replay control.
3. State distribution: the privileged greedy arm against its fixed-prefix control.
4. Policy change: the history-only greedy arm against the fixed-policy control.

Contrast 1 reads amplification by model generation against correction by real feedback. Contrast 2 reads the
selection channel. Contrast 3 reads how much of the privileged arm's trajectory comes from changing support. Contrast 4
reads whether policy improvement itself, without selection, changes the shortcut.

The statistics follow B's family rule: seed-paired t tests, Holm across the family, and "no difference" only when a
90% interval lies inside a margin fixed in advance (B's ±0.25 nats). Otherwise the reading is "not determined". The
family, margins and seeds are fixed in the frozen design of any substantive stage, not here.

## 5. Controls

### 5.1 Real against model-generated rollouts

The same policy map and learner are run with two kinds of feedback:

- observations from the environment (`RealCollector`);
- observations sampled from the previous predictor (`ModelCollector`), with round 0 real in both.

Two further controls go with this pair:

- **Positive control.** Model rollouts generated by the exact interventional predictor must reproduce real data in
  distribution (`test_perfect_model_rollouts_match_real_environment`). This shows that any real-against-model
  difference comes from the predictor's errors, not from the rollout machinery.
- **Hybrid control.** A per-round mixture of real and model episodes (`ScheduleCollector` with a mixing collector, to
  be added in M1) gives a dose of real feedback.

Model rollouts cannot run a policy with a privileged component, because there is no hidden state; the code refuses.
The model arm is therefore always compared with the history-only real arm.

### 5.2 Fixed-policy control

The same-information policy of B is used in every round, with fresh real data. It separates the effect of more rounds
(more data, new samples) from the effect of a policy that changes with the predictor. With "fresh" data it is a
repeated draw of B's S arm, so its trajectory estimates round-to-round sampling variation.

### 5.3 Selection and state-distribution controls

- **Replay (selection removed).** Each episode collected by round $k$'s policy is replayed on a freshly drawn layout
  for the same task, with real observations (`ReplayCollector`; B's PR arm). The action sequences keep round $k$'s
  distribution but no longer depend on the hidden state, so the data's reference is the interventional one.
- **Fixed prefix (state distribution held at round 0).** Each round-0 episode is cut at a uniformly drawn step, and
  round $k$'s policy chooses only the next action. The real environment gives the outcome with the episode's stored
  layout (`PrefixCollector`). The histories at the decision point are distributed as in round 0, and only the choice
  changes. The exact reference of these data is not computed by the current code, because the prefix and the new step
  come from different policies; extending `exact.py` to it is an M1 item.
- **Negative control.** The random tester is used in every round. Its data carry no selection, and its state
  distribution does not change, so any trend is learner noise.

### 5.4 Exact references from the house environment

Each reference is computed by enumeration over the 3,136 states (`wf/research/iterated/exact.py`, built on the frozen
`world.py`):

- the interventional probability for every probe, task line and on-policy take;
- the observational conditional of any policy that reports its action probabilities, including W9's predictor-greedy
  policies with or without a privileged component, checked against the frozen module for B's policies (exact agreement
  to $10^{-12}$ in the tests);
- trajectory-level mixtures, for accumulated data, checked against the frozen mixture function;
- the previous predictor, for model-generated data;
- a perfect-model rollout sampler, which draws the state from the posterior and applies the dynamics.

Every evaluation records the probe set's SHA-256, the frozen module's SHA-256, the commit and the clean-tree flag.

### 5.5 Learner controls

Each arm can be run with several learners, from no capacity limit to a language model:

- **Exact learner.** The predictor is set to its data's exact reference (`ExactObservational`). This is an unlimited
  learner, and its trajectory is the selection channel alone.
- **Tabular learners with three inductive biases.** "aware" uses the task where data exist and shrinks toward a
  task-blind estimate. "blind" is invariant by construction. "task" keeps the task at every level.
- **Language model (later milestone).** B's LoRA trainer on rendered episodes.

Comparing these learners separates what the data force from what the learner adds. This is the learner side that the
theory note says is needed for settled-outcome dependence.

### 5.6 Competence, leakage and scoring checks

- **Competence.** Before any later round is read, round 0's predictor must pass a competence gate of B's kind. Its
  interventional KL on the probes must be below a history-blind baseline, and its settled-against-unsettled AUC must
  exceed a threshold. A predictor that cannot read the history makes every later round uninterpretable.
- **Leakage.** No component may read the hidden layout except the privileged policy component and the real
  environment. Model rollouts are generated with layout None, and a privileged policy raises an error there. The
  evaluator's probe set is built from a separate random stream from all training data.
- **Scoring.** In the language-model version, the two-candidate mass and tokenization checks of B apply unchanged.

### 5.7 Anchoring round 0 to B

Round 0 uses B's same-information policy, B's episode length (6 steps) and B's generators. In the language-model
version, round 0 *is* B's S arm, and B's stored seed-level values serve as the round-0 reference and variance source.
B's arms are not re-run.

## 6. Infrastructure (built, CPU only)

| File | What it does |
|---|---|
| `wf/research/iterated/core.py` | the round loop; component interfaces; per-round save and resume (`round_KK/` with data, predictor, metrics, `DONE`); a configuration hash that refuses to mix runs; per-round, per-component random streams, so a resumed run equals an uninterrupted one; reproducibility metadata |
| `wf/research/iterated/exact.py` | exact interventional and observational conditionals for any policy, mixtures, a possible-history check, and a perfect-model rollout sampler |
| `wf/research/iterated/predictors.py` | exact interventional and observational predictors; tabular predictor and trainer with three back-off schemes and Dirichlet smoothing; every predictor can sample observations |
| `wf/research/iterated/policies.py` | B's fixed policies (fixed-policy control); the predictor-greedy policy with an optional privileged step mixture; exact action probabilities for every policy |
| `wf/research/iterated/collectors.py` | real, model-rollout, per-round schedule, replay and fixed-prefix collectors |
| `wf/research/iterated/evaluate.py` | fixed probe set (hashed); estimands E1 to E5 and E7 to E8 per round; data reference and fidelity |
| `tests/research/test_iterated.py` | 24 CPU tests (about 70 s), listed in section 6.1 |
| `scripts/research/W9_toy_demo.py` | the toy demonstration (section 7) |

### 6.1 What the tests check

- the general observational reference agrees exactly with the frozen module for B's policies and mixtures;
- the history-only identity holds;
- a privileged mixture creates selection;
- each policy's reported action probabilities match its sampled choices;
- the tabular learner converges on frequent keys, and the "blind" scheme is task-invariant;
- the tabular predictor survives pickling unchanged;
- perfect-model rollouts match the real environment;
- model rollouts refuse a privileged policy;
- replay keeps the actions and removes selection;
- the fixed-prefix collector keeps round 0's histories;
- the probe set is fixed and stratified;
- the exact predictor scores exactly zero error;
- a planted excess of 0, +0.7 or −1.3 nats is recovered;
- a resumed run equals an uninterrupted one;
- a resume with another configuration is refused;
- accumulate mode pools rounds;
- a model-rollout schedule runs;
- the metadata record the frozen module's hash;
- in a history-only loop the reference excess is zero in every round, and the decomposition holds;
- model rollouts can produce histories impossible in the real environment, and the diagnostic counts them.

### 6.2 Plugging in a language model

A language-model trainer implements `train(episodes, rng, ctx)`. It renders the episodes with B's frozen
`wf.research.house.data.render`, trains with B's `run.py` training function, and returns a predictor whose `p_success`
scores the two candidate replies. Collection and exact references stay on CPU.

The engineering cost is the policy. The greedy policy queries the predictor for six takes at each goal-directed step,
so a language-model predictor needs batched scoring inside collection. One alternative, to be decided in M2, is a
policy that queries a distilled table of the language model's predictions on the visited histories.

## 7. Toy demonstration (an infrastructure test, not a finding)

`scripts/research/W9_toy_demo.py` runs the six arms of section 2.4 with the tabular "aware" learner:

- generator LR9;
- 1,500 six-step episodes per round;
- 5 rounds;
- seeds 0 and 1;
- "fresh" data;
- 400 fixed probes.

It runs on a laptop CPU. Its outputs are under `runs_mock/W9_toy/` (not committed, as for every mock run), and the
summary is committed as `notes/research/W9_toy_infrastructure_test.json`, marked `"synthetic": true,
"infrastructure_test": true, "not_a_finding": true`.

It checks only that the machinery behaves as the identities require (section 7.1). Its other numbers are not
interpreted: the learner is a lookup table, the sizes are arbitrary, there are two seeds, and nothing was fixed in
advance.

### 7.1 Infrastructure checks from the toy run

(Filled in from the committed summary; see the JSON for every value.)

INFRA_CHECKS_PLACEHOLDER

## 8. Milestones

| Milestone | Content | Compute | Status |
|---|---|---|---|
| M0 | Specification (this note), infrastructure, CPU tests, toy demonstration | laptop CPU | done (this branch) |
| M1 | CPU theory and simulation, in four parts: (a) the exact-learner iterated map (the predictor set to its data's reference each round), with fixed points computed exactly for the history-only and privileged arms; (b) tabular learners over at least 20 seeds per arm, to measure the spread of E6 and check that the four primary contrasts are distinguishable at feasible sizes; (c) the exact reference for fixed-prefix data and a hybrid real/model collector; (d) a sensitivity simulation for the language-model version using B's seed-level variances (`B_postprocess.json`, archive) | laptop or ice-cpu | not started |
| M2 | Frozen design of a language-model pilot on OLMo-2-1B in the house: at most 2 arms (selected by the rule in section 9, not by M1 effect sizes), 3 rounds, 3 seeds, round 0 taken from B; independent methodological and implementation reviews; machine-checked gates | none until approved | not started |
| M3 | The pilot. Each round is one 1B LoRA run (B measured about 0.05 to 0.13 GPU-h per run) plus collection with batched predictor queries (not yet measured; to be measured in a smoke). For 2 arms × 3 seeds × 2 new rounds that is 12 training runs, about 1 to 2 GPU-h plus collection | GPU, only under section 9 | deferred |
| M4 | Main study: the four primary contrasts, seeds by M1/M3 precision, optionally 7B if B's 7B expansion shows a different fraction of excess learned | GPU | deferred |

## 9. Go/no-go rule for substantive runs

**The rule (owner, 2026-12-11).** W9 stays design and infrastructure only. Substantive iterated experiments run only if
two conditions both hold:

1. **Compute remains.** The coordinator releases GPU-hours to W9 from the unallocated pool. W9's cap is 0 until that
   happens, and W9 never reserves against another study's cap.
2. **The mechanism studies justify them.** The criteria below, each read through the named study's own pre-specified
   labels, never through an effect size chosen after the fact.

Nothing in W9 chains automatically from another study's result. Each criterion below is checked by a person (the
coordinator, then the owner) against the named results note, and the decision is recorded in this note before any
GPU job.

**Rule for every row.** "Not determined" anywhere in the table is treated as no-go for the GPU arms that depend on it.
CPU milestones M1(a) to M1(d) proceed regardless.

| Study | Go for W9 when its pre-specified reading is | Consequence for W9 | No-go when |
|---|---|---|---|
| W1 (B2, powered replication of B) | the clean information-structure contrast on settled probes (privileged minus replayed) is a determined difference | the privileged-arm iteration, and the selection contrast (primary contrast 2) with settled-probe quantities, enter the pilot | it is "no difference" within the margin: settled-probe selection is then not iterated, and only excess on unsettled probes is followed |
| W4 (SI2, objective-side remedies) | an objective-side intervention is read as removing excess while keeping legitimate use (its own label) | a remedy arm is added, testing whether the remedy's property holds across rounds (a remedy stable for one round may not be stable under a policy that uses it) | no remedy meets its own criterion: no remedy arm |
| W5 (cross-policy matrix) | a model trained on one policy's data shows a determined fidelity or excess gap on another policy's histories | the state-distribution channel exists, so the fixed-prefix contrast (primary contrast 3) and the support-driven learner channel enter the pilot | the gap is "no difference": the fixed-prefix arm is dropped |
| W6 (from-scratch symbolic transformer) | the platform learns the house dynamics to competence (its own gate) and reproduces the selection-induced excess from the training distribution alone | **preferred first substantive run:** the W9 loop on the from-scratch platform on ice-cpu, at no GPU cost, before any language-model round | the platform fails its competence gate: no change; the language-model route alone remains |
| W8 (functional planner) | a planner whose decisions the predictor demonstrably controls exists, with exposure by construction and a determined decision effect | W9's policy map uses W8's planner instead of the greedy rule, so that iteration acts through the deployed decision rule | the planner's decisions show "no difference" between task lines within its margin: iteration through that planner cannot amplify by selection, and W9 keeps only the model-generated arm |

**Further conditions before any GPU job.** All four must hold:

1. M1 has shown, by simulation at the planned size, that each primary contrast to be run has an expected standard
   error at most half of B's equivalence margin (0.125 nats).
2. The M2 design is frozen by annotated tag after the two independent reviews.
3. Its smoke run passes a machine-checked gate.
4. The work fits inside the compute released, with time limits that bound the worst case.

## 10. Threats and limitations

- **The house is small and synthetic.** Results there are boundary conditions of a controlled environment, not
  claims about ALFWorld agents or deployed systems.
- **The policy-improvement step is a choice.** The greedy rule with a threshold is one map from predictor to policy.
  Others (planning with rollouts, best-of-k) could change the fixed points. Any substantive design fixes the map before
  data.
- **"Fresh" and "accumulate" answer different questions.** Fresh data isolate the current policy's data. Accumulated
  data dilute later rounds. A main study names its mode in advance.
- **The tabular learner's key coarsens the history.** It ignores repeated looks. That is a deliberate capacity limit,
  but it means its errors are not those of a language model. The toy's numbers are not evidence about language models.
- **Rounds are not replicates.** Seeds are.
- **No claim of harm.** No claim of harm follows from likelihood shifts. E7 is the decision-level consequence measure.
- **No disentanglement claims.** None follow from these interventions.

## 11. What is not done

Not done:

- no GPU job;
- no reservation;
- no frozen tag;
- the exact reference for fixed-prefix data;
- the hybrid collector;
- the language-model trainer adapter;
- M1's simulations;
- a language-model competence gate.
