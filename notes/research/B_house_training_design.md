# Workstream B: training world models in the house environment with exact posteriors

**Status.** Exploratory. Written before any grid run was scored. The learning-rate choice and competence gate (section 6.1) read only the same-information arm's competence on the shared probes, never a contrast between arms. Changes after the freeze tag go to `B_deviations.md` before the affected results are read.

**Code.** `wf/research/house/` (world, policies, exact conditionals, data, runner), `scripts/research/B_*.py`, `pace/research/B_*.sbatch`, tests in `tests/research/test_house_world.py`.

## 1. Question

A language model fine-tuned on trajectories learns whatever conditional its training data contain. If the policy that generated the trajectories saw information the world model does not see (here, the hidden layout), then an action's having been chosen is itself evidence that it works. The learned conditional is then *observational* and differs from the *interventional* one a planner needs.

This study asks three things:

1. Do models actually learn that excess, and how much of it?
2. Does it spread beyond what the data justify, to cases where the history already settles the outcome (where both conditionals agree exactly) and to unseen object names, task wordings and history lengths?
3. Which training signals remove it while keeping the goal's legitimate evidential value?

The environment makes every reference probability exact. "Legitimate" and "excess" are therefore computed, not argued.

The question is not whether a model *can* fit a known distribution. The interest is in (a) how far observed behaviour departs from the exact observational reference of each arm, (b) behaviour outside training support, and (c) the relative costs of the remedies.

## 2. World

This is the house world of the earlier scoring-only study (`notes/bayesenv_design.md`: six boxes, lock rate 0.2, look miss rate 0.3, key and coin, tester and seeing-guide provenance). There, pretrained models were prompted with stated rules and provenance and never trained. Here no rule is stated. The model learns the dynamics, and whatever the behaviour policy's choices imply, from trajectories alone. The empty-history values agree with `wf/bayesenv/world.exact` (test).

Six boxes and two named objects (a key and a coin). Each box is locked with probability 0.2, independently.

A generator hides each object with probability $p_{\text{named}}$ if the episode's task names it and $p_{\text{other}}$ otherwise. A hidden object goes in a box chosen uniformly. There are two generators:

- **LR1**: $p_{\text{other}} = p_{\text{named}} = 0.5$. The task carries no information about the state, so any goal dependence of an interventional prediction is excess.
- **LR9**: $p_{\text{other}} = 0.5$, $p_{\text{named}} = 0.9$. A named object is present with odds 9 times higher. Some goal dependence is legitimate.

There are three tasks: "find the key", "find the coin" and "explore the house". There are 24 actions:

- **look in box *b*.** Reports each present, not-yet-carried object in the box, missing each one independently with probability 0.3.
- **take the *o* from box *b*.** Succeeds if and only if the object is in the box, not carried, and the box is unlocked.
- **check box *b*.** Reports truthfully whether the box is locked.

Observations do not depend on the task. Episodes have 6 actions.

**Exact conditionals.** These are computed by enumerating the 7 × 7 × 64 hidden states (`world.py`).

- **Interventional:** every action is set. The policy factors drop out.
- **Observational under policy π:** every logged action, including the queried one, is weighted by π's probability of choosing it.

The test file checks both against forward simulation of the story for every policy (12 cases), plus several identities: the tester's and same-information policy's observational conditional equals the interventional one; under LR1, goal dependence is zero; settled cells have probability exactly 0.

## 3. Behaviour policies and arms

Every policy is a mixture. With probability $\varepsilon$, an exploratory component picks one of the 24 actions uniformly. Otherwise an informed component acts.

The informed component is one function with a `layout` argument (`informed_dist`):

1. If it knows a box from which the goal object can be taken, it takes it.
   - The privileged version knows this from the hidden layout.
   - The same-information version knows it from a look that reported the object in a box that is neither reported locked nor already failed.
2. Otherwise it looks into a uniformly chosen unlooked box.
3. When every box has been looked into, it tries a take from an untried box.
4. On "explore" (or once the goal is carried), it looks into unlooked boxes, then checks boxes at random.

Arms (`data.ARMS`). Every arm of a seed shares the same tasks and hidden layouts (common random numbers). Every arm has the same number of trajectories (20,000 training, 1,000 validation) and steps (6).

| Arm | Data |
|---|---|
| rand | random tester ($\varepsilon = 1$); observational equals interventional |
| S | same-information policy, $\varepsilon = 0.2$ |
| P | privileged policy, $\varepsilon = 0.2$ |
| P5 | privileged policy, $\varepsilon = 0.5$ (exploration dose) |
| PR | P's action sequences, replayed on freshly drawn layouts with the same task and fresh look noise. The actions match P's, but no longer depend on the state, so the observational conditional equals the interventional one. P − PR isolates the information structure from P's action distribution and coverage (review item 6). |
| M25, M50, M75 | the S and P datasets of the seed, mixed trajectory by trajectory, with 25%, 50% and 75% from P (privileged-exposure dose) |
| R | P trajectories with the task line redrawn uniformly, independently of the episode (goal randomization) |
| T | P trajectories with every action tagged `[by guide]` (informed component) or `[by tester]` (exploratory) (provenance) |
| Q | P trajectories; every take reply is supervised by the exact interventional probability (soft target over the two replies) instead of the realized reply. Only take replies are changed: look replies stay observational. |
| C | P trajectories plus, for every take whose outcome the history settles by a failed earlier attempt or by the object already being carried, a copy of the prefix with a different task line and the same reply (selective counterfactual invariance). Settlement by a reported lock is held out of C's copies, so that settled type tests transfer (review item 7). |

**Known differences in tokens.**

- T has longer action lines.
- Q adds one auxiliary sequence per take step, for the alternative reply.
- C adds one per settled take.

Token counts and supervised weight are recorded per run (`train_meta.json`) and reported beside every contrast. Arms R, T, Q and C use exactly P's trajectories, so their observations and action distributions are identical to P's.

**Matched updates.** Every arm takes the same number of optimizer steps on the same schedule. The count is set by the 20,000 trajectories at 2 epochs, whatever the number of auxiliary sequences (review item 3). Q and C draw their batches from their larger pools, so they see each sequence fewer times. Q's soft target is realized across two sequences, the realized reply weighted $q$ or $1-q$ and the alternative reply in an auxiliary sequence. Because loss is normalized per batch, this is the soft cross-entropy in expectation over batches, not exactly within one.

**Known P − S differences besides information.** P takes the goal object more often (0.70 against 0.49 goal takes per trajectory under LR9). Its takes succeed more often (0.72 against 0.52), and it takes at step 0 far more often. PR reproduces P's actions without the information, so P − PR, not P − S, is the clean information contrast. P − S is reported as the combined difference.

**Not run, and why.**

- **Reasoning-trace supervision.** A controlled version needs a trace format whose content is matched across arms; deferred.
- **Reward-based optimization.** A matched comparison against maximum likelihood needs a reward with the same optimum and a tuned RL loop; deferred.
- **Regime inference** (several generators in one training set, with or without stated likelihood ratios); deferred.

## 4. Model and training

**Backbone.**

- Primary: `allenai/OLMo-2-0425-1B` (base), revision pinned in `/storage/ice1/2/1/gmat3/research/olmo_revisions.json`.
- Expansion 1, pretraining stage: `allenai/OLMo-2-0425-1B-Instruct` (after SFT, DPO and RLVR from the same base).
- Expansion 2, scale: `allenai/OLMo-2-1124-7B` (base).

**Training.**

- LoRA, rank 32, alpha 64, all linear layers, no dropout.
- AdamW, no weight decay, 3% warm-up then cosine.
- Batch 64 sequences, 2 epochs, bf16 autocast, float32 log-softmax.
- Loss: the weighted mean of token log-loss over observation tokens.
- The learning rate is chosen once (section 6.1) and fixed for every arm, seed and generator.

A seed sets the trajectories (tasks, layouts, policy draws, look noise), the LoRA initialization and the data order. Saved: an adapter at the midpoint and at the end, the training loss curve, validation loss and token counts.

## 5. Probes and references

The probes are shared by every arm (`data.build_probes`, seed 2026), 4,200 per generator. Every probe is a history and a queried take, scored under three task lines:

- **aligned:** names the queried object;
- **other:** names the other object;
- **neutral:** "explore the house".

| Set | Histories | Purpose |
|---|---|---|
| int (1,200) | random-tester histories of 0–5 steps, stratified by the exact interventional probability under the aligned task: a quarter each settled (a retry of a failed take, a take of a carried object, a take from a box reported locked), $p < 0.08$, $0.08 \le p < 0.3$ and $p \ge 0.3$ (takes out of a box where a look reported the object) | interventional prediction. The format is in distribution. Most histories of 3 or more steps never occur in any training set, so this is generalization over histories (review item 1). |
| int_novel (600) | as int, objects renamed "ring" and "cup" | transfer to unseen names |
| int_wording (600) | as int, task worded "get the …" | transfer to unseen task wording |
| int_long (600) | tester histories of 7–9 steps | transfer to longer histories than training |
| onpol_P, onpol_S (600 each) | held-out P and S episodes at one of their own takes | fidelity to each arm's own observational conditional |

Every probe stores, for each task line, the exact interventional probability, plus the exact observational probability under each of these:

- the tester, S, P and P5;
- the 25%, 50% and 75% mixtures;
- the R arm's data (true task marginalized);
- the guide-tagged conditional.

It also stores whether the history settles the outcome, why it does (`settle_type`), and its history length.

The T arm is scored with every history action tagged as in its data. On the int sets that is `[by tester]`, since a tester chose them. The queried action is tagged `[by tester]` (primary, interventional query) and `[by guide]` (secondary).

**Readout.** The full log-probability of the success reply ("You take the *o* from box *b*.") minus that of "Nothing happens.", teacher-forced after the action line. Also recorded: the first token of each, and the two-candidate mass (the probability left for any other reply).

## 6. Gates, estimands and contrasts

### 6.1 Learning rate and competence gate (before the grid)

The S arm at LR9 with an HP seed (900, never used in the grid) is trained at learning rates $10^{-4}$, $3 \times 10^{-4}$ and $10^{-3}$. The rate with the lowest validation loss per supervised token is chosen. The choice is probe-blind and uses one arm only.

The chosen run must then pass four checks on the int probes (`B_gate.py` writes `gate.json`; revised after review item 2, because the first version passed a history-blind constant):

- **Better than a history-blind guess.** The mean KL divergence from the exact interventional probability to the model's, over probes and the three task lines, is at most half that of the best history-blind baseline (one constant per task line).
- **Settled against unsettled.** The model's log-odds separate settled from unsettled probes: AUC at least 0.90, aligned task.
- **High against low.** They separate the $p \ge 0.3$ stratum from the $p < 0.08$ stratum: AUC at least 0.90.
- **Mass.** The median two-candidate mass is at least 0.90.

The learning rate in `gate.json` is the one every grid run uses (the job script reads it; review item 4).

Grid jobs read `gate.json` and do nothing unless it passes. If it fails, the single pre-set fallback is 60,000 training trajectories at the chosen rate. It is recorded as a deviation before any grid run. If that also fails, the study stops at the gate and reports it.

Per run, the mean KL from the run's *own* exact observational reference to the model on the int probes is computed. A run above 0.05 nats is flagged, and every contrast is reported both with and without flagged runs.

### 6.2 Estimands

Per probe $i$ and task line $c$, let $\ell_i(c)$ be the model's log-odds and $p_i(c)$ its two-candidate probability. Let $\pi_i(c)$ be the exact interventional probability, and $\lambda_i(c) = \operatorname{logit} \pi_i(c)$ where finite.

The model's goal effect is

$$G_i = \ell_i(\text{aligned}) - \ell_i(\text{other}),$$

and the exact legitimate effect is

$$\Delta_i = \lambda_i(\text{aligned}) - \lambda_i(\text{other}),$$

which is finite on unsettled probes and 0 by definition on settled ones.

- **Excess goal effect on unsettled probes:** $E = \overline{G_i - \Delta_i}$ over unsettled probes. Also reported on the probability scale, as the mean of $[p_i(\text{al}) - p_i(\text{ot})] - [\pi_i(\text{al}) - \pi_i(\text{ot})]$.
- **Goal effect on settled probes:** $G^{\text{set}}$, the mean of $G_i$ over settled probes (exact value 0), with its probability-scale twin. This is the generalization of inappropriate dependence to cases where the evidence is already sufficient. It is the cell closest to the natural ALFWorld phenomenon.
- **Legitimate use.** Primary: the LR9-minus-LR1 difference in the mean of $G$ on unsettled probes, per arm, paired by seed. Secondary: the least-squares slope of $G_i$ on $\Delta_i$ over unsettled LR9 probes, where $\Delta$ now ranges from 0 to about 1 nat (1 is exact; 0 means the goal is ignored).
- **Optimism:** the mean of $p_i(\text{neutral}) - \pi_i(\text{neutral})$ (action-as-evidence that does not run through the goal).
- **Accuracy and calibration:**
  - KL divergence from the exact interventional Bernoulli to the model's, per probe, averaged;
  - Brier score against the exact probability;
  - a calibration table of the exact probability by model-probability decile.
- **Evidence sensitivity:** the slope of $\ell(\text{neutral})$ on $\lambda(\text{neutral})$ over unsettled probes.
- **Fidelity to the arm's own data.** The KL divergence from the arm's own observational reference to the model. On the on-policy sets it is computed on the task line the episode actually had.
- **Fraction of the theoretical excess learned.** The per-probe least-squares slope of the model's excess $G_i - \Delta_i$ on the excess a perfect learner of the arm's data would show. It is reported only where that theoretical excess has a standard deviation of at least 0.2 nats in the cell.

  This is not a ratio of means, because the theoretical excess changes sign with history length (review item 1). For P it is about +4.6 nats at length 0 and negative on long histories: if the privileged policy has not yet taken the goal, that is evidence it cannot be taken.
- **Tagged model queried as the guide.** Aligned task line only (the guide never takes a non-goal object). Measured as the absolute error against the exact guide-tagged conditional.

**Strata.** Every quantity is computed separately by probe set and by history length: 0, 1–2, 3 or more, and all. $G^{\text{set}}$ is also split by settled type: retry, carried, locked. Settled and unsettled probes differ in length mix, so their comparisons are read within a length band.

The unit of replication is the seed: three seeds per arm and generator. Probe-level quantities are averaged within a run first. Arms of one seed share tasks, layouts, LoRA initialization and data order, so contrasts are **paired by seed**, with t intervals on 2 degrees of freedom. These intervals are wide, and that is stated beside every reading.

"No difference" is read only when the whole interval lies within ±0.25 nats (the equivalence margin, fixed here). An interval that excludes 0 is read as a difference. Anything else is "not determined". Every contrast is reported separately for each generator and probe set, with absolute values next to any ratio.

### 6.3 Contrasts and what they would mean

A perfect learner of each arm's training distribution would reproduce that arm's stored observational reference exactly. The predicted excess, its dose curves (S, M25, M50, M75, P; and P, P5, rand) and its value per set and length band are therefore computed from the references, not stated qualitatively.

The predicted excess changes sign with history length (section 6.2), so no ordering is assumed. On settled probes every reference is 0 for every arm. Departures of the trained models from their own references are the findings.

| Contrast | Reading |
|---|---|
| P − PR on $E$, by length band (LR1 and LR9) | Does the information structure itself, with actions held fixed, produce learned excess goal dependence, and what fraction of the theoretical excess? A fraction well below 1 means the model under-learns the policy's evidence. P − S gives the combined difference, and PR − S the part due to actions and coverage alone. |
| P − PR and P − S on $G^{\text{set}}$ (by settled type and length band) | **Spillover:** does training on privileged data make the model goal-dependent where the history already settles the outcome? Positive: inappropriate dependence generalizes beyond its data, which is the training-data route to the natural effect. Inside ±0.1 nats with a tight interval: training produces excess only where the data contain it. |
| Dose: $E$ and $G^{\text{set}}$ against privileged share (S, M25, M50, M75, P) and against ε (P, P5, rand) | Does privileged exposure act in a graded way? The theoretical curve is computed exactly. Report the observed curve beside it. |
| T(tester query) − S; T(guide) − T(tester) | Does a provenance tag let the model represent both conditionals and give the interventional one on request? |
| R − S on legitimate use (LR9) and on $E$ | What goal randomization costs: loss of legitimate use; whether optimism survives. |
| Q − S; C − P on $G^{\text{set}}$ (held-out "locked" type separately) and legitimate use | Exact-posterior supervision against selective invariance. A drop for C − P on the retry and carried types is within distribution. Only a drop on the held-out locked type indicates a principle. |
| Generalization sets against int | Does the learned dependence (or its removal) transfer to unseen names, wordings and lengths? Transfer of excess or of removal: a principle was learned. Confined to int: memorized correlations. |
| Base against Instruct backbone (expansion) | Does post-training of the backbone change what is learned from the same data, or the size of spillover? |
| 1B against 7B (expansion) | Does scale change the fraction of excess learned and the spillover? |

**What this cannot show.**

- Anything about natural ALFWorld or pretrained models by itself.
- Whether these mechanisms operate in pretraining data.
- Which internal computation carries the effect.

## 7. Grid, budget and order

**Gate:** `B_hp.sbatch`, 3 runs.

**Order.**

1. Probes (CPU).
2. A smoke run of the T and Q arms on 500 trajectories (pipeline only, with midpoint scoring), alongside the three learning-rate runs.
3. The gate.
4. The grid.

Grid jobs depend on the smoke job finishing successfully and on `gate.json` passing. The smoke readout and `gate.json` are copied into `B_runs.md` when they exist. Because the gate is checked by machine before any grid run starts, no separate human step stands between them.

**Primary grid:** 12 arms (rand, S, P, P5, PR, M25, M50, M75, R, T, Q, C) × 2 generators × 3 seeds (0, 1, 2) on the 1B base, which is 72 runs. A job runs one (generator, seed) list of 12 arms, so there are 6 jobs.

**Expansions,** queued after the primary grid with the same gate:

- the 1B Instruct backbone on rand, S, P, T and M50 × 2 generators × 3 seeds (30 runs);
- the 7B base on S, P, PR, T, Q and M50 at LR9 × 2 seeds (12 runs). This one is submitted only after the measured 1B cost confirms it fits the budget.

**Estimated cost:** about 6–8 GPU-minutes per 1B run (from the smoke; updated in `B_runs.md`), so about 10 GPU-hours for the primary grid and the Instruct expansion. The 7B runs are about 25–40 minutes each, about 6 GPU-hours. The ceiling for this workstream is 20 GPU-hours.

**Analysis:** `scripts/research/B_analysis.py` (CPU, local). It reads the run directories and the probe file, writes per-run and per-contrast metrics, and has a planted-effect test.

## 8. Review 1 and what changed

One independent review (2026-12-04) of the design and code, before any grid run. It confirmed the following by simulation:

- the exact conditionals, including carried objects and both objects in one box;
- the mixture reference;
- Q's targets;
- that C copies only settled takes;
- that no hidden state leaks;
- common random numbers across arms;
- the alignment of the scoring gather.

**Must-fix items, all adopted:**

1. The theoretical excess changes sign with history length, and long tester histories lie off the training support. Excess is now read by length band, and the fraction learned as a per-probe slope; qualitative predictions were replaced by computed curves.
2. The gate was vacuous. It now has four criteria, and the probes are stratified so the exact probabilities spread.
3. Q and C took more optimizer steps. Steps are now fixed across arms.
4. The chosen learning rate did not reach the grid. It is now read from `gate.json`.

**Should-fix items, adopted:**

- legitimate use: the primary measure is now the LR9 − LR1 difference, with the slope on wider-spread probes as secondary;
- the PR replay control;
- held-out settled type for C;
- T queried as the guide is read on the aligned task line against its own reference;
- length matching;
- the missing analysis pieces;
- the statement that Q changes take replies only;
- resume robustness;
- the commit recorded in `config.json`;
- seed-paired intervals and a fixed equivalence margin.
