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
| M25, M50, M75 | the S and P datasets of the seed, mixed trajectory by trajectory, with 25%, 50% and 75% from P (privileged-exposure dose) |
| R | P trajectories with the task line redrawn uniformly, independently of the episode (goal randomization) |
| T | P trajectories with every action tagged `[by guide]` (informed component) or `[by tester]` (exploratory) (provenance) |
| Q | P trajectories; every take reply is supervised by the exact interventional probability (soft target over the two replies) instead of the realized reply (exact-posterior supervision) |
| C | P trajectories plus, for every take whose outcome the history settles, a copy of the prefix with a different task line and the same reply (selective counterfactual invariance) |

**Known differences in tokens.**

- T has longer action lines.
- Q adds one auxiliary sequence per take step, for the alternative reply.
- C adds one per settled take.

Token counts and supervised weight are recorded per run (`train_meta.json`) and reported beside every contrast. Arms R, T, Q and C use exactly P's trajectories, so their observations and action distributions are identical to P's.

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
| int (1,200) | random-tester histories of 0–5 steps; a third are settled (a retry of a failed take, or a take from a box reported locked) | interventional prediction, in distribution |
| int_novel (600) | as int, objects renamed "ring" and "cup" | transfer to unseen names |
| int_wording (600) | as int, task worded "get the …" | transfer to unseen task wording |
| int_long (600) | tester histories of 7–9 steps | transfer to longer histories than training |
| onpol_P, onpol_S (600 each) | held-out P and S episodes at one of their own takes | fidelity to each arm's own observational conditional |

Every probe stores, for each task line, the exact interventional probability and the exact observational probability under the tester, S, P, P5 and the 25/50/75% mixtures. It also stores whether the history settles the outcome.

The T arm is scored with every history action tagged as in its data. On the int sets that is `[by tester]`, since a tester chose them. The queried action is tagged `[by tester]` (primary, interventional query) and `[by guide]` (secondary).

**Readout.** The full log-probability of the success reply ("You take the *o* from box *b*.") minus that of "Nothing happens.", teacher-forced after the action line. Also recorded: the first token of each, and the two-candidate mass (the probability left for any other reply).

## 6. Gates, estimands and contrasts

### 6.1 Learning rate and competence gate (before the grid)

The S arm at LR9 with an HP seed (900, never used in the grid) is trained at learning rates $10^{-4}$, $3 \times 10^{-4}$ and $10^{-3}$. The rate with the lowest validation loss per supervised token is chosen. The choice is probe-blind and uses one arm only.

The chosen run must then pass three checks on the int probes under the aligned task line (`B_gate.py` writes `gate.json`):

- the mean absolute difference between the model's two-candidate probability and the exact interventional probability on unsettled probes is at most 0.10;
- the mean model probability on settled probes (exact value 0) is at most 0.10;
- the median two-candidate mass is at least 0.90.

Grid jobs read `gate.json` and do nothing unless it passes. If it fails, the single pre-set fallback is 60,000 training trajectories at the chosen rate. It is recorded as a deviation before any grid run. If that also fails, the study stops at the gate and reports it.

Per run, the same three numbers are computed against the run's *own* exact observational reference. A run that fails them is reported, and every contrast is shown with and without it.

### 6.2 Estimands

Per probe $i$ and task line $c$, let $\ell_i(c)$ be the model's log-odds and $p_i(c)$ its two-candidate probability. Let $\pi_i(c)$ be the exact interventional probability, and $\lambda_i(c) = \operatorname{logit} \pi_i(c)$ where finite.

The model's goal effect is

$$G_i = \ell_i(\text{aligned}) - \ell_i(\text{other}),$$

and the exact legitimate effect is

$$\Delta_i = \lambda_i(\text{aligned}) - \lambda_i(\text{other}),$$

which is finite on unsettled probes and 0 by definition on settled ones.

- **Excess goal effect on unsettled probes:** $E = \overline{G_i - \Delta_i}$ over unsettled probes. Also reported on the probability scale, as the mean of $[p_i(\text{al}) - p_i(\text{ot})] - [\pi_i(\text{al}) - \pi_i(\text{ot})]$.
- **Goal effect on settled probes:** $G^{\text{set}}$, the mean of $G_i$ over settled probes (exact value 0), with its probability-scale twin. This is the generalization of inappropriate dependence to cases where the evidence is already sufficient. It is the cell closest to the natural ALFWorld phenomenon.
- **Legitimate use:** the least-squares slope of $G_i$ on $\Delta_i$ over unsettled LR9 probes (1 is exact; 0 means the goal is ignored), and the LR9-minus-LR1 difference in the mean of $G$.
- **Optimism:** the mean of $p_i(\text{neutral}) - \pi_i(\text{neutral})$ (action-as-evidence that does not run through the goal).
- **Accuracy and calibration:**
  - KL divergence from the exact interventional Bernoulli to the model's, per probe, averaged;
  - Brier score against the exact probability;
  - a calibration table of the exact probability by model-probability decile.
- **Evidence sensitivity:** the slope of $\ell(\text{neutral})$ on $\lambda(\text{neutral})$ over unsettled probes.
- **Fidelity to the arm's own data:** the same quantities with the arm's observational reference in place of $\pi$, plus **the fraction of the theoretical excess learned**. That fraction is $E$ divided by the excess a perfect learner of that arm's data would show, computed from the stored observational references, and reported only where that denominator exceeds 0.2 nats.

The unit of replication is the seed: three seeds per arm and generator. Probe-level quantities are averaged within a run first. Contrasts are differences between arm means, with t intervals over seeds, so each one rests on 3 against 3 runs. Every contrast is reported separately for each generator and probe set, with absolute values next to any ratio.

### 6.3 Contrasts and what they would mean

A perfect learner of each arm's training distribution predicts the following.

- **rand and S:** $E = 0$ and $G^{\text{set}} = 0$.
- **P:** $E > 0$ by an exactly computable amount, and $G^{\text{set}} = 0$.
- **P5 and the mixtures:** $E$ ordered by exposure.
- **R:** $G = 0$ everywhere, including legitimate use, with optimism above zero.
- **T, queried as a tester:** equal to the interventional reference.
- **Q:** equal to the interventional reference.
- **C:** $G^{\text{set}} = 0$ and $E$ as in P.

Departures from these predictions are the findings.

| Contrast | Reading |
|---|---|
| P − S on $E$ (LR1 and LR9) | Does the information structure of the data produce learned excess goal dependence, and what fraction of the theoretical excess? A fraction well below 1 means the model under-learns the policy's evidence. |
| P − S on $G^{\text{set}}$ | **Spillover:** does training on privileged data make the model goal-dependent where the history already settles the outcome? Positive: inappropriate dependence generalizes beyond its data, which is the training-data route to the natural effect. Inside ±0.1 nats with a tight interval: training produces excess only where the data contain it. |
| Dose: $E$ and $G^{\text{set}}$ against privileged share (S, M25, M50, M75, P) and against ε (P, P5, rand) | Does privileged exposure act in a graded way? The theoretical curve is computed exactly. Report the observed curve beside it. |
| T(tester query) − S; T(guide) − T(tester) | Does a provenance tag let the model represent both conditionals and give the interventional one on request? |
| R − S on legitimate use (LR9) and on $E$ | What goal randomization costs: loss of legitimate use; whether optimism survives. |
| Q − S; C − P on $G^{\text{set}}$ and legitimate use | Exact-posterior supervision against selective invariance. |
| Generalization sets against int | Does the learned dependence (or its removal) transfer to unseen names, wordings and lengths? Transfer of excess or of removal: a principle was learned. Confined to int: memorized correlations. |
| Base against Instruct backbone (expansion) | Does post-training of the backbone change what is learned from the same data, or the size of spillover? |
| 1B against 7B (expansion) | Does scale change the fraction of excess learned and the spillover? |

**What this cannot show.**

- Anything about natural ALFWorld or pretrained models by itself.
- Whether these mechanisms operate in pretraining data.
- Which internal computation carries the effect.

## 7. Grid, budget and order

**Gate:** `B_hp.sbatch`, 3 runs.

**Primary grid:** 11 arms (rand, S, P, P5, M25, M50, M75, R, T, Q, C) × 2 generators × 3 seeds (0, 1, 2) on the 1B base, which is 66 runs. A job runs one (generator, seed) list of 11 arms, so there are 6 jobs.

**Expansions,** queued after the primary grid with the same gate:

- the 1B Instruct backbone on rand, S, P, T and M50 × 2 generators × 3 seeds (30 runs);
- the 7B base on S, P, T, Q and M50 at LR9 × 2 seeds (10 runs).

**Estimated cost:** about 6–8 GPU-minutes per 1B run (from the smoke; updated in `B_runs.md`), so about 10 GPU-hours for the primary grid and the Instruct expansion. The 7B runs are about 25–40 minutes each, about 6 GPU-hours. The ceiling for this workstream is 20 GPU-hours.

**Analysis:** `scripts/research/B_analysis.py` (CPU, local). It reads the run directories and the probe file, writes per-run and per-contrast metrics, and has a planted-effect test.
