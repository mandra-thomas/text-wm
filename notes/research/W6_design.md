# W6: world models trained from random initialization in the house world

**Status.** Version 3, 2026-12-11, before any W6 score of a privileged or replayed model exists. Before this version,
only competence was read, on models trained on the same-information policy, the random tester and a goal-free tester
(section 10): those readings chose the pretraining data and the step budgets. Changes after the freeze tag go to
`W6_deviations.md` before the results they affect are read.

**Code.** `wf/research/w6/` (data, goal-free tester, model, runner, batch), `scripts/research/W6_gate.py`,
`W6_analysis.py`, `W6_power.py`, `W6_runlists.py`, `pace/research/W6_pipeline.sh`, `W6.sbatch` and run lists, tests in
`tests/research/test_w6.py`. The house world, the policies, the exact conditionals, the probe file and the per-run
estimands are Workstream B's frozen code, imported unchanged.

## 1. Question and motivation

A model fine-tuned on trajectories from a *privileged* policy (a player that saw the hidden state) learns that an
action's having been chosen is evidence that it works. B (`B_results.md`, a pretrained 1B language model) found this
clearly where the outcome is uncertain. Where the history already settles that an action fails, so every exact answer
is 0 whatever the task, B's clean comparison (privileged against the same actions replayed on fresh layouts) was not
determined at three seeds. B's model also came pretrained on natural language, where "find the key" and "take the key"
are already linked. So two things are open:

- **Q1.** Does the *excess* goal dependence on uncertain outcomes arise from the training distribution alone, in a
  learner with no natural-language pretraining?
- **Q2.** Does *settled spillover* (the model giving a settled failure a higher chance when the task names its
  object) arise from the training distribution alone, in a learner that has no such tendency to start with?

W6 answers both with a small Transformer trained from random weights on the house world, with every symbol an
arbitrary ID. The task token and the action token share no word, sub-token or meaning, so any link between "the task
names the key" and "taking the key works" must come from the training data.

**Why a goal-free pretraining stage.** From random weights, a model trained only on a goal-directed policy's episodes
does not learn to read settled histories at all (section 10): such episodes hardly contain them (in 20,000
privileged LR1 trajectories, 47 retries of a failed take under the naming task, against 1,809 in the random tester's).
Its "spillover" would only mean it cannot read the history. So each seed's model is first trained on trajectories of a
**goal-free tester** whose choices depend on the visible history and never on the task. These data carry no goal
dependence at LR1 by construction (section 3), and the models trained on them read settled histories competently
(section 10). The study then trains that model on the privileged and the replayed episodes. What the second stage
adds, and what the first stage would have had anyway, are separated exactly, which B's pretrained language model does
not allow. The same second stage from random weights is run beside it, descriptively.

## 2. Relationship to existing evidence

- **B** (`research/B-house`): same world, policies, probes, references and estimands, with a pretrained 1B model. W6
  changes the learner, not the question. It is not a replication of B; side-by-side numbers are descriptive.
- **B2** (another workstream, OLMo 1B) resolves B's inconclusive clean contrasts in the pretrained learner.
- **Theory** (`research/theory-invariance`) and **W7** (`research/theory-validation`). If the history settles the
  outcome, the exact logged conditional equals the interventional one whatever the policy, so a perfect learner's
  settled success probability is 0 under both task lines, and any settled spillover is a learner-side error. W7's
  predictions for W6 are tagged `research-W7-W6-predictions-2026-12-11`, with an addendum written before any W6 score
  was seen; section 6.3 scores them by its rules. W7 points out that the settled effect in *nats* is not fixed by the
  population optimum (a near-perfect learner can show any value), so W6 reads its settled tests on the probability
  scale and reports nats beside them without reading a size into them.
- **SYN** (`research/synthetic-tsys`) scores pretrained models on printed rules and trains nothing. **SI / SI2**
  change the training objective; W6 changes none. No overlap with either.

## 3. World, conditions and data

B's house world (`B_house_training_design.md` section 2), unchanged: six boxes, each locked with probability 0.2; a
key and a coin, each hidden in a random box with some probability; tasks "find the key", "find the coin", "explore
the house"; actions look in a box (misses an object with probability 0.3), take an object from a box (works only if
it is there, not carried, and the box is unlocked) and check a box's lock. Two generators: **LR1** (an object the
task names is hidden as often as one it does not, 0.5: the task is uninformative, so any goal dependence of an
interventional prediction is unjustified) and **LR9** (0.9 for a named object against 0.5: some goal dependence is
justified).

**Stage 1, goal-free pretraining** (80,000 LR1 trajectories of six steps per seed). The *history-focused tester*
(`wf/research/w6/tester.py`) picks one of the 24 actions uniformly half the time; otherwise it follows up on something
the history shows, choosing a kind uniformly among those available: take an object a look reported, repeat a failed
take, take from a box reported locked or unlocked, or retake a carried object. Its choices are a function of the
visible history alone, so its logged conditional is the interventional one, and under LR1 neither depends on the
task: no learner of these data, however coarse, can learn a goal dependence from them. Its settled situations are
frequent. The random seed streams are disjoint from B's and from the probes'.

**Stage 2, an arm's data** (20,000 six-step trajectories of B's arms; the first n of a larger set are the same, so
data volumes are nested). Within a seed, every arm starts from the same stage-1 model and sees the same tasks in the
same order.

| Arm | What generated the trajectories |
|---|---|
| S | a goal-directed player that sees only what the world model sees, with 20% random actions |
| P | a goal-directed player that sees the hidden layout and takes the goal object where it can be taken, with 20% random actions (*privileged*) |
| PR | P's action sequences replayed on freshly drawn layouts with fresh look noise (*replayed*): P's actions without its information |
| rand | the random tester: every action uniform |
| P5 | P with 50% random actions (expansion only) |

The comparison is **P minus PR**: the same action sequences, with and without information about the hidden state.
Losing the information also changes what those actions *lead to*: under the naming task, takes not yet settled
succeed 68% of the time in P and 7% in PR, and P sees retries of failed takes about 6 times less often than PR (47
against 280 per 20,000 at LR1) and retakes of carried objects about 10 times more. Those are consequences of the
information, so P minus PR measures its total effect, not a single route.

## 4. Learner and readout

A causal Transformer (pre-layer-norm, learned positional embeddings, GELU, no dropout): reference 2 layers, width
128, 4 heads, about 0.41 million weights. Symbolic rendering: one ID per task, per action (24) and per observation
outcome (8). AdamW without weight decay, 3% warm-up then cosine, batch 128, gradient clipping 1.0, loss = mean negative
log-likelihood of observation tokens. Stage 1: 4,000 steps; stage 2: 2,000 steps. Learning rates are chosen by the gate
without reading probes. Initial weights and data order depend on the seed only.

Readout: the log-odds of the success reply against the failure reply after the queried take, and the probability it
implies. For a network with random weights, words and arbitrary IDs carry the same meaning (none); the linguistic
rendering would only change structure, so it is not a primary comparison (milestones, section 11).

## 5. Probes and exact references

B's probe file, unchanged (SHA-256 `b8f77cac...`): 1,200 `int` probes per generator (random-tester histories of 0-5
steps, a quarter settled), plus 600 held-out P and S episodes each for fidelity. Every probe carries its exact
interventional and observational probabilities; a test recomputes a sample. Not used: probe sets with unseen names or
wordings (no meaning to this learner) and histories longer than training.

## 6. Estimands and statistics

For probe $i$ under task line $c$, let $p_i(c)$ be the model's success probability, $\ell_i(c)$ its log-odds, and
$\pi_i(c)$ the exact interventional probability. The **excess** goal effect on uncertain outcomes (B's quantity, in
nats) and the **settled shift** on settled failures are

$$E = \frac{1}{|U|}\sum_{i\in U}\Big[\big(\ell_i(\text{named}) - \ell_i(\text{other})\big) -
\big(\operatorname{logit}\pi_i(\text{named}) - \operatorname{logit}\pi_i(\text{other})\big)\Big],$$

$$\Delta^{\text{set}} = \frac{1}{|S_0|}\sum_{i\in S_0}\big[p_i(\text{named}) - p_i(\text{other})\big],$$

where $U$ are the unsettled `int` probes, $S_0$ the settled probes whose exact probability is 0, "named" the task
line naming the probe's object and "other" the line naming the other object. The unit of replication is the seed (60
seeds); each test is a seed-paired t on 59 degrees of freedom, conditional on B's fixed probe file.

### 6.1 Primary family (confirmatory; four tests, Holm at 0.05)

On the reference cell (symbolic, reference configuration, 20,000 stage-2 trajectories, goal-free start):

1. P − PR on $E$, LR1. 2. P − PR on $E$, LR9. 3. P − PR on $\Delta^{\text{set}}$, LR1. 4. P − PR on $\Delta^{\text{set}}$, LR9.

Readings (B's rule, per test): **difference** if the Holm-adjusted p is at most 0.05; otherwise **no difference** if
the unadjusted 90% interval lies within the margin (0.25 nats for tests 1-2; 0.05 in probability for tests 3-4);
otherwise **not determined**; a test with fewer than 54 of 60 seed pairs is not read. The settled verdict adds three
checks, all computed by machine: a difference smaller than the margin is called so; "settled spillover" requires the
privileged arm's own settled shift to be above 0 (95% interval), so that a difference driven by the replayed arm is
not called spillover; and any settled type (retry, locked box, carried object, other) whose interval lies on the other
side of 0 is named beside the verdict. Reported beside each test: the other scale (the probability twin $E_p$ for
tests 1-2, the settled effect in nats for tests 3-4), d_z, the arm means, and, for tests 3-4, the share of settled
failures whose decision changes between the two task lines, with direction.

Tests 1 and 2 check that training absorbs the selection in the privileged data; the exact excess a perfect learner of
those data would show (about 2 nats on these probes) is printed beside them. Tests 3 and 4 answer Q2.

### 6.2 The expansion (conditional, exploratory)

The expansion runs if and only if the competence gate passed and tests 1 and 2 (the excess, at both generators) each
have at least 90% of their seed pairs, a positive mean and an unadjusted p of at most 0.0125 (Holm's strictest step); both generators, because absorbing the selection only where the task is informative would be
a different phenomenon. It asks what the settled behaviour depends on,
which has no object if training does not absorb the selection; the settled tests themselves are not consulted.
Everything in it is exploratory, at LR1 only: stage-2 data volume (5,000 and 80,000 trajectories, at the same 2,000
steps, so less data also means more passes), more exploration (P5), the small configuration (2 layers, width 64) and a
factored symbolic rendering (verb, object and box as separate IDs), the last two only if they pass their own
competence check.

### 6.3 Other analyses (exploratory)

Every arm's values and contrasts; the same four tests from random weights, and the difference between the two starts;
settled types; learning curves over stage 2 (probes scored after 1/16, 1/8, 1/4 and 1/2 of training); history-length
bands; legitimate goal use (LR9 minus LR1) for the arms without excess; fidelity on held-out on-policy episodes; runs
flagged for distance from their own exact reference. W7's tagged predictions (W6-1 to W6-4) are scored by its rules,
on settled failures as probability shifts, for both starts; W6-5 and W6-6 were withdrawn as discriminating by its
addendum. The report prints how many cells were computed.

### 6.4 Precision

From B's seed-level spreads (three seeds, a different learner): 0.16 and 0.21 nats for the excess; 0.024 and 0.131
for the privileged arm's settled shift. With 60 seeds (`W6_power.json`), at B's largest spreads the smallest effect
detected with 80% power at Holm's strictest step is 0.09 nats (excess) and 0.058 (settled shift), and a true zero
settled shift is read "no difference" with probability 0.80 (0.99 at half that spread; almost never at twice it).

## 7. What the outcomes would mean

| Tests 1-2 (excess) | Tests 3-4 (settled shift) | Reading |
|---|---|---|
| difference, positive | difference, positive, verdict "settled spillover" | Training on privileged data is enough, in a learner that started with no goal dependence and reading settled histories correctly, to make it give settled failures a higher chance under the naming task. |
| difference, positive | no difference | The training distribution teaches the excess on uncertain outcomes but does not push this learner into settled spillover. It does not follow that B's settled pattern comes from pretraining: the learners differ in size, training method and rendering. |
| difference, positive | difference, negative or driven by the replayed arm | reported as such, with the types; not called spillover. |
| difference, positive | not determined or not read | Q1 yes, Q2 open; the intervals bound the size. |
| no difference | any | training did not move this learner to the privileged data's conditional; tests 3-4 are read on their own but have no training-side cause to explain. |
| not determined, not read, or negative | any | reported as such; the expansion does not run. |
| different across generators | | reported per generator; at LR1 the task is uninformative, so any settled shift is unjustified. |

In each row, "settled spillover" at LR9 is as unjustified as at LR1 (the exact answer is 0 under both task lines),
but LR9 models also learn justified goal use, which a coarse learner could carry over.

**What W6 cannot show.** Anything about pretrained language models, natural text, ALFWorld or agent decisions; which
internal computation carries an effect; or why W6 and B differ if they do. A settled shift *from random weights* is not
evidence for anything beyond that learner's failure to read the history (section 1).

## 8. Controls and gates

- **Smoke**, then the **competence gate** (`W6_gate.py`), before any privileged or replayed model is trained beyond
  the smoke's pipeline check (a seed outside the grid). Learning rates are chosen by validation loss only (stage 1 on
  the goal-free data; stage 2 and the random-weights start on the same-information arm). A fresh seed's goal-free model
  must then meet B's four criteria on the LR1 `int` probes: KL divergence to the exact interventional probability at
  most half that of the best constant; settled-against-unsettled and high-against-low AUC at least 0.90; median
  two-reply probability at least 0.90. The study runs only if the reference configuration passes; other configurations
  that fail are skipped, never retuned. The gate also reports, without gating on it, the goal-free model's own goal
  effects (expected near 0), and its competence after training on the same-information arm.
- **Information control:** PR against P. **Competence of every run** is reported (B's criteria on its own generator's
  probes), and a run that diverges (non-finite loss or scores) is never marked done.
- **Leakage:** encoders see only the task and the steps; a test decodes every training sequence back to exactly
  those, and another checks that B's arms are reproduced exactly. **Scoring** is tested against teacher forcing.
- **Planted learners** (tests): a learner that outputs each arm's exact reference gives the theoretical excess and a
  zero settled shift; a count-based learner of the real P data that ignores the history gives both a large excess and
  a large settled effect, and neither on PR; a competent learner that misreads the history with probability 0.2, 0.05
  or 0.01 shows a settled effect in nats that barely changes and a settled shift that shrinks in proportion. The
  analysis is shown to return every reading and both expansion outcomes, and to survive missing and bad runs.

## 9. Execution, stopping and retry

CPU only: one 24-core ice-cpu job runs every stage in order (smoke and gate, screen, screen analysis, expansion if its
gate passes, final analysis), checking the gate files between stages. A second job, dependent on the first (`afterany`),
continues whatever a time limit or a node failure left: finished runs are skipped. A failed competence gate ends the
study with a report saying so and is not retried, unless it failed because a gate run itself crashed (then it is
redone once). The final analysis writes `analysis/metrics.json`, `report.md` and `SHA256SUMS`, whatever happened.

## 10. Sizing (competence only) and cost

Before this version, competence runs on the same-information arm showed that from random weights a model trained on
B's goal-directed or random-tester data does not read settled histories (settled AUC 0.62 to 0.73 with up to 320,000
trajectories, 16,000 steps or 3.5 million weights; B's pretrained model reached 0.95 on the same data with 20,000),
and that goal-free history-focused pretraining does (settled AUC 0.96 after 80,000 trajectories and 4,000 steps). The
choice of pretraining data and of both step budgets rests on these readings, none of which involved a privileged or
replayed model.

Cost: 0 of the 2 GPU-hours. About 780 runs in the screen and 660 in the expansion, 3 to 8 CPU-minutes each, so about
3 + 3 hours of one 24-core node, under a 12-hour limit per job. Scratch: under 1 GB (cap).

## 11. Milestones, not run

- **Pretrained against random weights, same architecture** (OLMo 2 1B, B's text): full fine-tuning of the pretrained
  model and of the same model re-initialized, arms P and PR at LR1, 5 seeds, learning rate chosen per start: about 20
  runs plus rate choices at 6 to 8 GPU-minutes or more, roughly 4 GPU-hours, over the cap. Gate: the re-initialized
  model must pass competence.
- **W7's E2 (imbalanced settled failures):** settled lock failures added to the privileged data mostly under one task
  line; a discriminating test of W7's training-path account, on this platform, CPU only.
- **Observability** (the look miss rate at 0 and 0.6, with probes and references recomputed) and **capacity** beyond
  the small configuration.
- **W7's E1 (settled twins)** can score W6's saved privileged and replayed models (kept for the reference cell).

## 12. Reviews and responses

Two independent reviews of version 2 (commit f41bbde), saved verbatim as `review_W6_methodological_2026-12-11.md` and
`review_W6_implementation_2026-12-11.md`. Version 2 trained a model from random weights only, on 20,000 trajectories,
and read its settled tests in nats with a second confirmatory family on data volume and capacity. Version 3 (this note)
is a redesign in response to them, to the sizing runs (section 10) and to W7's scale argument. A confirming review of
version 3 precedes the freeze.

| Finding | Response |
|---|---|
| M1 (blocking): nat-scale settled readings contradict the cited theory | Settled tests now read the probability shift with a pre-set margin; nats are printed without a reading. The data-volume and capacity tests are exploratory and no longer used to argue for or against an account. |
| M2 (blocking): pooled settled types can cancel | On the probability scale; every type is printed beside the verdict and any type with an interval on the other side of 0 is named in it. Pooling kept, because the pooled shift is the average error on settled failures. |
| M3 (blocking): interpretation table over-claims | Rewritten in sufficiency wording; rows for "not read" and "not determined" separate; between-study attribution removed. |
| M4 (blocking): "shrinks" misread under sign changes | Those readings removed with family 2. |
| M5: low support under P | Counts stated in sections 1 and 3; the contrast is described as the total effect of the information, not one route. |
| M6, M7: data volume confounded with passes; capacity selects on competence | Exploratory; the confound and the selection are stated (6.2). |
| M8: gate reuses its selection seed | Competence is now checked on a fresh seed (901). Sizing used seeds 900-902; 901 was not used for the goal-free data. |
| M9, M10: negligible differences; replayed arm driving a difference | Both built into the machine verdict (6.1). |
| M11: planted learners | A competent leaky learner added; the vacuous test removed. |
| M12: power | Recomputed for the probability shift and 60 seeds; inference stated as conditional on the probe file. |
| M13: chain rules did not match the code | One pipeline job plus a continuation job; the text matches. |
| M14-M18, M20 | Adopted (manipulation-check wording and theoretical excess printed; arm description; one Holm family; expansion rule's reason; no unflagged re-run; smoke seed 990). M19 moot (word rendering dropped). M21 not adopted: one test statistic per test. |
| I1 (blocking): one bad run crashed the analysis | Non-finite runs fail; unreadable or inconsistent runs are excluded and listed; gate files are read defensively. |
| I2 (blocking): a test could not pass | Fixed; the full suite ran on ICE with the probe file and no skips. |
| I3, I6: stale or mismatched runs accepted | The gate needs all three rates from this commit; the analysis excludes runs whose rate, steps, probe file, start or commit differ from the gate's. |
| I4: a killed worker loses the job | The pool is rebuilt, at most twice. |
| I5: no second attempt after a time limit | The continuation job (section 9). |
| I7: the expansion gate read the settled tests | Now only tests 1 and 2, with their own threshold. |
| I8-I12, I16-I19 | Fixed. I13-I15: vacuous and tautological tests replaced; the gate's rate rule and the batch runner tested. |
