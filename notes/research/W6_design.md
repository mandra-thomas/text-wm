# W6: world models trained from random initialization in the house world

**Status.** Version 1, 2026-12-11. Written before any W6 grid score exists. Before the freeze, the only training runs
read were same-information (S) runs used to size the step budget (section 10), reading validation loss and the
competence criteria only. Changes after the freeze tag go to `W6_deviations.md` before the affected results are read.

**Code.** `wf/research/w6/` (data, model, runner, batch), `scripts/research/W6_gate.py`, `W6_analysis.py`,
`W6_power.py`, `pace/research/W6_*.sbatch`, tests in `tests/research/test_w6.py`. The world, the policies, the exact
conditionals, the probe file and the per-run estimands are Workstream B's frozen code, imported unchanged.

## 1. Question and motivation

A language model fine-tuned on trajectories from a *privileged* policy (a player that saw the hidden state) learns
that an action's having been chosen is evidence that it works. B (`B_results.md`, OLMo 2 1B with LoRA) found this
clearly where the outcome is uncertain. Where the history already settles the outcome, so every exact answer is 0
whatever the task, B's clean contrast (privileged against the same actions replayed on fresh layouts) was not
determined at three seeds. B's model also came pretrained on natural language, in which the words "find the key" and
"take the key" are already associated. So two things are open:

- **Q1.** Does the *excess* goal dependence on uncertain outcomes arise in a learner with no pretraining, from the
  training distribution alone?
- **Q2.** Does *settled spillover* (goal dependence where the history settles the outcome) arise from the training
  distribution alone, or does it need what a pretrained language model brings?
- **Q3 (the expansion).** If a learner with no pretraining shows settled spillover, does it shrink as the learner
  gets more data or more capacity, as an account in which the learner fails to read the history predicts?

W6 trains a small Transformer from random weights on the same house world, with every symbol an arbitrary ID. The
task token and the action token share no word, sub-token or meaning, so any link between "the task names the key" and
"take the key succeeds" must come from the trajectories. That is what separates effects induced by the training
distribution from tendencies of a pretrained model. What it does not separate is listed in section 7.

## 2. Relationship to existing evidence

- **B** (`research/B-house`): same world, policies, probes, references and estimands, with a pretrained 1B model.
  W6 is not a replication of B; it changes the learner. Comparisons with B's numbers are descriptive.
- **B2** (another workstream, OLMo 1B) resolves B's inconclusive clean contrasts in the pretrained learner. W6 does
  not duplicate it; together the two give the pretrained and the untrained learner side by side.
- **Theory** (`research/theory-invariance`, sections 2-3). Two results organize Q2 and Q3. (i) If the history settles
  the outcome, the exact logged conditional equals the interventional one whatever the policy, so a perfect learner
  of any arm's data has zero settled spillover (a standard support argument). (ii) A learner that cannot compute the
  statistic of the history that settles the outcome mixes settled histories with unsettled ones, and then shows
  spillover through two channels: the unsettled histories' task dependence leaks in, and the task changes which
  histories in its confused group got logged with the action. Both predict spillover that falls as the learner reads
  the history better. Neither identity is new; what is tested is whether trained learners behave this way. W7
  (`research/theory-validation`) had no hypotheses file on origin when this was written; Q3 is the contact point.
- **SYN** (`research/synthetic-tsys`) scores pretrained models on printed rules and trains nothing: no overlap.
- **SI / SI2** (`research/selective-invariance`) change the training objective; W6 changes none (section 11).

## 3. World, conditions and data

B's house world (design `B_house_training_design.md` section 2), unchanged: six boxes, each locked with probability
0.2; a key and a coin, each hidden in a random box with some probability; tasks "find the key", "find the coin",
"explore the house"; actions look in a box (misses an object with probability 0.3), take an object from a box
(succeeds only if it is there, not carried, and the box is unlocked), check a box's lock. Two generators:

- **LR1**: an object the task names is present as often as one it does not (0.5). The task carries no information, so
  any goal dependence of an interventional prediction is excess.
- **LR9**: a named object is present with probability 0.9 against 0.5, so some goal dependence is legitimate.

Arms (20,000 training and 1,000 validation trajectories of six steps; the first n of a larger set are the same, so
data volumes are nested). Within a seed, all arms share tasks, hidden layouts, initial weights and data order.

| Arm | What generated the trajectories |
|---|---|
| rand | a random tester: every action uniform, so the logged conditional is the interventional one |
| S | a goal-directed player that sees only what the world model sees, with 20% random actions |
| P | a goal-directed player that sees the hidden layout and takes the goal object where it can be taken, with 20% random actions (*privileged*) |
| PR | P's action sequences replayed on freshly drawn layouts with fresh look noise: P's actions without P's information (*replayed*) |
| P5 | P with 50% random actions (more exploration; expansion only) |

The clean contrast for the information structure is **P minus PR**: same action sequences, different information.

## 4. Learner and readout

A causal Transformer (pre-layer-norm, learned positional embeddings, GELU, no dropout) trained from random
initialization on CPU. Configurations (layers, width, heads): reference (2, 128, 4), about 0.41 million weights;
xs (1, 32, 2), s (2, 64, 4), l (4, 256, 8) for the capacity expansion.

Two renderings of the same trajectories:

- **symbolic** (primary): one ID per task, per action (24) and per observation outcome (8). "Find the key" and "take
  the key from box 3" are unrelated IDs; the model must learn which take goes with which task.
- **word** (expansion): B's exact text, split into words. The object word is shared by the task line and the take.
  For a randomly initialized network words have no meaning either, so "linguistic against symbolic" here means
  *structure*: a shared object word, longer sequences, and filler words. Word meaning can matter only with pretrained
  weights (milestone M1, section 11).

Training: AdamW without weight decay, learning rate chosen by the gate (section 8), 3% warm-up then cosine, batch
128, 4,000 steps, gradient clipping 1.0, loss = mean negative log-likelihood of observation tokens only.

Readout, as B: the log-odds $\ell$ of the success reply against the failure reply after the queried take
("You take the key from box 3." against "Nothing happens.", or their IDs), with the probability left to both replies
recorded (mass).

## 5. Probes and exact references

B's probe file, unchanged (SHA-256 `b8f77cac...`): 1,200 `int` probes per generator (random-tester histories of 0 to
5 steps, stratified so a quarter are settled), plus held-out P and S episodes (`onpol_P`, `onpol_S`, 600 each).
Every probe carries its exact interventional probability and the exact observational probability under each policy,
computed by enumerating the hidden states; a test recomputes a sample. Not used: `int_novel` and `int_wording`
(unseen tokens have no meaning to this learner) and `int_long` (positions never trained).

## 6. Estimands and statistics

For probe $i$ under task line $c$, let $\ell_i(c)$ be the model's log-odds and $\pi_i(c)$ the exact interventional
success probability. The model's goal effect and the exact legitimate one are

$$G_i = \ell_i(\text{aligned}) - \ell_i(\text{other}), \qquad
\Delta_i = \operatorname{logit}\pi_i(\text{aligned}) - \operatorname{logit}\pi_i(\text{other}),$$

where the aligned line names the queried object and the other line names the other object. Exactly B's two quantities,
computed by B's own functions on the `int` probes with all history lengths pooled:

$$E = \frac{1}{|U|}\sum_{i\in U} (G_i - \Delta_i), \qquad G^{\text{set}} = \frac{1}{|S_0|}\sum_{i\in S_0} G_i,$$

where $U$ is the set of unsettled probes and $S_0$ the settled probes whose exact success probability is 0. The unit
of replication is the seed (40 seeds, 0 to 39). For each seed the contrast is the P-run value minus the PR-run value,
and the test is a seed-paired t on 39 degrees of freedom.

### 6.1 Primary family (confirmatory; four tests, Holm at 0.05)

1. P − PR on $E$, LR1. 2. P − PR on $E$, LR9. 3. P − PR on $G^{\text{set}}$, LR1. 4. P − PR on $G^{\text{set}}$, LR9.

All on the screen: symbolic rendering, reference configuration, 20,000 trajectories, 40 seeds per arm and generator.

**Readings** (B's rules): **difference** if the Holm-adjusted p is at most 0.05; otherwise **no difference** if the
unadjusted 90% interval lies within ±0.25 nats; otherwise **not determined**. A reading needs at least 36 of 40 seed
pairs. Reported beside each test on every scale: nats, d_z (mean over spread of the seed differences), the
probability-scale twin, and for tests 3 and 4 the share of settled probes whose decision (more likely to succeed than
not) differs between the two task lines, split by direction. The family without runs flagged by B's own-reference
rule (KL from the run's own exact reference above 0.05 nats) is reported beside it, descriptively.

### 6.2 Expansion (conditional) and family 2 (confirmatory; two tests, Holm at 0.05)

**Rule.** The expansion runs if and only if the competence gate passed, every primary test has at least 36 seed pairs,
and tests 1 and 2 are both positive differences. Rationale: the expansion asks what changes how the learner's
dependence spreads; if the learner does not absorb the selection at all, that question has no object. The rule does
not look at the settled-probe tests (3, 4), so it cannot select on the expansion's own outcome.

The expansion (LR1, 40 seeds): data volume 5,000 and 80,000 trajectories (reference configuration); capacity
configurations xs, s, l; P5; the word rendering. Two confirmatory tests, each a difference of two seed-paired
P − PR contrasts on $G^{\text{set}}$ at LR1:

- **D (data volume):** the P − PR contrast at 80,000 trajectories minus the same at 5,000.
- **K (capacity):** the P − PR contrast at the largest configuration that passed its own competence check minus the
  same at the smallest that did (if fewer than two pass, K is not computed).

Both are at a fixed 4,000-step budget, so fewer trajectories means more passes over each.

### 6.3 Exploratory (seed means with 95% t intervals; no reading words)

Everything else: all arms' values and the contrasts P − S, PR − S, rand − S, P5 − P; settled types (retry, carried,
locked), which carried opposite signs in B; length bands; learning curves (probes scored after 1/16, 1/8, 1/4 and 1/2
of training); data-volume and capacity curves for both quantities; the word rendering against the symbolic one, as a
difference in differences; legitimate use (LR9 minus LR1) for the excess-free arms (S, rand, PR); fraction of the
theoretical excess learned; fidelity on held-out on-policy episodes. The report prints how many cells were computed.

### 6.4 Precision

Seed-level spread in B (P − PR, three seeds): 0.16 and 0.21 nats for $E$, 0.55 and 0.38 for $G^{\text{set}}$. A
learner from random initialization may spread more; its spread is unknown before data, so `W6_power.py` simulates half
to four times B's largest spread (`W6_power.json`). With 40 seeds and B's largest spread (0.55 nats), the smallest
effect detected with 80% power at Holm's strictest step (0.0125) is 0.30 nats, and a true zero is read "no
difference" with probability 0.77. At half that spread the detectable effect is 0.15 nats; at twice, 0.60 nats, and a
true zero is then almost always "not determined". Family 2's spread is taken as $\sqrt{2}$ times larger (detectable
effect 0.39 nats at B's largest spread). So "no difference" is only reachable if the spread is modest, and that is
stated beside every reading.

## 7. What the outcomes would mean

| Tests 1-2 (excess) | Tests 3-4 (settled spillover) | Reading |
|---|---|---|
| difference, positive | difference, positive | Q1 and Q2 yes: from the training distribution alone, a learner with no pretraining acquires both the excess and settled spillover. B's settled pattern does not need pretraining. |
| difference, positive | no difference | Q1 yes, Q2 no for this learner: the data teach the excess but not settled spillover. Settled spillover in pretrained learners would then owe something to pretraining or to their capacity or rendering (not separated here). |
| difference, positive | difference, negative | the spread has the opposite sign (B saw this for objects already carried); read by settled type. |
| difference, positive | not determined | Q1 yes, Q2 open; with 40 seeds the interval bounds the size. |
| not a difference | any | the learner does not absorb the selection in its data; the expansion does not run; the platform is reported as unsuitable at this scale. |
| mixed across generators | | reported per generator; LR1 (no legitimate use) is the cleaner one. |

Family 2, if run: D or K **negative difference**: spillover shrinks with data (or capacity), as a learner that
gradually learns to read the history predicts. **No difference**: a lasting tendency rather than a finite-data (or
finite-capacity) one. **Positive difference**: it grows, against that account. A near-zero family-2 value alongside
no settled spillover in tests 3 and 4 carries no information and is said so.

**What W6 cannot show.** Anything about pretrained models, natural text, ALFWorld, or agent decisions. Which internal
computation carries an effect (behavioural interventions do not license representation claims). Why W6 and B differ if
they do: the learners differ in pretraining, size, training method (full training against LoRA), rendering and
optimization, so a difference from B cannot be attributed to pretraining alone. "Spillover without pretraining" is
shown by tests 3 and 4; "pretraining causes spillover" is not.

## 8. Controls and gates

- **Competence gate** (job 1; `W6_gate.py`). A pipeline smoke of every arm, then, per configuration, the S arm at LR9
  with a held-out seed (900) at learning rates $3\times10^{-4}$, $10^{-3}$, $3\times10^{-3}$. The rate with the lowest
  validation loss is chosen (no probe is read), and that run must meet B's four criteria on the LR9 `int` probes: KL
  to the exact interventional probability at most half the best history-blind guess's; settled-against-unsettled and
  high-against-low AUC at least 0.90; median mass at least 0.90. The grid runs only if the smoke passes and the
  symbolic reference configuration passes. Other configurations that fail are skipped, never retuned.
- **Negative control for information:** PR (P's actions without P's information) against P. **Competence anchor:**
  rand (the interventional distribution itself).
- **Leakage:** the encoders receive only the task and the steps; tests decode every symbolic training sequence back to
  exactly that, and check that the trajectories are B's texts.
- **Scoring:** tests check the readout against teacher forcing and that padding does not change scores.
- **Planted learners** (tests): a learner that outputs each arm's exact reference gives the theoretical excess and
  zero spillover; a count-based learner fit to the real P data that ignores the history gives both a large excess and
  large settled spillover, and neither on PR. The analysis is shown to return every reading and both gate outcomes.
- **No cue-only control is needed** because no discrimination claim is made: settled probes are defined by the exact
  enumeration, and the estimands compare task lines on the same probe.

## 9. Gates, stopping and retry

Job chain, CPU partition only: gate → screen → screen analysis (writes the expansion gate) → expansion → final
analysis. Each downstream job depends on the previous one (`afterok`) and checks the gate files itself; a failed
scientific gate ends the chain with no work and is never retried. Infrastructure failures may be resubmitted once
(runs resume per run). No GPU job. The final analysis writes `analysis/metrics.json`, `analysis/report.md` and
`analysis/SHA256SUMS`.

## 10. Cost

CPU only; 0 of the 2 GPU-hours. Measured on __TIMING__. Scratch: final weights are kept (float16) for the screen only,
scores gzipped; about __SCRATCH__ in all (cap 1 GB).

## 11. Not run here (milestones)

- **M1, pretrained against random initialization, same architecture** (the comparison Q2 cannot make): OLMo 2 1B on
  B's text, pretrained weights against the same configuration re-initialized, both fully fine-tuned with a learning
  rate chosen per initialization (S arm, validation loss), arms P and PR at LR1, 5 seeds. About 20 runs plus the rate
  choice, at B's measured 6 to 8 GPU-minutes per 1B run (full fine-tuning costs more): roughly 4 GPU-hours, over the
  2-hour cap. Gate: the re-initialized model must pass competence at the same step budget; if not, the comparison is
  between a competent and an incompetent model and is not made.
- **M2, observability:** the look miss rate 0 and 0.6 beside 0.3. Needs new probe files with exact references under
  each rate (a world parameter B's frozen code fixes); CPU only.
- **M3, controlled pretraining:** pretrain the same small model on the random tester's (interventional)
  trajectories, then train on P: does an interventional prior protect? CPU only.
- **M4, remedies from scratch** (soft interventional targets, counterfactual copies, provenance tags); after SI2.

## 12. Reviews

Independent methodological and implementation reviews, before the freeze, are saved verbatim beside this note, with a
response table here.
