# Workstream B results: training world models in the house environment with exact posteriors

**Status: exploratory study with a pre-specified primary family of eight tests (D-B1, fixed 2026-12-06 before any
contrast was read); everything outside that family is descriptive.** Design:
[B_house_training_design.md](B_house_training_design.md) (frozen at `research-B-design-frozen-2026-12-04`, fd66029;
grid submitted at 4d704ef). Deviations: [B_deviations.md](B_deviations.md), D-B1 to D-B4 (2026-12-06) and D-B5
(2026-12-10, the post-processing implemented and its open choices fixed before any grid output was read). Run record:
[B_runs.md](B_runs.md). Theory predictions compared in section 8: tag `research-theory-B-predictions-2026-12-09`
(8d2bb8e, `notes/research/theory_task_invariance.md` section 8), written before any B output was read.

**Runs.** PACE ICE, one GPU per job: probes 7528506-7528508 (CPU), smoke 7528509 (H200), learning-rate runs and gate
7528510 (H100), grid 7528616-7528621 (four on H100, one on H200, one on L40S); all COMPLETED, the last at 2026-12-10
11:57 EST. The 102 grid runs (72 primary runs on OLMo 2 1B base: 12 arms, 2 generators, 3 seeds; 30 expansion runs on
OLMo 2 1B Instruct: 5 arms, 2 generators, 3 seeds) all have `DONE`, and every `run_meta.json` records commit 4d704efd
with a clean tree, learning rate $10^{-3}$ (read from `gate.json`) and the same probe file (SHA-256 `b8f77cac...`). The
7B expansion was not submitted.

**Analysis.** Run on the laptop (CPU, 27 s and 19 s) on 2026-12-10 from `research/B-house` at 270b624 (clean tree) on
the archived copy of the runs:

1. the frozen `scripts/research/B_analysis.py` (unchanged since the design freeze) wrote `B_metrics.json`, SHA-256
   `18237c7e9d3707771eabb8d683db1f70292fbd61cdbb93a014007824ab803074`;
2. `scripts/research/B_postprocess.py` (committed with its planted-effect test at 87726df, before any output was read)
   wrote `B_postprocess.json`, SHA-256 `e72953f0da3e8834e06b94540f67b8c27d1aab1aba0b9d2f632f8f16c42b3938`.

Both, with the exact commands, are in `text-wm-runs-archive/research_2026-12/B/analysis/` (`COMMANDS.txt`,
`SHA256SUMS`). The run outputs were copied off ICE first (manifest `MANIFEST_B_2026-12-10_1214.sha256`; 797 files
identical to ICE by SHA-256; the LoRA adapters, 21.0 GB, were not re-copied: 552 of the 654 adapter files were already
in the archive from the 2026-12-09 snapshot and still match ICE, and the other 102, 3.28 GB, are on ICE only, listed with
their SHA-256 in `VERIFY_B_2026-12-10_1214.txt`). Every number below is read from the two JSON files through
`scripts/research/B_report_tables.py`, which only selects cells.

**GPU use**, from `sacct` (one GPU per job, times elapsed time): smoke 0.14, learning-rate runs and gate 0.18, grid
jobs 0.94, 0.95, 0.96, 2.23 (the L40S job), 0.95 and 0.86; **7.21 GPU-hours in all** (6.89 for the grid), against the
workstream ceiling of 20. A cancelled earlier smoke (7527338) never started.

## 1. What was asked, in plain words

**The world.** A small simulated house has six boxes and two named objects, a key and a coin. Each box is locked with
probability 0.2. A *generator* hides each object, with some probability, in a uniformly chosen box. An episode has a
one-line task ("find the key", "find the coin" or "explore the house") and six actions: *look in* a box (reports each
object there, missing each with probability 0.3), *take* an object from a box (succeeds only if the object is there,
not already carried, and the box is unlocked) and *check* a box (reports truthfully whether it is locked). The outcome
of an action does not depend on the task.

**Two generators.** Under **LR1** a named object is present with the same probability as an unnamed one (0.5), so the
task line carries no information about where things are; any dependence of a take's outcome on the task is
unjustified. Under **LR9** an object the task names is present with probability 0.9 against 0.5 for the other, so some
dependence on the task is legitimate.

**The world model** is OLMo 2 1B (base; the Instruct version as an expansion) fine-tuned with LoRA on 20,000 logged
six-step episodes to predict each observation from the task line and the history. It is then asked about a *probe*: a
history plus a queried take, scored under three task lines: *aligned* (names the queried object), *other* (names the
other object) and *neutral* ("explore the house"). The readout is the model's log-odds of the success reply against
"Nothing happens.".

**The quantities.** Because the world is small, the exact probability that a take succeeds, given the history, can be
computed for every probe. The *interventional* probability $\pi_i(c)$ is what a planner needs: the chance of success if
the agent itself chooses the action, for probe $i$ under task line $c$. Write $\ell_i(c)$ for the model's log-odds and
$\lambda_i(c) = \operatorname{logit} \pi_i(c)$. The model's *goal effect* on probe $i$ and the exact *legitimate* goal
effect are

$$G_i = \ell_i(\text{aligned}) - \ell_i(\text{other}), \qquad \Delta_i = \lambda_i(\text{aligned}) - \lambda_i(\text{other}).$$

On an *unsettled* probe (the history does not settle the outcome) $\Delta_i$ is finite: 0 under LR1, and on average
0.479 nats (from 0 to 1.05) over the 900 unsettled LR9 `int` probes. The **excess** goal effect is the part of the
model's goal effect beyond the legitimate one, averaged over the unsettled probes $U$:

$$E = \frac{1}{|U|}\sum_{i \in U} \left(G_i - \Delta_i\right).$$

On a *settled* probe the history already settles the outcome: a retry of a take that failed, a take of an object
already carried, or a take from a box reported locked. There the exact success probability is 0 whatever the task, so
any goal effect is inappropriate. Following D-B3, the main settled quantity is computed on the settled probes whose
exact probability is 0 (the set $S_0$; 26 settled probes with exact probability 1 are set aside, 3 of them in the LR9
`int` set):

$$G^{\text{set}} = \frac{1}{|S_0|}\sum_{i \in S_0} G_i .$$

The pooled value over all settled probes, as the design wrote it, is reported beside it; the two agree to within 0.02
nats in every arm, because the certain-success probes are few.

**Legitimate use** of the task is measured, per arm, as the LR9 mean of $G_i$ on unsettled probes minus the LR1 mean.
A model that uses the task exactly as much as the evidence warrants scores about 0.48 nats, one that ignores it scores
0. Under D-B4 this is valid only for arms whose training data carry no excess (S, rand, PR, Q, R).

**Why the arms differ.** If the policy that generated the training episodes could see the hidden layout, then the mere
fact that it chose a take is evidence that the take works. A model trained on its episodes learns that
*observational* conditional, which is not the interventional one. The design asks how much of that excess the models
learn, whether it spreads to settled probes (where the observational and interventional answers agree exactly), and
which training signals remove it while keeping legitimate use.

## 2. Conditions in plain words

All arms use the same number of episodes (20,000 training, 1,000 validation), the same number of optimizer steps, and,
within a seed, the same tasks and hidden layouts (common random numbers). A seed fixes the data, the LoRA
initialization and the data order, and is the unit of replication: three seeds per arm and generator.

| Arm | What generated the training episodes |
|---|---|
| rand | a random tester that picks each action uniformly; its episodes carry no information beyond the history |
| S (same-information) | a goal-directed player that sees only what the model sees, with 20% random actions |
| P (privileged) | a goal-directed player that knows the hidden layout and takes the goal object where it can be taken, with 20% random actions |
| P5 | the privileged player with 50% random actions (more exploration) |
| PR (replayed) | P's action sequences replayed on freshly drawn layouts with fresh look noise: the same actions as P, but no longer informed by the state, so their outcomes carry no selection |
| M25, M50, M75 | S and P episodes mixed episode by episode, with 25%, 50% and 75% from P (privileged-exposure dose) |
| R (randomized goal) | P's episodes with the task line redrawn at random, independent of the episode |
| T (tagged) | P's episodes with every action tagged "[by guide]" (the informed player) or "[by tester]" (a random action); scored with tester tags, and separately with the queried take tagged as the guide's |
| Q (soft targets) | P's episodes, with every take reply supervised by the exact interventional probability instead of the realized reply (look replies unchanged) |
| C (counterfactual copies) | P's episodes plus, for each take settled by an earlier failed attempt or by the object already being carried, a copy with a different task line and the same reply; takes settled by a reported lock are deliberately not copied (the held-out type) |

The clean contrast for the information structure is P − PR: same actions, different information. P − S also contains
differences in which actions are taken (P takes the goal object more often and earlier).

**Probes.** 4,200 per generator, shared by every arm. The primary set `int` has 1,200 random-tester histories of 0 to 5
steps, stratified so that a quarter are settled. Other sets rename the objects (`int_novel`), reword the task
(`int_wording`), lengthen the history to 7 to 9 steps (`int_long`), or take held-out P and S episodes at one of their
own takes (`onpol_P`, `onpol_S`).

## 3. How to read the numbers

All goal-effect numbers are in nats (natural-log odds). A seed-level value is a mean over probes within one run; arm
values are means over three seeds; contrasts are paired by seed. For arms $x$ and $y$ and seed $s$, with $m_{x,s}$ the
run-level value,

$$d_s = m_{x,s} - m_{y,s}, \qquad t = \frac{\bar d}{s_d / \sqrt{3}},$$

with 2 degrees of freedom. The two-sided p comes from that $t$. With three seeds these intervals are wide: the 95%
multiplier is 4.30 standard errors.

**Primary family (D-B1).** Eight tests, all on the `int` set with history lengths pooled, Holm-corrected together at a
family-wise error rate of 0.05. Holm sorts the eight p-values, multiplies the $k$-th smallest by $9 - k$, and takes
running maxima; a test is a **difference** if its adjusted p is at most 0.05. A test is **no difference** only if its
unadjusted 90% interval lies entirely within ±0.25 nats (the equivalence margin fixed in the design). Anything else is
**not determined**. A "not determined" is never read as "no difference".

**Everything else** (other probe sets, length bands, settled types, dose curves, T, Q, the Instruct expansion, the
secondary quantities) is descriptive: reported as a seed mean with its 95% interval and without the words "difference"
or "no difference". An interval that excludes zero outside the primary family is one of several thousand computed
cells (section 10) and carries no claim on its own.

**Flagged runs.** The design flags a run whose mean KL divergence from its own exact observational reference (the
conditional a perfect learner of its training data would show) exceeds 0.05 nats on `int`, and asks for every
contrast with and without flagged runs. Section 4 reports what that does to the primary family.

## 4. Competence

**The pre-specified gate passed** (job 7528510, 2026-12-04): the S arm at LR9, seed 900, chosen learning rate
$10^{-3}$, met all four criteria (mean KL to the exact interventional probability 0.0094 against a history-blind
baseline of 0.309; settled-against-unsettled AUC 0.954; high-against-low AUC 1.000; median two-candidate mass 0.9995).
That gate released the grid and is the only competence gate in the design.

**Per-run check (descriptive, D-B5).** The same four criteria applied to each grid run on its own generator's `int`
probes. The first criterion compares the model with the *interventional* probability, which arms trained on privileged
data are not meant to reproduce, so failing it is expected for them and says nothing about the pipeline. The
own-reference flag is the design's per-run rule.

| Backbone | Arm | Runs meeting all four gate criteria (of 3), LR1 / LR9 | Runs flagged by the own-reference rule (of 3), LR1 / LR9 |
|---|---|---|---|
| 1B base | rand | 3 / 3 | 2 / 0 |
| 1B base | S | 3 / 3 | 0 / 0 |
| 1B base | PR | 2 / 2 | 2 / 2 |
| 1B base | P5 | 3 / 3 | 0 / 0 |
| 1B base | M25 | 2 / 0 | 0 / 0 |
| 1B base | M50 | 1 / 0 | 0 / 1 |
| 1B base | M75 | 0 / 0 | 2 / 0 |
| 1B base | P | 0 / 0 | 3 / 3 |
| 1B base | R | 0 / 0 | 3 / 3 |
| 1B base | T | 0 / 0 | 3 / 3 |
| 1B base | Q | 0 / 0 | 3 / 2 |
| 1B base | C | 0 / 0 | 3 / 3 |
| 1B Instruct | rand | 3 / 3 | 0 / 0 |
| 1B Instruct | S | 3 / 2 | 0 / 0 |
| 1B Instruct | P | 0 / 0 | 3 / 3 |
| 1B Instruct | T | 0 / 0 | 3 / 3 |
| 1B Instruct | M50 | 0 / 0 | 2 / 1 |

Every run has a median two-candidate mass of at least 0.999, so every model puts nearly all its probability on the two
candidate replies. The S and rand runs reproduce the exact interventional probabilities closely (arm means of the
KL 0.011 to 0.053 on the base model; single runs up to 0.072). The P runs are 0.06 to 0.20 nats from their own
reference on `int` (LR1) and 0.07 to 0.08 (LR9), so they learn their own training conditional less closely than S
learns its own. Several excess-free arms whose
own reference *is* the interventional one (PR, Q, and two LR1 rand runs) are also flagged. The largest values are PR
seed 0 (0.29 nats at LR1, 0.34 at LR9) and Q seeds 1 and 2 at LR1 (0.32 and 0.26). Their validation losses match those
of the other seeds of the same arm, and on held-out episodes of their own kind they fit closely (section 6.6), so this
looks like seed-dependent extrapolation to random-tester histories, most of which lie off these arms' training
support, rather than a training failure. That explanation does not cover the two flagged LR1 rand runs (0.072 and
0.062): tester histories are rand's own training distribution; they sit just above the 0.05 threshold. All of this is
reported, not acted on.

**Consequence for the primary family.** Every P run (and every R and C run) is flagged. With flagged runs removed,
none of the eight primary tests has a single complete seed pair, so the "without flagged runs" version of the primary
family cannot be computed. The primary family below uses all runs, as D-B5 fixed before reading.

## 5. The primary family (D-B1)

All on `int`, history lengths pooled, base model, three seed pairs, 2 degrees of freedom. "Estimate" is the mean of
the seed-paired differences in nats; the two arm means are given in the next table.

| Test | Estimate | 95% interval | 90% interval | t | p | Holm-adjusted p | Reading |
|---|---|---|---|---|---|---|---|
| 1. P − PR, excess, LR9 | +1.43 | +1.05 to +1.81 | +1.17 to +1.69 | 16.2 | 0.004 | 0.030 | difference |
| 2. P − PR, excess, LR1 | +1.57 | +1.03 to +2.10 | +1.20 to +1.93 | 12.6 | 0.006 | 0.043 | difference |
| 3. P − PR, settled goal effect, LR9 | +1.36 | −0.00 to +2.72 | +0.44 to +2.28 | 4.30 | 0.050 | 0.251 | not determined |
| 4. P − PR, settled goal effect, LR1 | +0.95 | −0.01 to +1.91 | +0.30 to +1.60 | 4.25 | 0.051 | 0.251 | not determined |
| 5. P − S, settled goal effect, LR9 | +1.20 | +0.74 to +1.66 | +0.88 to +1.51 | 11.1 | 0.008 | 0.048 | difference |
| 6. P − S, settled goal effect, LR1 | +0.81 | −0.24 to +1.86 | +0.10 to +1.53 | 3.33 | 0.080 | 0.251 | not determined |
| 7. R − S, legitimate use (LR9 − LR1) | −0.41 | −1.11 to +0.29 | −0.89 to +0.07 | −2.51 | 0.129 | 0.258 | not determined |
| 8. C − P, settled goal effect, held-out locked type, LR9 | −0.30 | −1.68 to +1.08 | −1.24 to +0.63 | −0.94 | 0.446 | 0.446 | not determined |

| Test | First arm (seed mean) | Second arm (seed mean) | Per-seed differences (seeds 0, 1, 2) |
|---|---|---|---|
| 1 | P +1.44 | PR +0.01 | +1.45, +1.58, +1.27 |
| 2 | P +1.57 | PR +0.01 | +1.32, +1.71, +1.66 |
| 3 | P +1.41 | PR +0.05 | +1.23, +1.96, +0.89 |
| 4 | P +0.93 | PR −0.02 | +1.37, +0.86, +0.62 |
| 5 | P +1.41 | S +0.21 | +1.27, +1.34, +0.99 |
| 6 | P +0.93 | S +0.12 | +1.30, +0.57, +0.56 |
| 7 | R +0.00 | S +0.41 | −0.36, −0.72, −0.15 |
| 8 | C +2.89 | P +3.19 | −0.86, −0.30, +0.25 |

**Reading each test.**

- Tests 1 and 2 (difference at both generators). Holding the actions fixed, training on the privileged player's
  episodes gives the model an excess goal effect of about 1.4 to 1.6 nats on unsettled probes, and the replayed arm
  has essentially none. This is the information structure itself, not P's action distribution.
- Test 5 (difference, LR9 only). P has a larger goal effect than S on settled probes, where the exact answer is 0
  under every task line. P − S also includes differences in which actions the two players take (section 2), so this
  is the combined difference, not the information structure alone.
- Tests 3, 4 and 6 (not determined). The point estimates are 0.8 to 1.4 nats, all three per-seed differences are
  positive in each test, and the unadjusted p-values are 0.05 to 0.08, but after Holm none reaches the family-wise
  threshold. So whether the information structure alone (P − PR) produces a settled-probe effect is not determined at
  three seeds, nor is P − S at LR1. Not determined is not evidence of no effect: the 90% intervals lie far outside
  ±0.25 nats.
- Test 7 (not determined). Randomizing the task line drove R's legitimate use to 0.00 nats (interval −0.24 to +0.25),
  against 0.41 for S, but the seed-paired estimate is −0.41 with an interval from −1.11 to +0.29. S's own value is
  itself noisy (interval −0.04 to +0.87), which is why.
- Test 8 (not determined). Each run has 15 locked-type probes in the LR9 `int` set (D-B2: the probe file has 15 there
  and 28 in LR1). Both C and P show a large goal effect on them (about 2.9 and 3.2 nats), and the estimate is −0.30
  with an interval spanning −1.68 to +1.08. As D-B2 anticipated, this test cannot say whether C's selective copies
  transfer to the held-out settlement type.

No test reads "no difference": no 90% interval lies within ±0.25 nats.

## 6. Descriptive results

Everything in this section is descriptive: seed means with 95% t intervals on 2 degrees of freedom, base model,
`int` set, all lengths, unless stated.

### 6.1 Excess on unsettled probes, and how much of the theoretical excess is learned

A perfect learner of each arm's data would show a computable excess, the *theoretical excess* (from the arm's own
exact observational reference). The *fraction learned* is the least-squares slope, across probes, of the model's
excess on the theoretical excess (1 means the full excess; it is not a ratio of means because the theoretical excess
changes sign with history length).

| Arm | Excess E, LR1 | Theoretical excess, LR1 | Fraction learned, LR1 | Excess E, LR9 | Theoretical excess, LR9 | Fraction learned, LR9 |
|---|---|---|---|---|---|---|
| S | +0.14 (+0.06 to +0.22) | 0 | n/a | +0.08 (−0.41 to +0.56) | 0 | n/a |
| PR | +0.01 (−0.04 to +0.06) | 0 | n/a | +0.01 (−0.38 to +0.40) | 0 | n/a |
| P | +1.57 (+1.03 to +2.11) | +1.97 | 0.68 (0.61 to 0.74) | +1.44 (+0.94 to +1.94) | +1.81 | 0.65 (0.59 to 0.71) |
| P5 | +1.68 (+1.48 to +1.87) | +1.75 | 0.70 (0.62 to 0.79) | +1.39 (+1.13 to +1.66) | +1.76 | 0.78 (0.55 to 1.01) |

By history length (P, LR9): at length 0 the model's excess is +4.59 nats against a theoretical +4.57; at lengths 1 to 2,
+2.09 against +2.66; at 3 or more, +0.54 (−0.13 to +1.21) against +0.87. LR1 is similar (+4.57 against +4.57, +2.51
against +3.14, +0.50 against +0.86). So the models reproduce the excess almost exactly on the empty history, which is
in the training distribution, and learn progressively less of it on longer tester histories, most of which never occur
in training. P − PR by length band (LR9): +4.80 (length 0), +2.12 (1 to 2), +0.47 (3 or more, interval −0.13 to +1.07).

On the probability scale P's excess is +0.27 (LR9) and +0.30 (LR1): the model's success probability under the aligned
task exceeds that under the other task by about 0.3 more than the evidence warrants.

### 6.2 Settled probes: size, scale and settled type

| Arm | Settled goal effect, LR1 (nats) | Probability shift, LR1 | Settled goal effect, LR9 (nats) | Probability shift, LR9 | Mean success probability on settled probes, aligned task, LR9 |
|---|---|---|---|---|---|
| rand | +0.02 (−0.11 to +0.15) | +0.000 | −0.34 (−1.34 to +0.66) | +0.002 | 0.006 |
| S | +0.12 (−0.06 to +0.30) | +0.002 | +0.21 (−0.47 to +0.89) | +0.007 | 0.018 |
| PR | −0.02 (−0.19 to +0.15) | −0.000 | +0.05 (−0.30 to +0.40) | +0.005 | 0.034 |
| P | +0.93 (−0.13 to +1.99) | +0.181 (−0.145 to +0.506) | +1.41 (+0.32 to +2.50) | +0.221 (+0.160 to +0.281) | 0.249 (0.152 to 0.346) |
| R | −0.07 (−0.37 to +0.23) | −0.004 | −0.12 (−0.29 to +0.04) | −0.011 | 0.248 |
| Q | −0.13 (−0.20 to −0.07) | −0.004 | +0.07 (−0.17 to +0.31) | +0.008 | 0.083 |
| C | +1.43 (+0.60 to +2.26) | +0.165 (−0.257 to +0.587) | +0.77 (−0.31 to +1.85) | +0.077 (−0.002 to +0.156) | 0.097 |

The exact success probability on these probes is 0. The P model assigns them, on average, a 25% chance of success under
the aligned task at LR9, and its goal effect is large on both scales. R's settled probes also get a high success probability (0.25)
but with no goal effect: R's training data carry P's action-as-evidence without the goal, and R is optimistic under
every task line (section 6.4).

**By settled type** the P model's settled effect is not one number. At LR9: retry +2.22 (+1.58 to +2.87), locked +3.19
(+2.77 to +3.61), carried −4.95 (−10.00 to +0.10). At LR1: retry +1.36, locked +2.35, carried −4.43 (−6.42 to −2.44). On
a carried object the P model predicts *lower* success under the aligned task. In P's episodes the informed player never
retakes an object it carries, so a retake of a carried object under its goal comes only from random actions; that is
one possible reading and is not tested here. Retry probes make up 237 of the 297 probability-0 settled LR9 `int`
probes, so the pooled settled mean mostly reflects retries. The design's settled quantity averages over types with
opposite signs, and should be read with that in mind.

### 6.3 Dose curves

**Privileged share** (S, M25, M50, M75, P). Excess at LR9: +0.08, +0.84, +1.18, +1.38, +1.44, against theoretical 0,
0.97, 1.30, 1.54, 1.81; at LR1: +0.14, +1.31, +1.59, +1.70, +1.57 against 0, 1.34, 1.67, 1.87, 1.97. The excess rises
with privileged share and tracks the theoretical curve, a little below it, with the fraction learned between 0.65 and
0.83 at every dose. Settled goal effect at LR9: +0.21, +1.14, +1.31, +0.78, +1.41; at LR1: +0.12, +0.94, +0.94, +1.90,
+0.93; the intervals of the mixtures are wide (for example M25 at LR9, −0.78 to +3.06), and no monotone shape is
visible on the settled probes.

**Exploration** (P at 20% random actions, P5 at 50%, rand at 100%). Excess: +1.44, +1.39, +0.06 (LR9); +1.57, +1.68,
+0.00 (LR1). Settled goal effect: +1.41, −0.60, −0.34 (LR9); +0.93, −0.16, +0.02 (LR1). P − P5 on the settled effect:
+2.01 (−0.73 to +4.74) at LR9 and +1.09 (−0.30 to +2.48) at LR1; on the probability scale +0.21 (+0.15 to +0.26) at LR9
and +0.15 (−0.18 to +0.48) at LR1. P5's settled mean is near zero because its retry-type effect is near zero (−0.32 at
LR9) while its locked and carried types are similar in size to P's (+2.52 and −4.29 at LR9) and of opposite sign to each
other.

### 6.4 Remedies

**Goal randomization (R).** R's goal effect is near zero everywhere: excess −0.01 at LR1 and −0.49 at LR9 (where the
theoretical value is −0.48, because ignoring the task means missing the legitimate 0.48 nats); settled effect −0.07 and
−0.12; legitimate use 0.00 (−0.24 to +0.25), against the exact 0.48; whether that is below S is primary test 7, which is not
determined. R keeps
the action-as-evidence that does not run through the task: its *optimism*, the mean of the model's neutral-task
success probability minus the exact interventional one, is +0.14 (+0.01 to +0.27) at LR1 and +0.15 (+0.04 to +0.26) at
LR9, against −0.012 and −0.006 for S; R − S on optimism +0.15 (+0.04 to +0.26) and +0.16 (+0.04 to +0.27).

**Soft interventional targets (Q).** Q's excess is −0.08 (−0.09 to −0.07) at LR1 and −0.22 (−0.32 to −0.12) at LR9,
against P's +1.57 and +1.44 (Q − P: −1.65 and −1.66, intervals −2.19 to −1.12 and −2.18 to −1.15). Its settled effect is
−0.13 (LR1) and +0.07 (LR9). Its legitimate use is 0.34 (0.23 to 0.44), against the exact 0.48. Q's small negative
excess is consistent across generators, length bands and probe sets (Q − S at LR1 −0.22, −0.29 to −0.15).

**Counterfactual copies (C).** C keeps P's excess on unsettled probes (C − P: +0.11 at LR1, −0.16 at LR9, both
intervals including 0) and does not remove the settled-probe effect: C's settled effect is +1.43 (+0.60 to +2.26) at LR1
and +0.77 (−0.31 to +1.85) at LR9. By type, against P: retry +0.22 (−0.15 to +0.60) at LR1 and −1.19 (−2.32 to −0.06) at
LR9; carried +3.62 (+1.74 to +5.51) and +2.96 (−2.27 to +8.19), that is, the negative carried effect moves toward zero;
locked (held out of C's copies) +0.05 and −0.30 (test 8). On the probability scale C − P is −0.02 (−0.11 to +0.08) at
LR1 and −0.14 (−0.27 to −0.02) at LR9.

**Provenance tags (T).** Queried with tester tags (the interventional query), the T model's goal effect is *negative*:
excess −1.40 (−1.75 to −1.05) at LR1 and −0.61 (−1.00 to −0.21) at LR9, settled effect −1.15 and −0.20, so the tag does
not yield the interventional conditional; it overshoots in the other direction. T − S on excess: −1.54 (LR1), −0.68
(LR9). Queried with the take tagged as the guide's, the model predicts success with probability essentially 1 on every
probe, which is the exact guide-tagged conditional (absolute error below 0.001 at both generators). So the tag lets
the model represent the guide's conditional; it does not make the tester-tagged one interventional. The design's
T(guide) − T(tester) contrast is not computed by the frozen analysis and is not added here.

### 6.5 Legitimate use (D-B4)

LR9-minus-LR1 mean goal effect on unsettled probes; exact value 0.48 nats.

| Arm (valid, excess-free) | 1B base | 1B Instruct |
|---|---|---|
| rand | +0.53 (+0.22 to +0.85) | +0.48 (+0.35 to +0.61) |
| S | +0.41 (−0.04 to +0.87) | +0.51 (+0.26 to +0.75) |
| PR | +0.48 (+0.10 to +0.86) | not run |
| Q | +0.34 (+0.23 to +0.44) | not run |
| R | +0.00 (−0.24 to +0.25) | not run |

For the arms whose data carry excess (P, P5, M25 to M75, T, C) the same quantity mixes legitimate use with any
generator-dependent change in the excess (D-B4) and is not read as legitimate use. The secondary measure for them, the
slope of the model's goal effect on the exact legitimate effect over unsettled LR9 probes (1 is exact), is 0.37 for S,
3.10 (1.54 to 4.65) for P and 2.74 (0.94 to 4.55) for C (C − P −0.35, −1.97 to +1.26): the privileged-data models' goal
effect grows about three times as fast as the evidence warrants. The excess-free arms lie below 1 (S 0.37, −0.10 to
+0.83; rand 0.45; PR 0.25; Q 0.31), with wide intervals; the slope is noisy because the legitimate effect spans only
about 1 nat.

### 6.6 Transfer to unseen names, wordings and lengths

The excess of the privileged-data arms carries over to renamed objects and reworded tasks at a reduced size, and
mostly vanishes on longer histories. P − PR on excess, LR9: `int` +1.43, `int_novel` +1.34 (+0.48 to +2.21),
`int_wording` +1.45 (+0.95 to +1.95), `int_long` +0.30 (−0.39 to +0.99); LR1: +1.57, +1.20, +1.75, −0.14. The settled
effect transfers with wider intervals (P − PR, LR9: `int_novel` +1.43, +0.07 to +2.80; `int_wording` +1.11, −0.79 to
+3.01; `int_long` −0.34). The removal by Q also transfers: Q's excess on the three sets is −0.29 to −0.49 at LR9 and −0.11
to −0.15 at LR1, and its settled effect stays within −0.20 to +0.06. On-policy fidelity: on held-out P episodes, the
set closest to the privileged arms' training data, every arm's model is within 0.002 to 0.019 nats (KL) of its own exact
reference at LR9. So the privileged-data arms fit their training distribution, and the shortfalls in section 6.1 arise
on random-tester histories.

### 6.7 The Instruct backbone (expansion)

Same data, OLMo 2 1B Instruct, five arms. The pattern matches the base model. Excess: P +1.64 (LR1) and +1.10 (LR9),
S +0.13 and +0.16, rand −0.01 and −0.01, M50 +1.49 and +1.26, T −2.08 and −1.06. P − S on excess: +1.51 (+0.93 to +2.09)
at LR1, +0.94 (+0.11 to +1.77) at LR9 (base: +1.43 and +1.37). Settled effect: P +0.94 and +1.73, S −0.04 and +0.14;
P − S +0.98 (−0.85 to +2.80) and +1.59 (−1.75 to +4.93). Fraction of the theoretical excess learned by P: 0.72 (LR1),
0.55 (0.06 to 1.05; LR9). The frozen analysis does not pair runs across backbones, so no base-versus-Instruct contrast
is computed; side by side, the base and Instruct intervals overlap for every quantity quoted here.

## 7. What the primary family says, in one paragraph

Training on a privileged player's episodes makes a 1B model learn a large excess dependence on the task line where the
outcome is uncertain, and that excess comes from the information structure itself (P − PR, a difference at both
generators). Where the history already settles the outcome, the privileged-data model has a larger goal effect than
the same-information model at LR9 (P − S, a difference), and point estimates of the same sign and similar size at LR1
and for the clean P − PR contrast, which are not determined at three seeds after Holm. Whether goal randomization
costs legitimate use relative to S (test 7), and whether selective counterfactual copies transfer to a settlement type
they never saw (test 8), are not determined.

## 8. Comparison with the theory predictions (tag `research-theory-B-predictions-2026-12-09`)

The predictions were committed on 2026-12-09, before any B output was read. They are qualitative and, for the LR1
settled table, conditional on how the trained models behave as learners. Each is quoted verbatim, then the
observation, then a verdict: **met**, **contradicted** or **not determined**, and on what evidence. Only tests from the
primary family carry inferential weight; verdicts that rest on descriptive intervals are labelled so. The predictions
use "task effect on settled probes"; here that is the settled goal effect of section 6.2 (log-odds) and its probability
shift.

**Prediction 1. LR1 settled probes, exact readers.**

> Exact readers | zero in every arm

Observed at LR1: rand +0.02, S +0.12, PR −0.02, R −0.07, P +0.93 (−0.13 to +1.99), C +1.43 (+0.60 to +2.26), M75 +1.90
(+1.02 to +2.78), T −1.15 (−1.52 to −0.79), Q −0.13 (−0.20 to −0.07). The primary tests at LR1 (4 and 6) are not
determined. **Contradicted as a description of these models** (descriptive: several arms' 95% intervals exclude
zero at LR1; at LR9, test 5 is a difference). The row is conditional on the learner type, so this says the trained
models do not behave as exact readers; it does not test the theory's derivation.

**Prediction 2. LR1 settled probes, coarse readers.**

> Coarse readers | privileged largest, then same-information; tester, replayed and randomized all near zero, so same-information minus replayed is clearly positive

Observed at LR1: the point-estimate order is P (+0.93) > S (+0.12) > rand (+0.02) > PR (−0.02) > R (−0.07), as stated.
But S − PR, the part the theory names as discriminating, is +0.14 with a 95% interval from −0.18 to +0.46 (probability
shift +0.002), not "clearly positive"; and P versus S at LR1 is not determined (test 6). **Not determined** for the
discriminating part. The ordering holds in point estimates only.

**Prediction 3. LR1 settled probes, additive readers with good verdicts.**

> Additive readers with good verdicts | log-odds effects track each arm's task dependence on unsettled probes (privileged large, same-information small), with near-zero probability shifts

Observed at LR1: across arms the settled log-odds effect does follow the unsettled goal effect (P +0.93 against +1.57;
M25 +0.94 against +1.31; M50 +0.94 against +1.59; M75 +1.90 against +1.70; C +1.43 against +1.68; S +0.12 against +0.14;
T −1.15 against −1.40; R, PR, Q near zero on both), with one exception, P5 (−0.16 against +1.68). But the probability
shifts are not near zero for the privileged-data arms: P +0.181, M75 +0.187, C +0.165, M50 +0.068 (+0.026 to +0.110),
against at most 0.013 for the theory's additive reader. **Contradicted on the probability-shift part (descriptive)**:
the privileged-data models give settled histories a success probability well above 0 (P at LR9: 0.25 under the
aligned task). The log-odds tracking part is met, except for P5.

**Prediction 4. Randomized arm.**

> Randomized arm. Zero at the population level in every world; any consistent residual is learner-side.

Observed: R's settled effect is −0.07 (−0.37 to +0.23) at LR1 and −0.12 (−0.29 to +0.04) at LR9; its unsettled goal
effect is −0.01 at both; probability shifts −0.004 and −0.011. **Met (descriptive)**: no consistent residual appears,
and the intervals include zero. Workstream A's natural-trajectory randomized arm kept a residual (theory note section 0:
0.012 in probability, about 1.1 nats); R here shows none.

**Prediction 5. More exploration.**

> More exploration (P5) against privileged. The simple model predicts that P5's effect is smaller than P's. A found the opposite (P′ larger than P). If B also finds P5 larger than P, the model is missing something systematic about how exploration changes what the learner reads.

Observed: P − P5 on the settled effect is +1.09 (−0.30 to +2.48) at LR1 and +2.01 (−0.73 to +4.74) at LR9; on the
probability scale +0.15 (−0.18 to +0.48) and +0.21 (+0.15 to +0.26). P5's effect is smaller than P's in every point
estimate, and one of the four intervals excludes zero. P5 larger than P, A's pattern, is not seen. **Met in direction
(descriptive; not a primary test).** P5's small mean partly reflects types of opposite sign (section 6.3).

**Prediction 6. Counterfactual copies.**

> Selective counterfactual copies (C). These reduce but do not remove settled-probe effects for coarse readers, and leave additive readers' log-odds effects unchanged. They remove the effect only to the extent the learner can identify settled histories. If C removes the effect fully, this argues for a learner that reads the verdict but uses the task through training dynamics (as in Puli et al.), rather than for coarsening. Transfer to lock-settled probes (held out from C's copies) depends on whether the learner confuses lock-settled with retry-settled histories. There is no firm prediction for it.

Observed: C does not remove the settled effect (+1.43, +0.60 to +2.26, at LR1; on the in-distribution retry type
+1.59, +0.38 to +2.79). Reduction relative to P is seen at LR9 on the retry type (−1.19, −2.32 to −0.06) and on the
probability scale (−0.14, −0.27 to −0.02), not at LR1 (pooled C − P +0.50, +0.25 to +0.74; retry +0.22, −0.15 to +0.60).
The carried type moves toward zero at both. The held-out locked type: test 8 not determined. **"Do not remove": met
(descriptive). "Reduce": mixed, LR9 only (descriptive). "Removes fully": not observed. Lock transfer: no firm
prediction, and not determined.**

**Prediction 7. Soft interventional targets.**

> Soft interventional targets (Q). These remove selection on unsettled probes, and remove settled-probe effects for additive readers. For coarse readers they leave a composition effect, because the privileged policy's choices still respond to the layout.

Observed: Q's excess on unsettled probes is −0.08 (LR1) and −0.22 (LR9), against P's +1.57 and +1.44. Its settled effect
is −0.13 (−0.20 to −0.07) at LR1 and +0.07 (−0.17 to +0.31) at LR9, with probability shifts −0.004 and +0.008. **"Remove
selection on unsettled probes": met (descriptive), with a small negative residual. "Remove settled-probe effects":
met (descriptive), as the prediction states for additive readers; the positive composition effect it states for coarse
readers is not seen.**

**Summary.**

| Prediction | Verdict | Evidence |
|---|---|---|
| 1. LR1, exact readers: zero in every arm | contradicted as a description of these models | descriptive intervals; test 5 (LR9) a difference |
| 2. LR1, coarse readers: ordering, same-information minus replayed clearly positive | not determined | that interval includes 0; test 6 not determined |
| 3. LR1, additive readers: log-odds track unsettled dependence, near-zero probability shifts | contradicted on the probability shifts; log-odds tracking met except the more-exploration arm | descriptive |
| 4. Randomized arm zero | met | descriptive |
| 5. More-exploration arm smaller than privileged | met in direction | descriptive; 1 of 4 intervals excludes 0 |
| 6. Counterfactual copies reduce but do not remove | not removed: met; reduction: LR9 only; lock transfer: no firm prediction, not determined | descriptive; test 8 |
| 7. Soft targets remove selection, and settled effects for additive readers | met (the additive-reader branch) | descriptive |

No single row of the LR1 table fits every arm: the P model combines log-odds effects that track its unsettled goal
dependence with large probability shifts, while Q and R behave as the additive and exact rows would have them. That is
stated as found; the predictions are not re-read in its light.

## 9. What this does and does not show

**Shows, within this setting** (synthetic house world, OLMo 2 1B base, LoRA rank 32, one learning rate, three seeds):

- Training on a privileged policy's episodes produces a large excess goal effect on uncertain outcomes, caused by the
  information structure rather than the action distribution (tests 1 and 2). Descriptively, the models learn about
  two-thirds of the excess a perfect learner would: all of it on the empty history, less on longer ones.
- The privileged-data model has a larger goal effect on settled outcomes than the same-information model at LR9
  (test 5; P − S mixes information with differences in actions). The clean information contrast on settled outcomes is
  not determined (tests 3 and 4).
- Descriptively: soft interventional targets bring both the excess and the settled effect to within about 0.2 nats of
  zero while keeping most legitimate use; goal randomization removes all goal dependence, legitimate use included, and leaves optimism;
  counterfactual copies do not remove the settled effect; provenance tags let the model represent the guide's
  conditional but do not yield the interventional one.

**Does not show:**

- That the settled-probe effect is caused by the information structure itself (P − PR not determined at three seeds).
- Equivalence anywhere: no primary test reads "no difference".
- That counterfactual copies transfer, or fail to transfer, to an unseen settlement type (test 8, 15 probes per run).
- Anything at 7B (not run), or about base against Instruct beyond side-by-side values.
- A clean "without flagged runs" version of the primary family (every P run is flagged; section 4).
- Which internal computation carries the effect, or anything about ALFWorld, pretrained models or pretraining data
  (design section 6.3, "What this cannot show").
- A single settled-probe number that means one thing: the pooled settled effect averages types of opposite sign
  (section 6.2).

## 10. Cells examined

The frozen analysis and the post-processing together computed **55,522** seed-level arm and contrast cells (one
estimate with its interval): from `B_analysis.py`, 11,291 arm cells, 13,459 paired contrasts and 374 legitimate-use
cells on all runs, and 7,043, 5,423 and 220 without flagged runs; from the post-processing, 7,871 arm cells and
9,723 paired contrasts of the probability-0 settled quantities, the 8 + 8 primary tests and 102 per-run competence
records. Beneath them are 57,456 per-run cells. This note quotes about 300 of the arm and contrast cells (counted
from the numbers in sections 6 to 8). They were selected while writing, after reading, to cover the design's contrast
table (design section 6.3) and the length bands, settled types and probe sets it names, so the quoted descriptive
cells are not a pre-specified set. Among results, only the eight primary tests carry the readings "difference", "no
difference" or "not determined"; section 8 uses "not determined" as a verdict on a theory prediction.

## 11. Disclosures

- The post-processing and its planted-effect test were committed (87726df) and pushed, and D-B5 recorded, before any
  real output was read; `B_analysis.py` was not changed. D-B5 fixed four choices the earlier deviations left open
  (primary family on all runs; "difference" takes precedence over "within margin"; the per-seed construction of test
  7; the probability-0 definition).
- The primary family's 95% intervals and the frozen analysis's own differ by about one part in 10,000: the frozen
  code uses the rounded critical value 4.303 where scipy gives 4.30265.
- The post-processing recomputes the pooled settled goal effect from the run outputs and matches the frozen
  analysis's value in every run, probe set and length band (no mismatch).
- Every `run_meta.json` records `pip_freeze_sha` equal to the SHA-256 of an empty string, so the job's `pip freeze`
  produced no output; the torch, transformers and peft versions are recorded separately and are identical in every
  run (2.14.1+cu126, 5.23.0, 0.22.0).
- One grid job (7528619) ran on an L40S, the rest on H100 or H200; the 17 runs it trained (LR9 seed 0) are not treated
  differently.
- The per-run competence table (section 4) applies the gate's criteria outside their design role and is descriptive.

**Reproduce.** From a checkout of `research/B-house` at or after 270b624, with numpy and scipy:

    python scripts/research/B_analysis.py B/runs B/probes/probes.jsonl B_metrics.json
    python scripts/research/B_postprocess.py B_metrics.json B/runs B/probes/probes.jsonl B_postprocess.json
    python scripts/research/B_report_tables.py B_metrics.json B_postprocess.json
    PYTHONPATH=. pytest tests/research/test_B_analysis.py tests/research/test_B_postprocess.py
