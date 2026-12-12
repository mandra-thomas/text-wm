# W8c: a value-of-information planner, B2's replication seeds, a matched-action contrast, and a bridge from DR's coupling dose to planning

**Status: post hoc.** Designed on 2026-12-12, after the results of W8, W8b, W8LM, B2, DR and DK were read. The primary
family (section 6) is nevertheless confirmatory for new questions on new data: the planner is new, every episode set is
new, and none of the models used here (B2's seeds 3 to 14, DR's 150 scratch-platform models, W6's 120 models) has ever
driven a planner. The probe scores of these models are already known (B2, DR, DK), so W8c is not blind to how distorted
their predictions are on probes; it is blind to what that distortion does to planning. Changes after the freeze tag go to
`W8c_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8c/` (`core.py`: observation distributions, predictors, the value-of-information planner and the
episode loop; `lm.py`: OLMo runner; `sym.py`: symbolic-platform runner and DR retraining; `sim.py`: references and the
design simulation; `gate.py`; `analysis.py`), `tests/research/test_w8c.py`, `pace/research/W8c_*`. W8's frozen modules
(`wf/research/w8/`), B's house modules, and DR's, W6's and B2's modules (copied unchanged from
`research-DR-design-frozen-2026-12-12`; W6's files are byte-identical to `research-W6-design-frozen-2026-12-11`) are
imported and never modified.

**Priority.** Immediate: one GPU job (cap 6 GPU-hours) and CPU jobs in the cluster window.

## 1. Questions

W8 put B's trained world models into a simple planner in B's simulated house. Showing the privileged-data models (arm P)
the task line cost the planner about 5.6 points of success, because their optimism made it commit to a take too early
(W8, test T3). W8b showed that this *line cost* is specific to P: models trained on the same-information player's
episodes (S) lose nothing (P minus S +5.3 points, 95% interval +4.4 to +6.3). Both studies used one planner, B's three
training seeds, and comparators that differ from P in which actions were taken (S) or that failed basic competence (PR
seed 0, Q). The owner asked on 2026-12-12 for five extensions, in this order:

1. **A substantively different planner.** Does the line cost survive a planner that chooses among looks, checks and
   takes by their value of information, using the world model's predictions of what every action will show?
2. **Replication on more competent training seeds.** B2 trained 12 new seeds (3 to 14) of P and of PR and kept their
   adapters.
3. **A matched-action information contrast.** PR replays P's exact action sequences on freshly drawn houses, so P and PR
   differ only in whether the actions were informed by the hidden layout. P minus PR separates information access from
   action selection; W8 could not read it (PR seed 0 failed).
4. **B's 7B models (B7Bt).** Not feasible: B7Bt kept no adapters (section 11).
5. **A bridge from DR's coupling dose to planning.** DR trained small symbolic models on data in which the coupling
   between the player's intention and the outcome was set to five values, from anti-informed (the player takes its
   task's object where the take will fail) through uncoupled to informed. The size and the sign of the learned
   distortion followed the coupling. Do the size and the direction of that experimentally induced distortion change the
   planner's decisions and its success?

## 2. Relation to existing evidence

| Branch, note | What it found | What W8c uses or adds |
|---|---|---|
| `research/W8-planner`, `W8_results.md` | T3: P's line cost +5.6 (three seeds). T1 (P against PR) not determined: PR seed 0 failed. Recalibrating P's scores removed most of its cost, so the cost was a level error. The route was committing too soon. | W8's planner, configuration and code, unchanged, on new seeds and new episodes (test O1). |
| `W8b_results.md` | P's line cost replicated (+5.5); P minus S +5.3, attributable to P's training. PR, Q, R not competent in every seed. | The matched-action comparator PR, now on 12 seeds (O1, O2). |
| `research/W8LM`, `W8LM_results.md` | Qwen3-8B with stated rules: line cost +0.1 (no difference). Most of its line effect was legitimate. | Not repeated. |
| `research/B2-replication`, `B2_results.md` | 12 new seeds; P's excess on uncertain takes +1.66 (LR1) and +1.58 (LR9) nats; retry spread to settled failures; PR competent in 11 of 12 LR9 seeds (seed 8 fails B2's dynamics check); P and PR adapters kept (bf16). | The 24 LR9 adapters as world models. |
| `research/DR-dose`, `DR_results.md` | Scratch platform, 30 seeds × 5 arms: excess follows the coupling (slope 0.86 of the exact excess), reverses in the anti-informed arm (−1.93 against an exact −1.94), none when uncoupled; settled retries reverse too (−1.12 nats in rm1), negligible in probability. OLMo arm stopped at its competence gate. | DR's 150 models (retrained, section 4) as world models. |
| `research/DK-dissociation`, `DK_results.md` | In B2's P models a quarter of failed-retry probes are dissociated (registered, yet flipped to success by the line); W6's from-scratch P models lose the reading of settled failures instead. | Context for W6's exploratory arm. |
| `research/B7Bt` | 7B runs, scores only, no adapters. | Cannot be evaluated (section 11). |

**Boundaries.** DR2 (an OLMo version of DR, designed by another agent) may save adapters; W8c's OLMo runner can evaluate
them later, but no DR2 model exists before W8c's submission deadline (section 11). W5 (cross-policy evaluation) and SI2
(objective-side interventions) are not touched.

## 3. World, configurations and planners

**World (B's house, unchanged).** Six boxes, a key and a coin; each box locked with probability 0.2. In generator LR9 the
object the task names is present with probability 0.9 and the other with 0.5; in LR1 both with 0.5, so the task line
carries no information about the layout. A *look* reports each object in the box, missing each with probability 0.3; a
*take* works only if the object is there and the box is unlocked; a *check* reports whether the box is locked. B2's and
W6's models were trained on LR9 (the planner runs in LR9 for them); DR's on LR1 (the planner runs in LR1).

**Episodes (W8's construction).** A task, a house and a forced *prefix* of three random goal-relevant actions are drawn
together until the prefix has not taken the goal. Everything random, including the noise of the planner's own looks, is
fixed before the planner acts, so all predictors and planners on one episode set are paired episode by episode. Every
episode carries a hash of its specification.

**Two configurations.**
- *W8's configuration*: three forced steps, then three planner steps with at most two takes. Only the threshold planner
  runs here (test O1, a direct replication of W8's setting).
- *The paired configuration*: three forced steps, then two planner steps with one take. Both planners run here, on the
  same episodes and the same cached model scores (tests O2, O3, D+, D−). Two steps and one take make the
  value-of-information planner's full lookahead affordable for a 1B language model (section 10): its one decision is
  whether to take now, or to look or check first and then take.

**The threshold planner (W8's, unchanged).** It asks the model how likely a take of the goal from each box is to work,
takes from the best box if that is at least 0.5 or if it is running out of steps, and otherwise looks into the
lowest-numbered box not yet looked into.

**The value-of-information planner (new).** It asks the model for the predicted distribution over the outcome of each of
the 18 goal-relevant actions (6 looks, each with four possible reports: nothing, the key, the coin, both; 6 takes of the
goal: success or "Nothing happens."; 6 checks: locked or unlocked), and chooses the action with the highest predicted
probability of eventually taking the goal, by full lookahead over the remaining steps and takes (finite-horizon
expectimax). With $h$ the history, $s$ the steps left and $k$ the takes left, $\hat p$ the model's prediction,

$$V(h, s, k) = \max_a Q(h, a, s, k), \qquad V(h, s, k) = 0 \text{ if } s = 0 \text{ or } k = 0,$$

$$Q(h, \text{take } b, s, k) = \hat p(\text{success} \mid h, \text{take } b) + \bigl(1 - \hat p(\text{success} \mid h, \text{take } b)\bigr)\, V\bigl(h \cdot (\text{take } b, \text{fail}), s - 1, k - 1\bigr),$$

$$Q(h, a, s, k) = \sum_o \hat p(o \mid h, a)\, V\bigl(h \cdot (a, o), s - 1, k\bigr) \quad \text{for a look or a check.}$$

At the last step only takes are valued. Ties (within $10^{-9}$) go to a take, then a look, then a check, lowest box first:
a step is not spent on an action worth no more than committing now. A branch whose predicted probability is at most
$10^{-12}$ is not expanded (only exact predictors produce such branches). With exact interventional predictions this
planner is the Bayes-optimal policy for the episode's objective; a test checks its value against an independent
computation by sums over hidden states. Consequently, with this planner the *cost* of any predictor against the exact one
is a regret: it cannot be negative in expectation, whatever the direction of the distortion.

The language model is asked about an action with B's prompt (task line, history, "> action") and scored on each
possible reply, summed over the reply's tokens; the distribution is the softmax over replies. For a take this is exactly
W8's prediction (a test checks the prompts against W8's and the scores against W8's scorer). A symbolic model is asked by
appending the action's token and reading the next-token distribution over the outcome tokens; for a take this is W6's
log-odds through a sigmoid (test).

**What the design simulation showed about the two planners** (exact and planted predictors only; design episode sets that
no model sees; section 8 gives the numbers):

1. **The task line has no legitimate decision value in this world, for any planner that maximises success.** Given the
   history, the line changes only the prior probability that the goal object is in the house. Every quantity the planners
   compare (the success probability of each take, and the expected best take after each possible observation) is a sum
   over hidden states in which the goal is in some box, so the line multiplies all of them by one common factor and no
   comparison changes. The simulation confirms it: the goal-free planners (exact predictions without the line) choose
   exactly as the oracle planners (with it) in every episode, for both planners. So the goal-free control is a premise
   check, as in W8b, and any model's line cost is the harm of the line-induced distortion alone; nothing legitimate is
   lost by dropping the line.
2. **The two planners react to different kinds of distortion.** A uniform shift of every goal take's log-odds, upward or
   downward, costs the threshold planner when it crosses 0.5 (committing too soon), but leaves the value-of-information
   planner's choices almost unchanged, because it compares actions with one another rather than with a fixed threshold.
   Conversely, the value-of-information planner is much more sensitive to random prediction error (it takes the maximum
   over many noisy predictions, the "optimizer's curse"), and to a distortion that differs between settled and unsettled
   boxes.

This makes the planner contrast informative about *what kind* of distortion the task line induces, not only whether it
costs (section 5).

## 4. Models

**OLMo 2 1B (B2), the 24 LR9 adapters:** P and PR, training seeds 3 to 14, generator LR9, B2's recipe (LoRA rank 32,
learning rate $10^{-3}$, two epochs, 20,000 episodes). Base model `allenai/OLMo-2-0425-1B`, revision a1847dff. B2 kept a
bfloat16 copy of each final adapter (`adapter_final_bf16`); their SHA-256 sums, computed on 2026-12-12 before the design,
are in `pace/research/W8c_adapter_sha256.txt`, and are checked before every load.
- *Pre-freeze pipeline check* (job 7703994, no planner run with an adapter): the bf16 adapters of P and PR seed 3 rescore
  300 of B2's LR9 probes to B2's stored scores with median difference 0, maximum 0.09 nats and correlation 0.99999.
- *Competence (known before the design).* B2's frozen dynamics check passes for all 12 P runs and for 11 of 12 PR runs at
  LR9; PR seed 8 fails it. The primary tests use all seeds whose scoring check passes; a sensitivity analysis drops seed 8.
- *Not available:* B2 kept no adapters for S, Q or PRm, so the exposure-matched control PRm cannot be used.

**The symbolic platform, DR's 150 models:** W6's Transformer (2 layers, width 128, 0.41 million weights, atomic tokens),
started from W6's goal-free model of the seed and trained on DR's arm (rm1, rmh, r0, rph, rp1; odds ratios 1/8, 1/2.83, 1,
2.83, 8), seeds 0 to 29, generator LR1. DR saved no weights (`save_model` false). W8c trains each run again with DR's
recorded configuration (read from the run's `config.json`) and DR's code, changing only `save_model`, and compares the
new run's probe scores with DR's stored ones.
- *Pre-freeze reproduction check* (jobs 7703995 and 7704011): on DR's node type (AMD EPYC 7513), the retrained rp1 seed 0
  and rm1 seed 7 reproduce DR's stored scores exactly (maximum difference 0.0); on another node type (Intel Xeon 6972P)
  rp1 seed 0 did not (median difference 0.25 nats, correlation 0.95). The symbolic job is therefore pinned to DR's node
  type. Every run's reproduction is recorded; a run that does not reproduce exactly is still used, labelled a replicate of
  DR's recipe, and counted in the report.
- *Distortion of each model* is measured with DR's own per-run function on its own probe scores: the excess on open
  probes $E$ (nats), its probability version, and the goal effect on settled failed retries.

**The symbolic platform, W6's 120 models (exploratory):** W6's privileged (P) and replayed (PR) models, LR9, seeds 0 to
59, saved by W6. A matched-action contrast on a platform without pretraining; DK found that these P models lose the
reading of settled failures rather than override it.

**Why these and no others.** They are every model with saved weights that was trained on the house world with the
contrasts the owner asked for. No model is selected on its scores; the seed lists are fixed above.

## 5. Competing explanations and what each predicts

Write $c$ for a model's line cost (expected success without the task line minus with it, in points).

| Explanation | O1: P − PR, threshold, W8's configuration | O2: P − PR, value-of-information planner | O3: P, threshold − value of information | D+: rp1 − r0 | D−: rm1 − r0 |
|---|---|---|---|---|---|
| **I. Information, level.** Training on informed choices makes the line raise every goal take's predicted success by roughly the same log-odds (W8's recalibration result). | positive, about 5 points | about 0 | positive | small (the value-of-information planner ignores a level shift) | small |
| **II. Information, ranking and observations.** The line distorts how the model ranks boxes or actions: unequal shifts for settled and unsettled boxes, or, for P, predictions that a look will rarely find the goal (in P's data the player looks only when it does not know where the goal can be taken). Only the value-of-information planner uses look predictions. | positive | positive | negative | positive | about 0 (section 8) |
| **III. Action selection, not information.** P's line cost comes from which actions P's data contain (coverage, retries), not from informed choices. | about 0 (PR has P's actions) | about 0 | — | — | — |
| **IV. No decision crossed.** The distortion is real but moves no decision of either planner. | about 0 | about 0 | about 0 | about 0 | about 0 |
| **V. Direction-specific harm** (DR). Optimism and pessimism reach decisions through different routes, so one direction can cost and the other not. | — | — | — | the two differ | the two differ |

For DR, the perfect learner of each arm's data (the exact observational conditional, which the trained models learned at
0.7 to 1.0 of its size) gives a quantitative prediction for each arm and planner (section 8, table C). DR's trained models
are close to explanation I on open probes (a near-constant excess of about the exact size), with a smaller,
same-sign shift on settled retries. Under explanation I alone, D+ and D− would be small; the unequal shift between
settled and unsettled boxes (II) can make rm1 cost, because it lowers open boxes more than settled ones.

## 6. Estimands, primary family and statistics

For model $m$ (an arm and a training seed), planner, configuration, and episode $i$ of that seed's episode set, let
$x_i^{\text{with}}$ and $x_i^{\text{without}}$ be the expected success (the summed exact success probability of the takes
made) with and without the task line. The **line cost** in points is

$$c_{m} = \frac{100}{N} \sum_{i=1}^{N} \bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr).$$

Every model of one training seed faces the same episodes, so differences between models of a seed are paired by
episode. **The unit of replication is the training seed.**

**Primary family (Holm over five tests).** Each is a two-sided one-sample $t$ test on seed-level values $d_s$, with
$\bar d$ their mean and $s_d$ their standard deviation over $n$ seeds:

$$t = \frac{\bar d}{s_d / \sqrt{n}}.$$

| Test | Seed-level value $d_s$ | Seeds |
|---|---|---|
| O1 | P's line cost minus PR's, threshold planner, W8's configuration | B2 seeds 3 to 14 |
| O2 | P's line cost minus PR's, value-of-information planner, paired configuration | B2 seeds 3 to 14 |
| O3 | P's line cost under the threshold planner minus under the value-of-information planner, paired configuration (same episodes, same scores) | B2 seeds 3 to 14 |
| D+ | rp1's line cost minus r0's, value-of-information planner, paired configuration (LR1) | DR seeds 0 to 29 |
| D− | rm1's line cost minus r0's, value-of-information planner, paired configuration (LR1) | DR seeds 0 to 29 |

**Readings (fixed now).**
- *Difference (positive or negative):* Holm-adjusted $p \le 0.05$.
- *No difference:* not a difference, and the unadjusted 90% interval lies within ±2 points (W8's margin).
- *Not determined:* anything else. Absence of significance is never read as no difference.
- *Not computed:* fewer than 9 of 12 B2 seeds or 24 of 30 DR seeds; counts as $p = 1$ in the correction.
- If the seeds disagree in sign, that is stated first.
- *O1's precondition:* P's own line cost under W8's planner must replicate (95% interval over seeds above 0). If it does
  not, O1 reads "not interpretable" with its computed reading beside it.

**Seed inclusion.** A model whose scoring check (300 rescored B2 probes, W8's tolerance) fails is excluded and its seed
dropped from tests that need it. Nothing else excludes a seed from the primary tests. Sensitivity analyses (reported, not
in the family): without PR seed 8 (B2's dynamics check); without models whose look and check predictions are no better
than a constant (the observation check, section 9); for DR, without seeds in which a contrast's arm fails DR's dynamics
check.

**Secondary, pre-specified, no multiplicity correction** (each with an unadjusted reading):
- each arm's own line cost per planner and configuration (P, PR; the five DR arms; W6's P and PR);
- P − PR under the threshold planner on the paired configuration;
- DR: the mild arms (rph − r0, rmh − r0) and the direction asymmetry (rp1 − rm1), under each planner and configuration;
- the calibration diagnostic: P's cost with the line, raw minus after W8's two-parameter logistic map fitted on its
  stored probe scores against the exact answers (it needs the answers, so it is a diagnostic only);
- W6: P − PR under each planner (exploratory, matched-action contrast without pretraining).

**Exploratory, descriptive.** The DR bridge regression: across the 150 retrained models, and within each arm, the line
cost against the model's own measured excess $E$ and settled-retry goal effect (Pearson, Spearman, slopes on the positive
and the negative side). The five layers per arm (section 9). The perfect learners' line costs beside the trained
models'.

## 7. Outcome to interpretation

| Result | Meaning |
|---|---|
| O1 positive, precondition met | On 12 new seeds, the threshold planner pays for the task line more with P's models than with models trained on P's own action sequences replayed on other houses. The cost follows from the information P's choices carried about the hidden layout, not from which actions were taken (the matched-action contrast; PR also differs from P in how often takes succeed, which is itself what informed choices produce). |
| O1 no difference, precondition met | P's line cost is matched by PR's: the cost is not attributable to information. |
| O1 not interpretable | P's line cost under W8's planner does not replicate on B2's seeds; W8 and W8b's finding is then a property of B's three seeds. |
| O2 positive | The information-attributable line cost survives a planner that weighs looking against taking and is immune to level shifts: the line distorts the model's ranking, not only its level (explanation II). |
| O2 no difference | Under a value-of-information planner, P's line distortion costs no more than PR's: the harm is specific to threshold-like decision rules (explanation I). |
| O3 positive | The line costs P's threshold planner more than its value-of-information planner on the same episodes and scores: the planner matters, and the distortion is largely a level shift. |
| O3 no difference | Both planners pay about equally: the distortion is not merely a level shift. |
| O3 negative | The line costs the value-of-information planner more: the distortion is relative (settled against unsettled boxes, or looks), which a threshold rule is less sensitive to. |
| D+ or D− positive | Inducing a distortion of that direction through the data-generating coupling costs an optimal planner success, relative to no coupling. |
| D+ and D− both positive | Both directions of experimentally induced distortion cost planning; their sizes (secondary) say whether the direction matters beyond the magnitude. |
| One positive, the other no difference | The direction of the distortion, not only its size, decides whether it reaches decisions (explanation V). |
| D+ and D− both no difference | DR's distortion, although large in nats, reaches no decision of an optimal planner; consistent with DR's finding that it is negligible on the probability scale. |
| Not determined | The seeds could not tell; the interval is given, never read as no harm. |

**What W8c cannot show.** Anything about ALFWorld, other environments, pretrained models used off the shelf, agents with
their own policies, natural exposure (the prefix engineers exposure), or other planner configurations. P − PR is a
contrast of information *and* of outcome frequencies (informed choices succeed more often); it is matched on actions only.

## 8. Design simulation and precision

**What was run.** Exact, perfect-learner and planted predictors only; no trained model. Design episode sets 9027 (LR9)
and 9028 (LR1), 2,000 episodes per cell, never used by a model run (job 7704036, commit 3dff2d8 with the cache fix of
the next commit; the symbolic job repeats it at the frozen commit). The cost of a predictor is the oracle's expected
success minus its own, in points, paired by episode.

**Table A. The exact planners.** Expected success of the oracle:

| World | Value-of-information planner, paired configuration | Threshold planner, paired configuration | Threshold planner, W8's configuration |
|---|---|---|---|
| LR9 | 32.6% | 30.6% | 44.5% |
| LR1 | 16.7% | 15.5% | 22.8% |

The goal-free control costs exactly 0 and changes no decision in all six cells (section 3). The exact value-of-information
planner never checks; it looks first in 89% (LR9) and 95% (LR1) of episodes.

**Table B. Planted biases on goal takes, LR9, cost of the bias alone** (against the same predictor with the same noise and
no bias). "Noisy" adds one nat of random error per query.

| Bias | Value of information, paired | Threshold, paired | Threshold, W8's |
|---|---|---|---|
| +2 nats on every goal take, noiseless | 0.0 | 7.3 | 7.2 |
| −2 nats on every goal take, noiseless | 0.6 | 0.0 | 0.0 |
| +3 nats on settled-failing takes, noiseless | 11.2 | 11.8 | 25.6 |
| +2 nats on settled-failing takes, noisy | 2.0 | 2.5 | 5.0 |
| −2 nats on unsettled takes, noisy | 0.5 | 1.2 | 4.6 |
| one nat of noise alone (cost against the oracle) | 5.9 | 2.8 | 2.3 |

So the value-of-information planner ignores a level shift in either direction, pays for a settled-against-unsettled
shift much as the threshold planner does on the same configuration, and pays about twice as much for random error.

**Table C. Perfect learners (the theory reference).** Cost against the oracle, with the route.

| Learner of | World | Value of information, paired | Threshold, paired | Threshold, W8's |
|---|---|---|---|---|
| B's privileged player (P) | LR9 | 7.4 (takes first in 33% of episodes against the oracle's 11%; checks in 42%, against 0%) | 5.4 (takes first in 81%, against 10%) | 5.3 |
| B's same-information player (S) | LR9 | 0.0 | 0.0 | 0.0 |
| DR rm1 (anti-informed, strong) | LR1 | −0.2 | 0.0 | 0.0 |
| DR rmh | LR1 | −0.2 | 0.0 | 0.0 |
| DR rph | LR1 | 0.0 | 0.0 | 0.0 |
| DR rp1 (informed, strong) | LR1 | 4.5 (takes first in 97%, against 5%) | 0.0 | 0.0 |

PR's and r0's perfect learners are the oracle. Two features of this table set the predictions below.
- *A new route for P.* A perfect learner of P's data predicts that a look will rarely find the goal object, because in P's
  data the privileged player looks only when it does not know where the goal can be taken. Only the value-of-information
  planner uses look predictions, so it pays through a route the threshold planner never sees: it stops looking, and
  checks or takes instead.
- *An asymmetry for DR.* In LR1 the optimal planner looks first in 95% of episodes. Optimism (rp1) moves it to take at once;
  pessimism (rm1) pushes it toward the looking it already does, so it costs nothing. The threshold planner pays for no arm,
  because no DR learner's prediction crosses 0.5 in LR1 (DR's distortion crosses no decision of that planner).

**Predictions, written before any trained model drives either planner.**

| Test | Prediction | Basis |
|---|---|---|
| O1 | positive, about +5 points | W8b's P − PR (+5.1, B's seeds, descriptive); perfect learner 5.3; PR's line cost about 0 |
| O2 | positive under explanation II (perfect learner 7.4 if P's look predictions carry the line's distortion); about 0 under explanation I | Table C; W8's recalibration result |
| O3 | negative (about −2) under II, as the perfect learner; positive (about +5) under I | Tables B and C |
| D+ | positive, below the perfect learner's 4.5 (DR's rp1 models learned about 0.7 of the exact excess on open probes) | Table C, DR |
| D− | about 0 (perfect learner −0.2) | Table C |
| DR under the threshold planner (secondary) | about 0 for every arm | Table C |

The layers of section 9 decide between I and II independently of O2 and O3: explanation II predicts that P's look error
(predicted minus exact chance of seeing the goal) is more negative with the line than without it, and that P's runs with
the line check or take where the oracle looks.

**Precision.** For O1, W8b's three seeds put the seed-to-seed spread of P's line cost at 0.25 points and of P − S at 0.4
points, at 1,000 episodes: with 12 seeds a 5-point effect is certain to read as a difference. For the value-of-information
planner the simulation gives a per-episode spread of the cost of 0.2 to 0.3, so with 500 episodes a seed's line-cost
difference carries about 1.3 points of sampling error. Simulated chances (20,000 replications) for 12 seeds, by the true
difference and the spread of true values between seeds:

| True difference | Spread 0.5 points: difference (strictest / last Holm step); no difference | Spread 1 point | Spread 2 points |
|---|---|---|---|
| 0 | 0.01 / 0.05; 1.00 | 0.01 / 0.05; 0.98 | 0.01 / 0.05; 0.72 |
| 1 | 0.32 / 0.62; 0.75 | 0.22 / 0.48; 0.64 | 0.09 / 0.26; 0.39 |
| 2 | 0.95 / 0.99; 0.05 | 0.84 / 0.97; 0.05 | 0.46 / 0.76; 0.05 |
| 3 | 1.00 / 1.00; 0 | 1.00 / 1.00; 0 | 0.86 / 0.98; 0 |

For DR (30 seeds, 1,000 episodes, about 0.9 points of sampling error per seed), a 1-point difference reads as a difference
with probability 0.90 to 0.99 at a between-seed spread of 1 point, and also usually lies within the margin; such a result
reads "difference, within the margin: negligible".

## 9. Controls and the five layers

**Controls on the same episodes** (all CPU, at the frozen commit): the **oracle** (exact interventional predictions with
the line), the **goal-free control** (exact predictions without it), each platform's **perfect learners** (B's privileged
player at LR9; DR's four coupled arms at LR1; PR's and r0's perfect learners equal the oracle), and **planted** settled
biases (0 and 2 nats, one nat of noise) for the exposure and consequence measures. Every model run is paired with the
oracle by episode hash, or dropped and listed.

**Checks per OLMo model** (in the GPU job, before its runs): the adapter's SHA-256; the **scoring check** (300 of B2's
LR9 `int` probes rescored, against B2's stored scores, W8's tolerance: median absolute difference at most 0.25 nats, 95th
percentile at most 1.00, mean at most 0.15 in absolute value, correlation at least 0.99); the **observation check**: 240
fixed look and check queries on random-tester histories, asked without the line, scored by the mean Kullback-Leibler
divergence from the exact distribution, against a constant predictor that ignores the history. It is computed on
independent data and never on the treatment, and it decides only the sensitivity analysis.

**Checks per DR model:** reproduction against DR's stored scores (exact, or within W8's tolerance, or neither), and DR's
dynamics check on its own scores.

**The five layers,** reported per arm, planner and configuration (owner's requirement):
1. *Exposure:* the share of episodes with a decision at which a retry of a failed take, or a take from a box reported
   locked, could be avoided (availability), and the share in which a planted 2-nat excess on such takes changes the
   decision (consequence). Engineered by the prefix.
2. *Prediction error* at the first planner decision, with and without the line: open goal takes (model log-odds minus
   exact), settled-failing goal takes (mean predicted success), and looks (predicted minus exact probability of seeing
   the goal).
3. *Decision changes:* the share of episodes whose actions differ with and without the line, and how the run with the line
   first departs from the run without it (an earlier take, a later take, another box, another information action).
4. *Expected success* (the primary outcome), with and without the line, and its cost against the oracle.
5. *Realised success,* and the line cost on it.

## 10. Gates, cost, jobs and stopping

**Jobs (three queue slots).**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| W8c-prep | CPU, 24 cores | 1 h 30 min | tests; B2 references; OLMo smoke on CPU (P seed 3 then PR seed 3, both configurations, adapter swap); `gate.json` | none |
| W8c-lm | one H100 or H200 | 4 h 30 min | the 24 OLMo models: W8's configuration for all (O1), then the paired configuration seed by seed (O2, O3); then the analysis | afterok prep, and `gate.json` passing at the commit |
| W8c-sym | CPU, 24 cores, DR's node type | 10 h | DR retraining; DR and W6 references; the design simulation at the frozen commit; the 270 symbolic models' closed loops; then the analysis | afterok prep |

Both the GPU and the symbolic job end with the analysis, so whichever finishes last writes the complete report. The GPU
job starts no new model unit after 4 h 05 min, keeping 25 minutes for the analysis. Both use `--deadline`, so neither can
start after 12:00 EST on Dec 16.

**Gate** (`gate.json`, machine-checked, every input at the frozen commit): the smoke ran both configurations for P and PR
seed 3 with an adapter swap and wrote every file; both scoring checks passed; the planner's lockstep loop equals
one-episode-at-a-time runs, and W8c's threshold loop equals W8's; every adapter matches its SHA-256; in every B2 episode
set, availability of at least 50%, and consequence of at least 10% (W8's configuration) or 5% (the paired configuration).
On the reference sets these were 73% to 89% and 25% (W8's configuration) or 9% (paired) at the least. A failed gate stops the GPU
job (it exits without work) and its reservation is released. The symbolic job depends only on the tests passing.

**GPU cost, from the pre-freeze measurement** (job 7703994, H100): 234 queries (480 scored sequences) per episode per
line condition for the value-of-information planner, at about 1,440 sequences per second; about 23 queries per episode
for W8's configuration. Per model, allowing 20% for the adapter: paired configuration, 500 episodes, both line
conditions, about 6.7 minutes; W8's configuration, 1,000 episodes, both conditions and the calibrated view, about 2
minutes; checks under a minute. For 24 models about 3.6 hours. Time limit 4 h 30 min: **4.5 GPU-hours reserved**, plus
the 0.34 reserved for the pre-freeze check (it used about 0.04): 4.84 of the cap of 6.

**Scratch:** under 1.5 GB (scores, episode records, prompt logs, the 150 retrained DR models at 0.8 MB each). B2's, DR's
and W6's folders are only read.

**Retries:** one, for infrastructure failure only (node failure, out of memory), with identical code. A scientific gate
failure is never retried. If the GPU job reaches its stop time, the missing units are reported as not run and the tests
use the seeds that finished (subject to the minimum counts).

## 11. Not done, and why

- **B7Bt's 7B models.** B7Bt kept no adapters (scores only), so they cannot drive a planner. Retraining them is outside
  W8c's cap and window.
- **PRm, S and Q of B2.** No adapters were kept.
- **DR2 (OLMo dose arms).** Designed by another agent; no adapters will exist before W8c's submission deadline. W8c's
  OLMo runner (`wf/research/w8c/lm.py`) takes any adapter list with a SHA-256 manifest, so evaluating DR2's adapters, if
  saved, is a ready milestone: one GPU job of about 10 minutes per model, needing a new run list, a frozen addendum and the
  coordinator's approval.
- **The value-of-information planner on W8's configuration (three steps, two takes) with OLMo.** Full lookahead needs
  about 11,400 queries per episode, 50 times the paired configuration's: not affordable for OLMo. It is affordable for the
  symbolic models but was not added, to keep one paired configuration for every substrate.
- **LR1 OLMo models.** PR fails B2's dynamics check in half its LR1 runs.

## 12. Review responses

[TO BE WRITTEN AFTER THE REVIEWS]
