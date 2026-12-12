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
is a regret: it cannot be negative in expectation, whatever the direction of the distortion. (A *line cost*, the
difference between two predictors' costs, can be negative.)

In the paired configuration the planner makes one real choice: take now, or spend one step on a look or a check and then
take the best box. It is therefore a one-step value-of-information rule, which is exact for two steps. It also differs
from the threshold planner in *where* it looks: it values every box's look, while the threshold planner always looks into
the lowest-numbered unlooked box. With one take, a planner never retries its own failed take, so the settled-retry route
that B2 found acts only through failures already in the prefix (consequence 9% of episodes, against 25% in W8's
configuration).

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
   check, as in W8b, and for exact predictions nothing legitimate is lost by dropping the line. For a learned model the
   line cost is the cost of its errors with the line minus the cost of its errors without it (the "explore the house"
   prompt has errors of its own), so it can be negative; both costs are reported for every model (review M8).
2. **The two planners react to different kinds of distortion.** A shift of every goal take's log-odds by the same amount
   at every history, upward or downward, costs the threshold planner when it crosses 0.5 (committing too soon), but
   leaves the value-of-information planner's choices almost unchanged, because that planner compares actions with one
   another rather than with a fixed threshold. What the value-of-information planner compares, however, are take
   predictions at *different histories*: now, and after each possible look. A shift whose size varies with the history
   moves that comparison. The methodological review showed (with this design's own code, on exact and perfect-learner
   predictors only) that this is where a perfect learner of P's data costs the value-of-information planner: its take
   predictions alone, with exact looks, cost 6.9 of its 7.2 points; its look predictions alone 0.5; its within-history
   ranking of boxes 0.0; its per-history level alone 6.8. The planner is also much more sensitive to random prediction
   error (it takes the maximum over many noisy predictions, the "optimizer's curse").

So the planner contrast separates a distortion that is constant across histories from one that varies with the history,
not "level" from "ranking". Which component of a model's distortion carries its cost is decided by a pre-specified route
decomposition on each model's own predictions (section 6), not by the planner contrast alone.

## 4. Models

**OLMo 2 1B (B2), the 24 LR9 adapters:** P and PR, training seeds 3 to 14, generator LR9, B2's recipe (LoRA rank 32,
learning rate $10^{-3}$, two epochs, 20,000 episodes). Base model `allenai/OLMo-2-0425-1B`, revision a1847dff. B2 kept a
bfloat16 copy of each final adapter (`adapter_final_bf16`); their SHA-256 sums, computed on 2026-12-12 before the design,
are in `pace/research/W8c_adapter_sha256.txt`, and are checked before every load.
- *Pre-freeze pipeline check* (job 7703994, no planner run with an adapter): the bf16 adapters of P and PR seed 3 rescore
  300 of B2's LR9 probes to B2's stored scores with median difference 0, maximum 0.09 nats and correlation 0.99999.
- *Competence (known before the design).* B2's frozen dynamics check passes for all 12 P runs and for 11 of 12 PR runs at
  LR9; PR seed 8 fails it. Tests comparing P with PR (O1, O2) use the 11 seeds in which both pass (W8 and W8b required a
competent comparator; review M2); all 12 seeds are a sensitivity analysis. O3 (P only) uses all 12.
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

Write $c$ for a model's line cost (expected success without the task line minus with it, in points). The explanations
are stated along the axes the two planners and the route decomposition can actually separate (review M1).

| Explanation | O1: P − PR, threshold, W8's configuration | O2: P − PR, value of information | O3: P, threshold − value of information | Route decomposition of P's value-of-information line cost |
|---|---|---|---|---|
| **I. Constant shift.** The line raises P's goal-take log-odds by about the same amount at every history. | positive, about 5 | about 0 | positive, about 5 | nothing to decompose |
| **IIh. History-varying level.** The line's shift is larger at some histories than others (for P's data, smaller after looks that found nothing, since there looking is evidence that the goal cannot be taken). | positive | positive | about 0 or negative | the per-history level carries it |
| **IIr. Within-history pattern.** The line distorts how the model ranks boxes at one history (for example settled against unsettled boxes). | positive | positive | about 0 | the within-history pattern carries it |
| **IIo. Observations.** The line distorts what the model predicts looks and checks will show. | about 0 (that planner reads no look predictions) | positive | negative | the look and check predictions carry it |
| **III. Action selection, not information.** The cost comes from which actions P's data contain, not from informed choices. | about 0 (PR has P's actions) | about 0 | — | — |
| **IV. No decision crossed.** The distortion is real but moves no decision. | about 0 | about 0 | about 0 | — |

For DR the explanations concern the direction of the induced distortion:

| Explanation | D+: rp1 − r0 | D−: rm1 − r0 | Value-of-information line cost by the oracle's first action |
|---|---|---|---|
| **V1. Direction matters through the decision boundary.** In this configuration the optimal planner already looks first in 95% of LR1 episodes, so pessimism can cost only in the other 5%. | positive | about 0 | rm1's line cost is concentrated in episodes where the oracle takes first |
| **V2. Any distortion costs.** Both directions move decisions. | positive | positive | rm1's line cost spread over both strata |
| **IV. No decision crossed.** | about 0 | about 0 | — |

V1 is largely what the configuration implies (the perfect learners: rp1 4.5 points, rm1 −0.2; section 8). D− is
therefore a test of whether trained models behave like their perfect learners on the side the configuration protects,
not a test of direction in general; the stratified secondary carries the general question (review M6).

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

| Test | Seed-level value $d_s$ | Seeds | Margin |
|---|---|---|---|
| O1 | P's line cost minus PR's, threshold planner, W8's configuration | B2 seeds 3 to 14 without 8 (11) | 2 points |
| O2 | P's line cost minus PR's, value-of-information planner, paired configuration | the same 11 | 2 points |
| O3 | P's line cost under the threshold planner minus under the value-of-information planner, paired configuration (same episodes, same scores) | B2 seeds 3 to 14 (12) | 2 points |
| D+ | rp1's line cost minus r0's, value-of-information planner, paired configuration (LR1) | DR seeds 0 to 29 | 1 point |
| D− | rm1's line cost minus r0's, the same | DR seeds 0 to 29 | 1 point |

**Margins (review M10).** 2 points is W8's margin and about a quarter of the relevant perfect learner's cost in LR9 (P: 5.3
to 7.4 points). In LR1 the oracle's success is half as high and rp1's perfect learner costs 4.5 points, so the DR margin
is 1 point, the same fraction. D+ and D− subtract r0, whose expected line cost is 0 by construction, to remove any
task-line effect the symbolic platform shows without coupling (training noise in the line's embedding); each arm's own
line cost against 0 is a secondary.

**Readings (fixed now).**
- *Difference (positive or negative):* Holm-adjusted $p \le 0.05$. If, in addition, the unadjusted 90% interval lies
  within the margin, it reads *difference, within the margin: negligible*.
- *No difference:* not a difference, and the unadjusted 90% interval lies within the margin.
- *Not determined:* anything else. Absence of significance is never read as no difference.
- *Not computed:* fewer than 9 B2 seeds or 24 DR seeds; counts as $p = 1$ in the correction.
- If the seeds disagree in sign, the reading says so first.
- *O1's precondition:* P's own line cost under W8's planner must replicate (95% interval over seeds above 0). If it does
  not, O1 reads "not interpretable" with its computed reading beside it.
- *Attributable (O1, O2; W8b's rule, review M2).* A difference is called attributable only if the gap between P and PR
  *without* the line (their costs against the oracle) has a 90% interval within ±2 points; otherwise it reads
  "difference, not attributable: the two sides also differ without the line".
- *O3's companion condition (review M3).* A difference in O3 is qualified "the two planners' costs also differ without the
  line" unless the gap between the two planners' costs without the line (each against its own oracle) has a 90% interval
  within ±2 points.
- *Robustness (review M15).* Every primary test also reports a sign-flip permutation p-value (exact for 12 seeds, 20,000
  random flips for 30). It is reported, not used in the reading.

**Route decomposition (pre-specified reading, review M1).** For P (OLMo) and for every symbolic arm, on the paired
configuration, both planners are replayed on the same episodes, with and without the line, with four hybrids of the
model's own cached predictions and the exact ones (the exact ones under the run's own task line):
- *takes only:* the model's take predictions, exact looks and checks;
- *looks only:* exact take predictions, the model's look and check predictions;
- *pattern only:* the model's take log-odds minus, at each history, their mean excess over the exact log-odds on the
  unsettled goal takes, with exact looks and checks;
- *level only:* the exact take log-odds plus that per-history mean excess, on every goal take, with exact looks and
  checks.

With $\bar e(h)$ the mean, over unsettled goal takes $b$ at history $h$, of the model's log-odds minus the exact log-odds
(the exact probability clipped to [0.02, 0.98]), the level hybrid predicts $\operatorname{logit} \pi(h,b) + \bar e(h)$ and
the pattern hybrid $\hat\ell(h,b) - \bar e(h)$. Each hybrid's *share* is its mean line cost over seeds divided by the
model's. The reading, computed only when the model's own line cost under that planner is a positive difference that is not
negligible (unadjusted, with the platform's margin; confirming review N10):
- *history-varying level (IIh)* if the level share is at least 2/3 and the pattern share at most 1/3; *within-history
  pattern (IIr)* if the reverse; otherwise *level and pattern mixed*;
- *through look and check predictions (IIo)* if the looks share is at least 2/3 and the takes share at most 1/3;
  *through take predictions* if the reverse; otherwise *takes and looks jointly*.

For the threshold planner the same rule is applied, but its level label reads "per-history level (constant or varying;
this planner cannot tell them apart)", since that planner pays for a constant shift too (confirming review N2). A
constant shift (I) is identified by its signature in the tests: a positive O3 with a value-of-information line cost for
P that is not a difference. The hybrids need no extra model scoring: in the paired configuration every history a hybrid
planner can reach is a node of the model's own lookahead tree, already in its cache.

**Seed inclusion.** A model whose scoring check (300 rescored B2 probes, W8's tolerance) fails is not run (its units are
marked) and its seed is dropped from tests that need it. Besides PR seed 8 in O1 and O2, nothing else excludes a seed
from the primary tests. Sensitivity analyses: all 12 seeds for O1 and O2; without models whose look predictions are no
better than a constant (the observation check, section 9) for O2 and O3; for DR, without seeds in which a contrast's arm
fails DR's dynamics check on its own scores.

**Secondary, pre-specified, no multiplicity correction** (each with an unadjusted reading, margin 2 points for OLMo and
W6, 1 point for DR):
- each arm's own line cost per planner and configuration (P, PR; the five DR arms; W6's P and PR), and its costs with and
  without the line against the oracle;
- P − PR under the threshold planner on the paired configuration (this separates planner from configuration, review M4);
- DR: the mild arms (rph − r0, rmh − r0); the direction asymmetry (rp1 − rm1); the dose-response slope per sign (per seed,
  the least-squares slope of line cost on the magnitude of the arm's exact excess over r0, the mild and the strong arm,
  tested over seeds; review M11); and the line cost split by the oracle's first action (takes first or looks or checks
  first; review M6), each under every planner and configuration;
- the calibration diagnostic: P's cost with the line, raw minus after W8's two-parameter logistic map fitted on its
  stored probe scores against the exact answers (a diagnostic; it needs the answers). Pre-specified reading (review M19):
  if calibration removes most of the threshold planner's cost but not the value-of-information planner's, the remaining
  cost is not a constant shift;
- W6: P − PR under each planner (exploratory, matched-action contrast without pretraining).

**Exploratory, descriptive.** The DR bridge regression: across the 150 models and within each arm, the line cost against
the model's own measured excess $E$, its settled-retry goal effect, the slope of its excess over history length, and its
look error at the planner's own queries (Pearson, Spearman, slopes on the positive and negative side). Line cost is
expected to be a step function of the distortion (W8, lesson 1), so these are descriptive only. The five layers per arm
(section 9). The perfect learners' line costs beside the trained models'.

## 7. Outcome to interpretation

**O1 (threshold planner, W8's configuration, P − PR; expected positive: W8b's descriptive P − PR was +5.1).**

| Result | Meaning |
|---|---|
| Positive, attributable, precondition met | On 11 new seeds, the threshold planner pays for the task line more with P's models than with models trained on P's own action sequences replayed on other houses: the cost follows from the information P's choices carried (and the outcome frequencies those choices produce), not from which actions were taken. |
| Positive, not attributable | P's models are worse with the line, but P and PR also differ without it. |
| No difference | P's line cost is matched by PR's: not attributable to information. |
| Negative | PR's line cost exceeds P's. |
| Not interpretable | P's own line cost does not replicate on B2's seeds: W8 and W8b's finding is a property of B's three seeds. |
| Not determined, not computed | The seeds could not tell, or too few finished; the interval is given. |

**O2 and O3 jointly (value-of-information planner; P only for O3).** O2 asks whether the information-attributable line
cost survives the new planner; O3 whether the two planners pay differently for the same scores. The route decomposition
then says which component carries any value-of-information cost.

| O2 \ O3 | O3 positive | O3 no difference | O3 negative |
|---|---|---|---|
| **O2 positive** | The new planner pays, but less: part of P's distortion is constant across histories (I), part varies (decomposition) | Both planners pay about equally; the decomposition gives the route (IIh, IIr or IIo) | The new planner pays more: a history-varying level or the look route (decomposition) |
| **O2 no difference** | Read as explanation I (a shift constant across the histories the new planner compares, so the cost is specific to threshold-like rules) only if P's own value-of-information line cost (secondary) reads "no difference" and P − PR under the threshold planner on the paired configuration (secondary) is a difference. If P's own value-of-information line cost is a difference, P and PR both pay under the new planner: compatible with III (confirming review N5). If the threshold planner's P − PR on the paired configuration is not a difference, the cost is specific to W8's configuration | The line costs neither planner on the paired configuration beyond PR: check the threshold planner's P − PR there | Inconsistent unless PR also pays under the new planner; reported as found |
| **O2 negative** | PR pays more than P under the new planner; reported as found | reported as found | reported as found |

Any cell with "not determined" is reported as such, with its interval, and is not read. O3 "not computed" or O2 "not
computed" leave the joint reading open.

**D+ and D− (symbolic platform, value-of-information planner).**

| Result | Meaning |
|---|---|
| D+ positive, D− no difference | In this configuration, where the optimal planner already looks first in 95% of episodes, an informed coupling costs the planner and an anti-informed one does not (V1). Whether pessimism costs where the oracle takes first is in the stratified secondary. |
| D+ positive, D− positive | Both directions of induced distortion cost even here (V2). |
| D+ no difference | The informed distortion, large in nats, moves no decision of this planner (IV), unlike its perfect learner (predicted by the partial learners, section 8). If D− is also no difference, the primary DR tests say nothing about direction; only the stratified secondary does (confirming review N15). |
| D+ or D− negative | The line helps relative to the uncoupled arm (possible, since a line cost is not a regret). |
| Negligible, not determined, not computed | As defined in section 6. |

"Costs the planner" means relative to the uncoupled arm's line cost; the planner is optimal only with exact predictions.

**What W8c cannot show.** Anything about ALFWorld, other environments, pretrained models used off the shelf, agents with
their own policies, natural exposure (the prefix engineers exposure), or other planner configurations. P − PR is a
contrast of information *and* of outcome frequencies (informed choices succeed more often); it is matched on actions only.
The DR bridge is the planner's response to DR's coupling dose in one configuration; its direction finding is conditional
on that configuration's base rate of looking first.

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

PR's and r0's perfect learners are the oracle.

**Table D. Partial learners** (job 7704227 at c825cf1): every outcome distribution interpolated, in log space, between the
exact one and the perfect learner's at fraction $f$ (review M7). DR's trained models learned about 0.7 of the exact excess
on open probes (rp1 0.69, rm1 1.00); B2's P models' excess is about 1.6 nats on uncertain takes.

| Learner, fraction | Value of information, paired | Threshold, paired | Threshold, W8's |
|---|---|---|---|
| P, 0.5 | 7.4 | 2.1 | 2.0 |
| P, 0.7 | 7.4 | 5.1 | 4.9 |
| P, 1.0 | 7.4 | 5.4 | 5.3 |
| DR rp1, 0.5 | 0.2 | 0.0 | 0.0 |
| DR rp1, 0.7 | 0.3 | 0.0 | 0.0 |
| DR rp1, 1.0 | 4.5 | 0.0 | 0.0 |
| DR rm1, 0.5 / 0.7 / 1.0 | −0.2 / −0.2 / −0.2 | 0.0 | 0.0 |

The negative values for rm1 and rmh are sampling error: the per-episode spread of the cost is about 21 points, so the
standard error over 2,000 episodes is about 0.5 points; a cost under the value-of-information planner cannot be negative
in expectation (confirming review N16). The frozen design simulation also replays the four decomposition hybrids of the
perfect learners of P and of rp1 (confirming review), so that the basis of the decomposition prediction is produced by
the frozen code.

Three features of these tables set the predictions below.
- *P's route under the new planner* is the per-history level of its take predictions (section 3; the review's
  decomposition: takes alone 6.9 of 7.2 points, looks alone 0.5), and it is already complete at half the perfect
  learner's distortion. The threshold planner's cost grows with the fraction (2.1 at one half, 5.1 at 0.7).
- *DR's informed arm costs the new planner only near the full coupling.* Its cost is a step between 0.7 and 1.0 of the
  perfect learner (0.3 against 4.5 points). DR's trained rp1 models sit at about 0.7 on open probes, so the planner may
  well not be moved; but their excess also falls with history length faster than the exact one (DR's slope −0.195 per
  step against −0.080), which is exactly the kind of distortion this planner reads, so the trained models could cost
  more than the partial learner. The direction of that departure is not predicted.
- *An asymmetry for DR in this configuration.* In LR1 the optimal planner looks first in 95% of episodes. Optimism (rp1)
  moves it to take at once; pessimism (rm1) pushes it toward the looking it already does, so it costs nothing at any
  fraction. The threshold planner pays for no arm at any fraction, because no DR prediction crosses 0.5 in LR1.

**Predictions, written before any trained model drives either planner.**

| Test | Prediction | Basis |
|---|---|---|
| O1 | positive, about +5 points (expected: a replication) | W8b's P − PR (+5.1, B's seeds, descriptive); learners 4.9 to 5.3 at 0.7 to 1.0 |
| O2 | positive under IIh, at most about 7 points (an upper bound: 7.4 is the learners' cost with the line against the oracle, not a line cost, and PR's line cost is subtracted); about 0 under I | Tables C, D; the review's decomposition |
| O3 | negative (about −2 to −5) under IIh; positive (about +5) under I | Table D |
| Route decomposition, P, value of information | history-varying level, through take predictions | the review's decomposition of the perfect learner |
| D+ | small: no difference or negligible under the 1-point margin if the trained rp1 models behave like the 0.7 partial learner (0.3); positive only if their history-varying excess moves the planner more | Table D |
| D− | about 0 (every rm1 learner −0.2; expected) | Tables C, D |
| DR under the threshold planner (secondary) | about 0 for every arm | Tables C, D |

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
   exact, mean and spread), settled-failing goal takes (mean predicted success), and looks (predicted minus exact
   probability of seeing the goal). Each run is compared with the exact values under its own task line (the goal-free
   values for the run without the line; review M5), and the run without the line also against the values with it.
3. *Decision changes:* the share of episodes whose actions differ with and without the line, and how the run with the line
   first departs from the run without it (an earlier take, a later take, another box, another information action).
4. *Expected success* (the primary outcome), with and without the line, and its cost against the oracle.
5. *Realised success,* and the line cost on it.

## 10. Gates, cost, jobs and stopping

**Jobs (three queue slots).**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| W8c-prep | CPU, 24 cores | 1 h 30 min | tests; B2 references; OLMo smoke on CPU (P seed 3 then PR seed 3, both configurations, adapter swap, decomposition hybrids); `gate.json` | none |
| W8c-lm | one H100 or H200 | 5 h | the 24 OLMo models, interleaved by seed (P and PR on the paired configuration, then on W8's), with P's decomposition hybrids; then the analysis | afterok prep, and `gate.json` passing at the commit |
| W8c-sym | CPU, 24 cores, DR's node type (feature `cpu-amd`, which on ICE selects only the four AMD EPYC 7513 nodes, `sinfo` 2026-12-12) | 10 h | DR retraining; DR references; the 270 symbolic models' closed loops and hybrids; the analysis; then the W6 references, the design simulation at the frozen commit, and the analysis again | afterok prep |

- **Run order (review M12).** The OLMo run list is interleaved by seed (P on the paired configuration, P on W8's, PR on
  the paired, PR on W8's), so a time limit removes whole seeds from every test, and each adapter is loaded once per seed
  (confirming review N13).
- **Stop time.** The GPU job starts no new model unit after 4 h 25 min. A unit started just before that (at most about 9
  minutes for P's paired configuration with its hybrids) still leaves over 25 minutes for the analysis (confirming
  review N7). A unit not
  started is marked `NOT_RUN.json` and listed in the report (review I1, I9).
- **Deadlines.** Both jobs use `--deadline`, so neither can start after 12:00 EST on Dec 16.
- **Failures.** In the prepare job only the tests are fatal: a failure of the references, the smoke or the gate leaves
  no passing `gate.json`, so the GPU job exits without work, but the symbolic job still runs (review I6). In the symbolic
  job only the final analysis is unguarded; a failed stage is logged and the later stages still run (review I5).
- **Commit.** Each job reads the checkout's commit once and passes it to every program, which refuses anything but a
  40-character commit (review I10).
- **The report.** Both the GPU and the symbolic job end with the analysis. Each writes its own folder
  (`analysis_<job>`) and then replaces the files of `analysis/` one by one, atomically; the report states the job and
  time that wrote it and lists every unit not used, with the reason (review I8, I9).

**Gate** (`gate.json`, machine-checked, every input at the frozen commit): the smoke ran both configurations for P and PR
seed 3 with an adapter swap and wrote every file; both scoring checks passed; the planner's lockstep loop equals
one-episode-at-a-time runs, and W8c's threshold loop equals W8's; every adapter matches its SHA-256; in every B2 episode
set, availability of at least 50%, and consequence of at least 10% (W8's configuration) or 5% (the paired configuration).
On the reference sets these were 73% to 89%, and 25% (W8's configuration) or 9% (paired) at the least. A failed gate
stops the GPU job (it exits without work) and its reservation is released. The symbolic job's exposure on LR1 is not
gated; it is reported (review M18).

**GPU cost, from the pre-freeze measurement** (job 7703994, H100): 234 queries (480 scored sequences) per episode per
line condition for the value-of-information planner, at about 1,440 sequences per second; about 23 queries per episode
for W8's configuration. Per model, allowing 20% for the adapter: paired configuration, 500 episodes, both line
conditions, about 6.7 minutes; W8's configuration, 1,000 episodes, both conditions and the calibrated view, about 1.5
minutes now that the first-decision diagnostics are batched (review I7); the decomposition hybrids for P's 12 models,
CPU work on cached scores, about 1 to 2 minutes each. For 24 models about 3.6 to 3.9 hours. Time limit 5 h: **5.0
GPU-hours reserved**, plus the 0.34 reserved for the pre-freeze check (it used about 0.04): 5.34 of the cap of 6.

**Scratch:** under 1.5 GB (scores, episode records, prompt logs, the 150 retrained DR models at 0.8 MB each). B2's, DR's
and W6's folders are only read.

**Retries:** CPU jobs, one, for infrastructure failure only, with identical code. The GPU job is **not** retried
automatically: one retry of a 5-hour job would exceed the cap (confirming review N3). If it fails for infrastructure, a
resubmission with `-t 0:39` (the 0.66 GPU-hours left in the cap) resumes from the finished units, and only by the
coordinator's decision. A scientific gate failure is never retried.

## 11. Not done, and why

- **B7Bt's 7B models.** B7Bt kept no adapters (scores only), so they cannot drive a planner. Retraining them is outside
  W8c's cap and window.
- **PRm, S and Q of B2.** No adapters were kept, so the exposure-matched control PRm cannot be used.
- **DR2 (OLMo dose arms).** DR2 (jobs 7704251 and 7704252, submitted by another agent) will keep 56 bf16 adapters (five
  arms and a goal-free start, seeds 100 to 107) if its calibration and competence gates pass, at the earliest late on
  Dec 12 or Dec 13. A conditional bridge (an afterok dependency plus a check of DR2's gate file) would need the paired
  configuration for 40 coupling-arm adapters: about 7 GPU-minutes each, about 4.7 GPU-hours, against the 0.66 left in
  W8c's cap. It is therefore not submitted. W8c's OLMo runner (`wf/research/w8c/lm.py`) takes any adapter list with a
  SHA-256 manifest and would need only a new run list, the LR1 world and a frozen addendum: a ready, costed milestone.
- **The value-of-information planner on W8's configuration (three steps, two takes).** Full lookahead needs about 11,400
  queries per episode, 50 times the paired configuration's: not affordable for OLMo. For the symbolic models the model
  queries would be affordable, but the exact references (oracle and perfect learners) for 90 episode sets would take
  about 13 CPU-hours more, and the review (M6) asked for it as an option, not a requirement. Deferred: a costed milestone
  that would show whether D−'s expected null survives a horizon at which the oracle takes first more often.
- **An off-the-shelf 7B or 8B model (W8LM's Qwen3-8B) in the new planner** (review M17). It cannot answer P − PR, the
  question the owner asked about scale; W8LM found no line cost for it with the threshold planner; and W8c's remaining
  cap (0.66 GPU-hours) is below one such run with full lookahead. Not done.
- **LR1 OLMo models.** PR fails B2's dynamics check in half its LR1 runs.

## 12. Review responses

Two independent reviews of commit e8c00ca, saved verbatim: `review_W8c_method_2026-12-12.md` (M) and
`review_W8c_implementation_2026-12-12.md` (I). Fixes are in commit cd6515e and later, before the freeze; no trained model
had driven a planner.

**Methodological review.**

| Finding | Response |
|---|---|
| M1 (fatal) The planner contrast does not separate level from ranking; the stated route for P is wrong | Adopted. Explanations restated (I constant shift, IIh history-varying level, IIr within-history pattern, IIo observations; section 5); section 3's account corrected with the reviewer's decomposition; a pre-specified route decomposition with four hybrids and a numerical rule (section 6), run for P and every symbolic arm on cached scores, at no extra scoring cost; O3's rows rewritten (section 7). |
| M2 Comparator competence and attributable rules dropped | Adopted. O1 and O2 use the 11 seeds where both P and PR pass B2's frozen dynamics check (all 12 as sensitivity); attributable condition restored for O1 and O2. |
| M3 O3 confounded by noise sensitivity and the prompt without the line | Adopted: O3 is qualified unless the planners' costs without the line agree within ±2 points; costs with and without the line, and the spread of each prompt's log-odds error against its role-matched exact value, are reported; the I/II reading rests on the decomposition. |
| M4 O2's null confuses planner and configuration | Adopted: O2's "no difference" is read as planner-specific only if the threshold planner's P − PR on the paired configuration is a difference (section 7). O1 kept as the replication the owner asked for. |
| M5 Layer 2 uses the wrong reference without the line | Fixed: role-matched exact values recorded and used; the aligned reference reported beside them. |
| M6 DR direction reading fixed by the configuration | Adopted: rows reworded to "in this configuration"; explanation V1 states it; stratified secondary by the oracle's first action. The value-of-information planner on W8's configuration for symbolic models is deferred with its cost (section 11). |
| M7 D+ prediction rests on the wrong quantity | Adopted: predictions re-derived from partial learners (section 8); history slope of the excess and look error added to the bridge regression. Simulating DR's measured history slope was not added. |
| M8 Line cost overclaimed as harm of the distortion alone | Reworded (section 3); costs with and without the line reported for every model. |
| M9 Outcome table incomplete; overclaims | Adopted: O1 rows completed, joint O2 × O3 table, DR rows including negative, "negligible" defined in section 6, "optimal planner" qualified. |
| M10 Margin borrowed | Adopted: 2 points for O1 to O3 (a quarter of P's perfect-learner cost), 1 point for D+ and D− (a quarter of rp1's). |
| M11 Magnitude only exploratory; linear models | Partly adopted: a per-seed dose-response slope per sign on the arms' exact excess is a secondary; the bridge regression is labelled descriptive. The smallest flipping planted distortion is shown by section 8's planted tables rather than a new history-varying grid. |
| M12 Run order risks losing O2, O3 | Adopted: interleaved by seed; time limit 5 h; diagnostics batched. |
| M13 Node pin optional | Fixed: the constraint is in the submit script; every run's reproduction is recorded and counted. |
| M14 Observation check poor for checks | Adopted: competence on looks only; checks reported. |
| M15 Thin variance estimates | Assumptions stated in section 8; sign-flip permutation p-values reported for every primary test. |
| M16 One-step rule; single take mutes retries | Stated in section 3. |
| M17 Qwen3-8B | Answered in section 11. |
| M18 LR1 exposure not gated | Reported in the report's exposure section; not gated, since the DR tests do not depend on the OLMo gate. |
| M19 Calibration diagnostic under-used | A pre-specified reading added (section 6). |
| M20 Near-certain tests | Stated: O1 is expected positive, D− expected about 0 (section 8). |
| M21 D± differenced against r0 | Reason stated (section 6). |

**Implementation review.**

| Finding | Response |
|---|---|
| I1 (blocker) Stop-time path crashes; analysis never runs | Fixed: the unit folder is created first and the marker write cannot raise; the GPU script continues to the analysis whatever the loop's exit; a test covers it. |
| I2 Prediction error against the wrong exact distribution | Fixed (as M5), with a test that exact predictors show zero error in both roles. |
| I3 DR dynamics-check sensitivity missing | Implemented for D+, D−, the mild arms and the asymmetry. |
| I4 Node not pinned | Fixed (as M13). |
| I5 A non-primary failure loses the DR loops | Fixed: order DR references, loops, analysis, then W6 references and the design simulation (guarded), and the analysis again. |
| I6 Prepare failure cancels the symbolic job | Fixed: only the tests are fatal in the prepare job. |
| I7 Per-episode diagnostic calls | Fixed: batched per round. |
| I8 Two analyses race | Fixed: per-job folder and atomic replacement; the report states which job wrote it. |
| I9 Missing units not listed | Fixed: every expected unit not used is listed with its reason. |
| I10 git rev-parse failures | Fixed: commit read once in the job script and passed in; programs refuse a malformed commit. |
| I11.1 Query counts | Fixed: one shared counter. |
| I11.2 No rescoring after reload | Not adopted: the adapter's SHA-256 is checked at every load and the swap code is W8's, tested in the smoke. |
| I11.3 Failed models still run | Fixed: such a model's units are marked and skipped. |
| I11.4 Probe file not checked in retraining | Fixed: SHA-256 compared with DR's record. |
| I11.5 Float16 weights | Noted: W6's saved models are float16; DR's distortion metrics come from the retrained model's float32 scores. |
| I11.6 References reused without commit check | Not adopted: every submission uses a new run folder (the submit script refuses an existing one). |
| I11.7 O3 observation sensitivity | Added. |
| I11.8 Sign disagreement order | Fixed: the reading begins with it. |
| I11.9 One bad DR model stops the report | Fixed: per-model errors are recorded. |
| I11.10 Pruning asymmetry | No action (harmless, as the review says). |

**Confirming review** (`review_W8c_confirm_2026-12-12.md`, of commit 6965673): M1 and I1 confirmed fixed. New findings,
all answered before the freeze:

| Finding | Response |
|---|---|
| N1 Analysis crashes on a DR metric error | Fixed (tested). |
| N2 Threshold planner's decomposition mislabelled | Fixed: its own labels (tested); the fifth hybrid suggested as optional was not added, since O3's signature separates I. |
| N3 GPU retry exceeds the cap | The GPU job is not retried automatically (section 10). |
| N4 Promised quantities missing | Added to the layers and the report: the error spread and the run without the line against the values with it. |
| N5 One joint cell not specific to I | Cell conditioned on P's own value-of-information line cost; "O2 negative" row completed. |
| N6 Hybrid failure discards the unit | Hybrids in their own `try`, with an error file. |
| N7 Stop-time reserve | Stop at 4 h 25 min. |
| N8 Wrong reason for models never started | Fixed. |
| N9 Reading assembled by string surgery | Rebuilt from qualifiers in a fixed order. |
| N10 Decomposition rule wording and DR margin | Fixed (positive and not negligible; DR margin 1). |
| N11 Sign-flip p not in the report | Column added. |
| N12 Scope of the node constraint | Checked: `cpu-amd` selects only the four EPYC 7513 nodes. |
| N13 Adapters loaded twice per seed | Run order changed. |
| N14 Stale text | Fixed. |
| N15 Null D+ leaves direction open | Stated in section 7. |
| N16 Negative learner costs | Standard error stated (section 8). |
| O2 prediction quantity; decomposition basis | Reworded as an upper bound; the frozen design simulation replays the learners' hybrids. |
