# DR3p: does the direction and size of DR3's learned distortion change planning errors and regret?

**Status.** Design for review, written on 2026-12-13 before any DR3 adapter has driven a planner. Branch `research/DR3p`,
cut from `research/DR3` (b229f47). This is item 2 of the owner's sprint of 2026-12-13 (addendum 6). **Post hoc in
origin.** DR3p was designed after DR3's results (dose slope 0.90, full reversal in rm1, settled failures large in nats
and tiny in probability) and after W8c's, W8d's and W8e's planner results had been read. Its primary family is
nevertheless confirmatory for a new question on new data: no DR3 adapter has ever driven a planner, every episode set is
new, and the tests, margins, predictions and outcome table below are fixed here first. The only GPU work before the
design is two contrast-blind timing smokes (section 10). They used the uncoupled arm only and the neutral line only, and
ran no planner. Changes after the freeze go to `DR3p_deviations.md` before the affected results are read.

**Code.** `wf/research/dr3p/` (configuration, stratified episodes, references and design simulation, exact policy values,
packed-prefix scorer, GPU runner, analysis), `scripts/research/DR3p_power.py`, `pace/research/DR3p_*`,
`tests/research/test_DR3p.py`. W8's and W8c's modules (`wf/research/w8/`, `wf/research/w8c/`) are copied byte for byte
from `research-W8c-design-frozen-2026-12-12-r1`, and a test checks their SHA-256 sums. The planners are W8c's, unchanged.
The house world, DR's coupling family and DR's exact references are DR3's own modules, which are byte-identical to the
copies at W8c's freeze tag (checked on 2026-12-13).

## 1. The question

The owner asked (addendum 6, item 2): "Test whether the direction and magnitude of learned predictive distortion
causally translate into different planning errors and regret."

DR3 trained Qwen3-1.7B-Base with LoRA on B's house world in five *coupling arms* and kept all 138 adapters. In every arm
the player chooses each action with the same probability at every history, so the visible behaviour is identical. The
arms differ only in how the player's decision to take its task's object is coupled to whether that take will succeed.
That coupling ranges from strongly anti-informed (rm1: the player tends to take its object where the take will fail,
odds ratio 1/8) through uncoupled (r0) to strongly informed (rp1, odds ratio 8).

The arm was assigned at random before training, and every arm saw the same tasks, layouts and random numbers. A
difference between arms in how a planner fares is therefore a causal effect of the training data's coupling. DR3
showed what that coupling did to the models' predictions:
- the learned *excess* (the part of the task line's effect on predicted success beyond what the evidence justifies)
  follows the coupling with slope 0.90;
- it reverses in rm1;
- it is concentrated on the *aligned* line, the task line that names the queried object;
- it varies with history length more strongly than the exact conditional does.

DR3p asks what that does to decisions. The causal chain is arm, then distortion, then decisions. DR3p measures the
first and last links directly, under a planner whose optimal behaviour is known exactly. It does not separately
identify the middle link; section 12 says what the route decomposition adds.

**Two sub-questions.**
1. *Direction.* Does the sign of the distortion change the kind of planning error? An optimistic model should commit to
   a take before looking (a *premature commitment*). A pessimistic model should gather information where taking at
   once is optimal (a *deferred commitment*).
2. *Magnitude.* Does the size of the distortion change regret, and is the dependence the same on both sides?

**Terms.**
- *Planner*: W8c's value-of-information planner, described in section 3. W8c's threshold planner is a secondary.
- *Oracle*: the same planner with exact predictions under the task line. With exact predictions, the
  value-of-information planner is the Bayes-optimal policy, so its cost against the oracle is a *regret* in the strict
  sense.
- *Line cost*: the regret with the task line minus the regret without it (with the neutral line "explore the house"), as
  W8c defined it.
- *Stratum T*: the episodes in which the oracle's first planner action is a take. *Stratum L*: the episodes in which it
  is a look or a check (section 5).

## 2. Existing evidence and what DR3p adds

| Study | What it found | What DR3p uses or avoids |
|---|---|---|
| DR3 (`DR3_results.md`) | Excess follows the coupling, slope 0.90; rm1 reversed (−1.86 nats); r0 none; excess on the aligned line; in rm1 the aligned line flips 19% of unsettled decisions toward failure and 46% of certain-success decisions; settled failures large in nats, tiny in probability. | The 138 adapters, their SHA-256 manifest, DR3's stored scores for the scoring check, DR3's competence verdicts as recorded, DR3's exact excess as the dose. |
| W8c (`W8c_results.md`) | Value-of-information planner, paired configuration. On DR's 0.41M-weight symbolic models: both directions cost (rp1 − r0 +2.0, rm1 − r0 +0.9 points); the threshold planner pays only for anti-informed coupling; P's cost runs through a history-varying level of take optimism. The DR bridge's predictions failed. | The planners, the paired configuration, the line cost and its decomposition, all unchanged. W8c's per-seed records give the SDs for power (section 11). DR3p does not rerun any W8c model. |
| W8d, W8e (`W8e_results.md`) | At 1B (OLMo, B2's P models), the counterfactual settled-prediction cost is +4.9 points; the settled route deployed is below 1 point. | Not repeated. DR3's settled failures are tiny in probability (at most 0.0002 aligned success on retries), so the settled route is not a DR3p question. |

**What is new.** W8c's dose bridge used a symbolic Transformer without pretraining, which learned 0.69 of the excess on
the informed side and 1.00 on the anti-informed side. DR3's adapters are a pretrained language model, with dose-graded
distortions measured on 23 seeds per arm. Their probe-level decision consequences are strongly asymmetric: rm1 flips
decisions, rp1 almost never does. DR3p adds two things W8c could not read:
- *Stratified episode sets.* In LR1 the oracle takes first in only 5.7% of episodes (section 5), so W8c's episode sets
  gave a deferred commitment almost no room to appear. DR3p fixes the share of each stratum in advance.
- *Exact policy values* (section 6). They remove the outcome noise that W8c's path measure carries.

**Boundaries.** Three other studies run in this sprint, and DR3p does not do their work:
- ESp (evidence registration against selective suppression) re-scores DR3's adapters on probes;
- DR3x studies DR3's settled-retry and certain-success anomalies;
- W2s2 works on the coded world.

DR3p reads only planner outcomes, and only from DR3's coupling arms (plus, as an optional extension, the
legitimate-information arm).

## 3. World, configuration and planners (W8c's, unchanged)

**World.** B's house: six boxes, a key and a coin; each box is locked with probability 0.2. A look reports each object in
the box but misses it with probability 0.3. A take works only if the object is there and the box is unlocked. A check
reports whether the box is locked. In generator LR1 both objects are present with probability 0.5, so the task line
carries no information about the layout. DR3's coupling arms were trained in LR1, and DR3p runs them there.

**Paired configuration.** Each episode has three forced random prefix steps, then two planner steps with one take.

**The value-of-information planner.** It asks the model for the predicted distribution of the outcome of all 18
goal-relevant actions (six looks with four possible reports, six takes, six checks). It chooses the action that
maximises the predicted chance of eventually taking the goal, by full lookahead (expectimax). Ties go to a take. Its
lookahead tree at the first planner decision has 234 queries: 18 at the root, then the six goal takes at each of the 36
histories a look or a check can lead to. The tree does not depend on the model, so every model is asked exactly the same
queries.

**The threshold planner.** It takes from the box with the highest predicted success if that is at least 0.5, or if it is
forced (the last step). Otherwise it looks into the lowest-numbered box it has not yet looked into. It reads the same
cached predictions.

**A structural fact that shapes the predictions** (found in this design's simulation, section 8). In the paired
configuration the oracle takes first only when information has exactly zero value. In practice this means the goal
object was seen in a box during the prefix (the exact success is then 0.8, or 1.0 if the box was checked unlocked). No
look or check can then improve the take, because the object cannot be elsewhere.

So a *deferred* commitment in stratum T is costless in expectation. A pessimistic planner that checks the box first and
then takes it has the same expected success as one that takes at once. It loses only if, after the check or look, it
takes a different box.

A *premature* commitment in stratum L forgoes information that has positive value, so it costs.

The direction of the distortion should therefore change the kind of error in both directions. Regret, however, can
follow only the optimistic direction, except through box-choice errors. This is a feature of the configuration, stated
before any data. DR3p tests it rather than assuming it.

## 4. Models

**Arms.** DR3's coupling arms with their exact excess on DR3's main probe file. The excess is the dose variable of every
slope below. In the table, "Exact excess" is DR3's perfect-learner excess in nats, and "Probability" is the same excess
on the probability scale.

| Arm | Coupling | Exact excess (nats) | Probability | DR3's learned excess (nats) |
|---|---|---|---|---|
| rm1 | strongly anti-informed (1/8) | −1.948 | −0.178 | −1.86 |
| rmh | mildly anti-informed (1/2.83) | −0.962 | −0.091 | −0.84 |
| r0 | uncoupled | 0 | 0 | +0.02 |
| rph | mildly informed (2.83) | +0.887 | +0.096 | +0.78 |
| rp1 | strongly informed (8) | +1.588 | +0.197 | +1.31 |

The legitimate-information arm r0_LR9 (random tester under LR9, where the task line genuinely carries information) is
an optional extension (section 10).

**Seeds.** DR3's main seeds in DR3's assignment order, 1401, 1402 and onward. Seed 1400 is excluded in advance, because
its r0 run is the only DR3 run that failed DR3's competence definition (`DR3_metrics.json`, `per_run_competence`), and
every primary test needs r0.

**Competence, reused as it is.** DR3's per-run competence verdicts (DR2's four criteria, neutral line) are read from DR3's
metrics file and never recomputed or relaxed. A model that DR3 recorded as not competent is excluded and listed; on the
listed seeds there is none. The minimal and full versions use the first 10 seeds of that order, all of which are
competent in every arm.

**Per-model checks** (in the GPU job, before the model's unit):
- *Adapter hash.* The SHA-256 against DR3's manifest (`runs/ADAPTERS.sha256`).
- *Scoring check.* 300 of DR3's own probes for the arm's world, stratified as W8's check, are rescored with W8c's scorer
  and compared with DR3's stored aligned-line scores. W8's tolerance applies: median absolute difference at most 0.25
  nats, 95th percentile at most 1.0, mean at most 0.15 in absolute value, correlation at least 0.99. A model that fails is
  not run, and its seed drops out of every test that needs it.
- *Observation check.* W8c's: looks and checks on fixed histories under the neutral line, scored against a constant
  predictor. It is a sensitivity analysis only.

**Why these models and no others.** They are every adapter trained with DR's coupling family. Arms and seeds are chosen
by the version's budget and fixed in advance (section 10), never by any planner outcome.

## 5. Episodes: stratified sets

For training seed $k$, candidate episodes are drawn in W8c's way (`make_spec`, episode seed $21000 + k$) in order. The
exact oracle's first planner action is computed for each candidate; this needs no model. The first $N$ candidates whose
oracle opens with a take form stratum T, and the first $N$ whose oracle opens with a look or check form stratum L, with
$N = 100$ in both versions. Every episode carries W8c's specification hash, and the set is rebuilt and checked against
it at every use.

All arms of a seed share the seed's set, so every arm comparison is paired by episode. Each model's runs with and
without the line share it too.

The *natural share* of stratum T, $w_T$, is the number of T candidates among all candidates examined, pooled over the
version's seeds. The design set gives $w_T = 0.057$ for LR1. Natural-distribution quantities are the stratified
estimates

$$\bar y_{\text{nat}} = w_T\, \bar y_T + (1 - w_T)\, \bar y_L .$$

Why stratify. The oracle takes first in about one LR1 episode in 18. A deferred commitment can occur only there, so on
W8c's natural sets it had almost no room to appear. With equal strata, both kinds of commitment error have equal room.
Regret is then re-weighted to the natural distribution, so it keeps W8c's meaning.

## 6. Measures and estimands

For model $m$ (an arm and a seed), planner, task-line role $r$ (aligned, with the line; neutral, without it) and episode
$i$:

**Take-first share.** Let $t_i^{r} = 1$ if the planner's first action is a take. The model's first decision is made at
the same history as the oracle's (the prefix is forced), so

$$d_T = \bar t^{\text{al}}_T - \bar t^{\text{neu}}_T, \qquad d_L = \bar t^{\text{al}}_L - \bar t^{\text{neu}}_L$$

are the line's shift of the take-first share within each stratum. In stratum L any take first is premature, so $d_L$ is
the line's change in premature commitments. In stratum T any look or check first is deferred, so $-d_T$ is the line's
change in deferred commitments. The **signed commitment shift** is

$$S = \tfrac12\,(d_L + d_T),$$

positive when the line makes the planner commit earlier and negative when later. Because the oracle's action is the same
with and without the line, $S$ equals the line's change in premature minus deferred commitments, averaged over the two
strata.

**Exact policy value and regret.** At every history the planner can reach, its action is the one it chooses from the
model's cached predictions. Each outcome of that action is weighted by its exact interventional probability given the
history (`wf/research/dr3p/policy.py`). The resulting expected number of successful goal takes, $v_i^{r}$, is the
expectation of W8c's path measure over every layout and look outcome consistent with the prefix. It is the same
estimand without the outcome noise. With $v_i^{\star}$ the oracle's value, the regret and the **line cost**, in points,
are

$$R^{r} = 100\,\Bigl(w_T\, \overline{(v^{\star} - v^{r})}_T + (1 - w_T)\, \overline{(v^{\star} - v^{r})}_L\Bigr), \qquad c = R^{\text{al}} - R^{\text{neu}} .$$

Because the oracle is Bayes-optimal, $R^{r} \ge 0$ in expectation. The line cost $c$ can have either sign.

**Also computed (secondary).**
- W8c's path line cost (expected success of the takes made) and realised line cost, both natural-weighted, for
  comparison with W8c.
- First-decision departures from the oracle: agree, premature, deferred, other box, other information action.
- Decision changes with and without the line.
- Strict settled-failing takes.
- Each arm's regret with and without the line.

**Unit of replication.** The training seed. The dose slope of seed $s$ over a set of arms $A$ with doses $x_a$ is the
least-squares slope

$$b_s = \frac{\sum_{a \in A} (x_a - \bar x)(y_{a,s} - \bar y_s)}{\sum_{a \in A} (x_a - \bar x)^2},$$

where $y$ is the quantity being related to the dose.

## 7. The primary family (confirmatory; value-of-information planner; Holm over four)

Each test is a two-sided one-sample $t$ test on the seed-level values (W8c's), with $t = \bar d / (s_d/\sqrt n)$.

| Test | Seed-level value | Arms (full version / minimal version) | Margin |
|---|---|---|---|
| H1, direction | slope of the signed commitment shift on the exact excess | five coupling arms / rm1, r0, rp1 | 0.02 per nat |
| H2, reversal | rm1's shift of the take-first share in stratum T minus r0's | rm1, r0 | 0.05 |
| H3, magnitude, informed side | slope of the line cost on the exact excess | r0, rph, rp1 / r0, rp1 | 0.5 points per nat |
| H4, magnitude, anti-informed side | slope of the line cost on the absolute exact excess | r0, rmh, rm1 / r0, rm1 | 0.5 points per nat |

In the minimal version H3 and H4 are two-point slopes: the arm's line cost minus r0's, divided by the arm's exact excess.

**Readings** (W8c's, fixed now):
- *Difference (positive or negative)* if the Holm-adjusted $p \le 0.05$. If, in addition, the 90% interval lies inside the
  margin, it reads *difference, within the margin: negligible*.
- *No difference* if it is not a difference and the 90% interval lies inside the margin.
- *Not determined* otherwise. Absence of significance is never read as no difference.
- *Not computed* if fewer than 8 seeds have every arm the test needs. It then counts as $p = 1$ in the correction.
- If seeds disagree in sign, the reading says so first.
- A sign-flip permutation $p$-value is reported beside each test (exact up to 14 seeds) but not used in the reading.

**Conditions** (W8c's attributable rule and W8e's regret condition):
- *Attributable.* A difference in H1 or H2 is qualified "not attributable: the arms also differ without the line" unless
  the same slope or contrast computed on the neutral line's take-first shares has a 90% interval inside the margin. For
  H3 and H4 the same rule applies to the slope of the regret without the line.
- *Regret condition, H3 and H4.* A positive difference is described as regret against the optimal planner only if the
  slope of the regret *with* the line has a 95% interval above 0. Otherwise it reads "not shown as regret". This is
  W8c's lesson from W6: a line cost can arise from a regret that falls without the line.

**Margins.**
- 0.02 per nat is about 7 share points across the whole dose range, which is a quarter of the take-first shift of the
  0.83 partial learner of rp1 (section 8).
- 0.05 is five points of stratum-T decisions.
- 0.5 points per nat gives about 0.8 to 1.0 points at the strong arms. That is W8c's DR margin of one point.

## 8. Accounts, design simulation and predictions

**Competing accounts.** "Premature commitments" and "deferrals" are as defined in section 6.

| Account | H1 | H2 | H3 | H4 |
|---|---|---|---|---|
| D1. Direction maps onto the kind of commitment error: optimism makes the planner take before looking, pessimism makes it look before taking | positive | negative | positive | about 0 (deferral is costless here) |
| D2. Distortion acts only through box choice (a within-history pattern), not through commitment | about 0 | about 0 | either | either |
| D3. The value-of-information planner reads differences between histories, not levels. A shift that is the same at the histories it compares (length 3 now, length 4 after a look) moves nothing | about 0 or weak | about 0 | about 0 | about 0 |
| D4. Any distortion costs (W8c's symbolic result, V2) | positive | either | positive | positive |
| D5. No decision crossed: DR3's distortion is real but too small or too uniform to move this planner | about 0 | about 0 | about 0 | about 0 |

**Design simulation** (CPU, exact and perfect or partial learners only; no trained model; design set LR1, episode seed
29031, 300 + 300 episodes; `refs.py design`, job 7721699). *Partial learners* interpolate every outcome distribution, in
log space, between the exact one and the perfect learner's, at DR3's measured fraction of the exact excess (rm1 0.96,
rmh 0.88, rph 0.88, rp1 0.83) and at 0.5. The table gives take-first shares (the oracle has T 1.00 and L 0.00) and W8c's
path cost against the oracle in L, in points:

| Predictor | Take-first share in T | Take-first share in L | Path cost in L |
|---|---|---|---|
| Perfect learner of rm1 (any fraction 0.5 to 1) | 0.15 | 0.00 | −0.45 |
| Perfect learner of rmh | 0.15 | 0.00 | −0.45 |
| Perfect learner of rph (any fraction) | 1.00 | 0.00 | −0.61 |
| Perfect learner of rp1 | 1.00 | 0.97 | +3.79 |
| rp1 at DR3's fraction 0.83 | 1.00 | 0.37 | +1.76 |
| rp1 at 0.5 | 1.00 | 0.00 | +0.37 |

The negative costs are sampling noise of the path measure; exact policy values are in `design.json` once the frozen
design job reruns.

Reading of the table:
- Every learner of an anti-informed arm defers in stratum T, at every fraction from 0.5 to 1. After a check, a learner
  of rm1 data predicts the now-certain take at 1, against about 0.36 before it, so checking first looks better to it.
- Every learner of an informed arm commits prematurely in stratum L, but only near the full coupling. That is a step
  function, as in W8c.
- Deferral costs nothing in expectation.
- Under the threshold planner only the rm1 learner at fraction 0.96 or more defers (take-first in T 0.12), and no
  learner costs anything.

**What DR3's trained models add to these references.** W8c's trained symbolic models departed from their perfect
learners in both directions. The trained rm1 models did not defer (stratum-T take-first shift −0.03, computed for this
design from W8c's run records), yet they cost 0.9 points. DR3's models differ from the learners in three ways:
- the history-length gradient of their excess is 1.4 to 2 times the exact one;
- certain successes are predicted at about 0.77, not 1, without the line;
- in rm1 the aligned line pushes certain successes down to 0.53.

The value-of-information planner in stratum T compares taking a seen box now (rm1 aligned, at about 0.38) with checking
it and then taking it (about 0.8 × 0.53 ≈ 0.42), which is a narrow margin. Whether DR3's rm1 models defer is therefore
genuinely open, and H2 is the test that can falsify D1's reversal.

**Predictions** (scored mechanically by `analysis.score_predictions`):

| | Prediction | Confirmed if | Falsified if |
|---|---|---|---|
| P1 | H1 positive: the commitment shift follows the coupling | H1 reads difference (positive), not negligible | no difference, negligible or negative |
| P2 | H2 negative: rm1's line makes the planner defer where taking is optimal | H2 reads difference (negative), not negligible | no difference, negligible or positive |
| P3 | H3 positive: optimism costs regret, rising with the dose | H3 reads difference (positive), not negligible, and the regret condition holds | no difference, negligible or negative |
| P4 | H4 no difference: pessimism costs little regret in this configuration | H4 reads no difference or negligible | H4 reads a non-negligible difference |

Any other reading leaves a prediction undecided.

**Outcome to interpretation.**

| H1 | H2 | H3 | H4 | Meaning |
|---|---|---|---|---|
| positive | negative | positive | no difference / negligible | D1 throughout. The direction of the learned distortion determines the kind of planning error: optimism leads to premature commitment, pessimism to deferral. Regret follows the direction whose error forgoes information. In this configuration, a pessimistic model's errors are costless. |
| positive | negative | positive | positive | Direction sets the kind of error, and both directions cost. Pessimism costs through something other than deferral; the decomposition and the first-departure counts say what (other-box errors would mean a within-history pattern). |
| positive | not determined / no difference | positive | any | Optimism produces premature commitment and regret. DR3's pessimistic models do not defer measurably, as in W8c's symbolic models, so the reversal of the decision error is not shown. |
| no difference / negligible | any | any | any | DR3's dose-graded distortion does not move this planner's commitment (D3 or D5); any regret runs through box choice. |
| any | positive | any | any | rm1's line makes the planner commit earlier where it should: a reversal of D1's prediction. Reported as found. |
| — | — | not shown as regret, or not attributable | — | The line cost reflects a regret that changes without the line, or arms that differ without it. The cost is not read as harm of the distortion. |
| not determined, not computed | | | | As defined in section 7, with the interval reported. |

"Costs" means relative to the uncoupled arm, in this world and configuration. Nothing here speaks to other worlds,
planners, horizons or scales.

## 9. Efficiency: what was investigated and what is used

**One base model load and adapter swaps.** The base model is loaded once per job. Each adapter is swapped in with W8c's
pattern (SHA-256 check, `load_adapter`, `set_adapter`, `delete_adapter`). Measured on an H200: 0.52 s per swap (0.50 to
0.67 s over 10 swaps in the two smokes). The first wrap took 0.77 s and 0.56 s; the base load took 4.0 s and 1.6 s; the
backbone fetch with its SHA-256 check took 10 s.

**Exact caching.**
1. Each model's whole lookahead tree, unpruned, is scored once per role. Both planners, the policy values and the four
   decomposition hybrids then read that one cache. No later step scores anything.
2. The caches are saved, so the CPU analysis job computes policy values and hybrids. This takes the planner and hybrid
   arithmetic off the GPU node.
3. The oracle, goal-free and perfect-learner references are computed once per seed's episode set, on CPU, and shared by
   every arm of that seed.
4. What cannot be shared: predictions across arms (different adapters) and across roles (different prompts). Every
   query is distinct across episodes, so caching across episodes saves almost nothing (the root and child histories
   differ by the prefix).

**Batched inference: the packed-prefix scorer, and why it is not used** (a pre-freeze engineering finding).
- *Design.* All queries of one history node share their task line and history, about three quarters of every
  sequence's tokens. DR3p built a scorer that puts each node's shared prefix once in a row, followed by every
  continuation, with a 4D attention mask and restarted position ids (`pack.py`). Token identity with the unpacked
  tokenization is checked node by node.
- *CPU test.* On a tiny random Qwen3 with the real Qwen3 tokenizer it matches W8c's scorer to below $10^{-3}$, and a
  broken mask is detected.
- *Smoke 1 (job 7721714).* With W8c's bfloat16 vocabulary head, the packed scorer ran at about 1,120 sequences per second
  against 355 for W8c's scorer (cold). Its agreement with W8c's scorer on 824 reply scores failed the tolerance fixed
  before the smoke: median $1.2\times10^{-5}$ nats, but 95th percentile 0.23 against the limit of 0.10, and maximum
  0.50. The differences are bfloat16 rounding of the logits (steps of 0.125 to 0.25 nats at logit magnitudes 16 to 32),
  amplified by a different but equivalent attention path.
- *Fix tried (coordinator's condition).* The reply-position projection, logsumexp and log-softmax were moved to float32,
  and the tolerance was not loosened.
- *Smoke 2 (job 7721794).* The packed scorer ran at about 2,100 sequences per second (13.0 to 13.3 s per 28,800
  sequences after the first adapter).
  It and a second new scorer, which computes the head only at reply positions (unpacked), now agree with each other
  within the tolerance (95th percentile 0.064). Both still differ from W8c's scorer by the same amount (95th percentiles
  0.168 and 0.161). The residual is W8c's own bfloat16 head, which DR3's stored scores share: W8c's scorer reproduces
  DR3's stored scores with median 0.000.
- *Rule applied (fixed before smoke 2).* The study uses whichever scorer meets the tolerance against W8c's scorer.
  Neither new scorer does, so **DR3p scores with W8c's scorer (`score_pairs`, unchanged) and is costed at its measured
  rate**. The packed scorer stays in the code for the agreement record only.
- *The smoke-1 slowdown* (15 s for the first adapter, 27 to 29 s for the others) did not recur in smoke 2. There the mask
  is built on the GPU, rows are padded to a multiple of 16, and every adapter took 13.0 to 16.6 s, and a repeat of the first adapter's
  pass after the other scorers ran took 13.0 s. The slowdown was the CPU-built mask together with memory
  fragmentation, not the adapter swap.

## 10. Cost, versions, jobs and gates

**Measured rates (H200; Qwen3-1.7B-Base with a DR3 adapter; the code path the study uses).**
- *W8c's scorer, warm (smoke 2):* 4,800 sequences in 5.62 s, about 850 sequences per second. The unpacked gather scorer
  ran at the same rate (858 per second on 28,800 sequences, twice), so W8c's scorer is bound by the forward pass, not by
  its full-vocabulary head. In smoke 1, cold, W8c's scorer ran at 355; the study's job warms up during its gate.
- *DR3's own Qwen scoring log (DR3's scorer, a different code path), for comparison:* 15,120 sequences in 23.8 s per run,
  about 635 per second, on H200s (138 runs, 23.6 to 24.2 s).
- *Per-model overhead:* about 10 s (swap 0.5, scoring check 0.8 warm, observation check about 1, cache and record
  writing, planners on the cache).
- *Per job:* about 3 minutes for fetch, load, gate and first-model warm-up.

**Per model.** An episode needs 480 sequences per role (18 root queries with 48 replies, and 216 child takes with 432),
so 960 for both roles. At 850 per second that is 1.13 s per episode. A model with 200 episodes (100 + 100) costs about
226 + 10 = 236 s.

**The two versions.** Both use DR3's seeds in DR3's order from 1401, 100 + 100 episodes, the value-of-information and
threshold planners, both roles, and W8c's scorer.

| Version | Arms | Seeds | Models | Model-hours (measured rate) | Job limit and reservation |
|---|---|---|---|---|---|
| Minimal | rm1, r0, rp1 | 10 (1401 to 1410) | 30 | 30 × 236 s = 1.97 h | 2 h 25 min: **2.4 GPU-h** |
| Full | rm1, rmh, r0, rph, rp1 | 10 (1401 to 1410) | 50 | 50 × 236 s = 3.28 h | 3 h 50 min: **3.8 GPU-h** |
| Optional extension to either | + r0_LR9 (legitimate-information control, LR9 sets) | 10 | +10 | +0.66 h | +0.7 GPU-h |

The limits allow 20% above the measured rate, plus the fixed overhead. The analysis is a CPU job (about 20 minutes at 24
cores for 50 models).

Why these arms and seeds, before any planner outcome:
- *Minimal.* The two strong arms and r0 carry every primary test (H1 as a three-point slope; H3 and H4 as contrasts with
  r0). The power simulation (section 11) shows that ten seeds give H1, H2 and H3 near-certain detection under the
  predicted effects. Two more seeds buy little, so the budget goes to arms in the full version, not seeds.
- *Full.* The mild arms add the monotonicity and dose-shape question: whether the commitment shift and the regret are
  graded or step-like, as the partial learners suggest. H1 then becomes a five-point slope.
- *Fewer episodes, not fewer seeds.* 100 per stratum keeps the per-seed sampling SD of $d_T$ below about 0.05. It is
  stated in the power assumptions.

**Jobs (at most 3 queue slots).**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| DR3p-prep | CPU, 24 cores | 40 min | tests; stratified episode sets for the version's seeds; oracle, goal-free and learner references; the design simulation at the frozen commit; `prep_ok.json` | none |
| DR3p-gpu | one H200 | the version's limit | the gate; then the models, interleaved by seed (all arms of seed 1401, then 1402, and so on), so that a time stop removes whole seeds; analysis not run here | afterok prep |
| DR3p-analysis | CPU, 24 cores | 1 h | policy values, hybrids, references, primary family, report | afterany gpu |

- **Stop time.** No new model starts after the limit minus 8 minutes. A model not started gets `NOT_RUN.json`.
- **Deadlines.** Every job is submitted with `--deadline=2026-12-16T12:00:00`.
- **Retries.** None automatic for the GPU job. One retry of a CPU job for an infrastructure failure only.

**Gate (`gate.json`, machine-checked at the start of the GPU job; a failure means the job exits without work):**
1. the backbone's provenance (FAM's fetch with its SHA-256);
2. every adapter of the version present and matching DR3's manifest;
3. DR3's metrics file at its recorded SHA-256 (`dd885c95…`), with the version's models all recorded as competent;
4. every episode set and oracle reference present, at the frozen commit, reproducing its specification hashes;
5. the first model's scoring check passing;
6. the lockstep loop and the policy-value replay agreeing on the first action for the first model's first 20 episodes.

A model whose own scoring check fails later is skipped and listed; the gate is not re-read.

**Storage.** Per model about 15 MB (cache and records): 0.5 GB for the minimal version and 0.8 GB for the full one, under
2 GB. DR3's folder is only read.

## 11. Power and precision

**Assumed seed-level SDs.** They come from W8c's symbolic DR runs: per-seed SDs of the take-first shifts by oracle
stratum and of the line costs, computed for this design from W8c's run records on ICE. These are not new data about DR3's
models. They are rescaled to DR3p's episode counts.

| Quantity | rm1 | rmh | r0 | rph | rp1 |
|---|---|---|---|---|---|
| Shift of take-first share in T | 0.10 | 0.08 | 0.05 | 0.07 | 0.07 |
| Shift of take-first share in L | 0.04 | 0.03 | 0.02 | 0.06 | 0.15 |
| Line cost, points | 1.2 | 0.8 | 0.5 | 0.9 | 1.2 |

The table gives the base values for 150 episodes per stratum. W8c measured, for example, 0.10 and 0.16 for rm1 in T and
rp1 in L, at about 56 and 944 episodes. Every SD is multiplied by 1.15 for 100 episodes per stratum. Arms are simulated
as independent within a seed, which is conservative for contrasts, because shared episodes correlate the arms.

**Scenarios** (`scripts/research/DR3p_power.py`, 1,000 replications each, the frozen analysis code and Holm over four):
- *As predicted:* rm1 defers ($d_T = -0.30$); rp1 commits prematurely ($d_L = 0.37$, the 0.83 learner); line costs
  rp1 1.8 and rm1 0.3.
- *Symbolic-like:* W8c's trained symbolic models' values (rm1 $d_T = -0.03$; rp1 $d_L = 0.41$; line costs rp1 1.8 and
  rm1 0.7).
- *Small:* a third of the predicted effects.
- *Null.*

Probability of each reading at the version's seed count (minimal: rm1, r0, rp1; full: five arms; both at 100 + 100
episodes). "Difference" means the predicted-sign difference that is not negligible.

| Scenario, version, seeds | H1 difference | H2 difference | H3 difference | H4 no difference / difference (positive) |
|---|---|---|---|---|
| As predicted, minimal, 10 | 1.00 | 1.00 | 0.84 | 0.22 / 0.08 |
| As predicted, minimal, 12 | 1.00 | 1.00 | 0.93 | 0.33 / 0.10 |
| As predicted, full, 10 | 1.00 | 1.00 | 0.86 | 0.21 / 0.07 |
| Symbolic-like, minimal, 10 | 1.00 | 0.06 | 0.80 | 0.10 / 0.17 |
| Symbolic-like, full, 10 | 1.00 | 0.05 | 0.81 | 0.12 / 0.16 |
| Small, minimal, 10 | 0.35 | 0.22 | 0.08 | 0.21 / 0.02 |
| Small, full, 10 | 0.47 | 0.23 | 0.07 | 0.24 / 0.01 |
| Null, minimal, 10 (false differences, either sign) | 0.01 | 0.01 | 0.02 | — |

**Power target, set before any planner outcome.** At least 0.8 for H1, H2 and H3 under the predicted scenario. Ten
seeds meet it in both versions (H3 0.84 to 0.86, the binding one); twelve would raise H3 to 0.93 at 20% more cost, which
the pool does not favour over adding the mild arms.

What the table says in advance:
- H1 is near-certain unless the effects are a third of the predicted size.
- H2 detects a deferral of the predicted size with certainty. It cannot establish "no deferral": if DR3's rm1 models
  behave like W8c's symbolic ones, H2 will read "not determined", not "no difference", because a 0.05 margin needs about
  25 seeds at these SDs.
- H4 is the weakest. It will most likely read "not determined" under every scenario. Its role is to detect a clearly
  positive pessimism cost (0.16 to 0.17 under the symbolic-like scenario); P4 is likely to stay undecided.
- Under the null, false differences stay at or below the nominal rate.

Inputs: `notes/research/DR3p_power_minimal.json`, `notes/research/DR3p_power_full.json`
(`python scripts/research/DR3p_power.py --reps 1000 --sd-scale 1.15 ...`).

## 12. Secondary and exploratory analyses (pre-specified; unadjusted readings)

- **Threshold planner.** The same four quantities on the same cache, Holm over its own four, as a secondary family.
  Prediction: H2 negative only if DR3's rm1 models push seen boxes below 0.5 (DR3's decision scale suggests they do for a
  large share); H1, H3 and H4 about 0, because no informed prediction crosses 0.5 in LR1.
- **Per arm:**
  - $S$, $d_T$, $d_L$;
  - the line cost natural-weighted and per stratum;
  - the regret with and without the line;
  - W8c's path and realised line costs;
  - first-decision departures from the oracle by kind (premature, deferred, other box, other information action);
  - decision changes;
  - strict settled-failing takes.
- **Contrasts with r0** for every coupled arm, and the direction asymmetry rp1 − rm1 (line cost).
- **Monotonicity.** Whether the arm means of $S$ are ordered by dose (descriptive).
- **Route decomposition** (W8c's four hybrids: takes only, looks only, within-history pattern only, per-history level
  only). They are computed on exact policy values with W8c's reading rule, for every arm whose own line cost is a
  positive, non-negligible difference. This is where D2 (pattern) and the history-varying level are separated.
- **Theory references.** Each seed's perfect learners and goal-free control, as exact policy values, beside the trained
  models.
- **Bridge (exploratory, descriptive).** Correlation, across models, of $S$ and the line cost with each model's own DR3
  excess $E$. Within-arm variation is small (DR3's T1 slope $d_z$ 15.9), so this is descriptive only.
- **Legitimate-information control (optional extension).** r0_LR9 in LR9: its line cost and $S$ against 0. The line has
  no legitimate decision value in this world (W8c section 3), so a model that uses it only legitimately should cost
  nothing. Prediction: no difference.

## 13. Tests

`tests/research/test_DR3p.py` (laptop: 6 in about 6 s, torch tests skipped; ICE CPU: 9 in 15 s):
- W8 and W8c files unchanged;
- strata follow the oracle and reproduce;
- tampering is detected;
- the whole-tree key set covers everything both planners ask;
- key serialisation round-trips;
- packed and gather scorers equal W8c's on a tiny Qwen3, and a broken mask is detected;
- the agreement rule.

Still to add before the freeze (implementation stage):
- policy value of the exact predictor equals W8c's brute-force value;
- the path measure averaged over layouts equals the policy value;
- a planted-effect test that recovers known H1 to H4 values and every reading branch;
- the gate's failure paths;
- resume.

## 14. What DR3p cannot show

- Anything outside B's house world in LR1, W8c's paired configuration and its two planners, DR3's recipe and backbone.
- Nothing about scale.
- Deferral being costless is a property of this configuration (one take, two steps, and a seen object cannot be
  elsewhere). A longer horizon or more takes could make deferral costly.
- The line cost is the harm of showing the line to a model, not the harm of its training (W8c's W6 lesson). The regret
  with and without the line is reported for every arm.
- The decomposition identifies which component of the predictions carries a cost, not a mechanism inside the model.

## 15. Review responses

[to be completed after the independent methodological review]
