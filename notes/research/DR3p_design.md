# DR3p: do the direction and size of DR3's learned distortion change planning errors and regret?

**Status.** Design, revised after one independent methodological review (`review_DR3p_method_2026-12-13.md`; responses in
section 15), written on 2026-12-13 before any DR3 adapter has driven a planner. Branch `research/DR3p`, cut from
`research/DR3` (b229f47). This is item 2 of the owner's sprint of 2026-12-13 (addendum 6). Not frozen: the coordinator
freezes and submits after the owner approves an allocation.

**Post hoc in origin.** DR3p was designed after these results had been read:
- DR3's results (dose slope 0.90, full reversal in rm1, settled failures large in nats and tiny in probability);
- W8c's, W8d's and W8e's planner results;
- W8c's per-seed planner records for DR's symbolic models (read for this design only, section 11).

Its primary family is still confirmatory for a new question on new data. No DR3 adapter has ever driven a planner,
every episode set is new, and the tests, margins, predictions and outcome table below are fixed here first.

**GPU work before the freeze.** Two contrast-blind timing smokes (section 9), together 0.123 GPU-h. They used the
uncoupled arm only and the neutral line only, and ran no planner. Changes after the freeze go to
`DR3p_deviations.md` before the affected results are read.

**Code.**
- `wf/research/dr3p/`: configuration, stratified episodes, references and design simulation, exact policy values and
  isolated hybrids, the runner, the gate and the analysis; the packed scorer is kept for the timing record only.
- `scripts/research/DR3p_power.py`, `DR3p_w8c_sds.py`, `DR3p_episode_sds.py`.
- `pace/research/DR3p_*`.
- `tests/research/test_DR3p.py`.

The planners are W8c's, unchanged. `wf/research/w8/` and `wf/research/w8c/` are copied byte for byte from
`research-W8c-design-frozen-2026-12-12-r1`, and a test checks their SHA-256 sums. The house world, DR's coupling family
and DR's exact references are DR3's own modules, which are byte-identical to the copies at W8c's freeze tag (checked on
2026-12-13).

## 1. The question

The owner asked (addendum 6, item 2): "Test whether the direction and magnitude of learned predictive distortion
causally translate into different planning errors and regret."

**What DR3 trained.** DR3 trained Qwen3-1.7B-Base with LoRA on B's house world in five *coupling arms* and kept all 138
adapters. In every arm the player chooses each action with the same probability at every history, so the visible
behaviour is identical. The arms differ only in how the player's decision to take its task's object is coupled to
whether that take will succeed:
- rm1, strongly anti-informed: the player tends to take its object where the take will fail (odds ratio 1/8);
- r0, uncoupled;
- rp1, strongly informed (odds ratio 8);
- two mild arms in between, rmh and rph.

**Why arm differences are causal.** The arm was assigned before training, and every arm saw the same tasks, layouts
and random numbers. A difference between arms in how a planner fares is therefore a causal effect of the training
data's coupling.

**What DR3 found about the predictions.**
- The learned *excess* (the part of the task line's effect on predicted success beyond what the evidence justifies)
  follows the coupling with slope 0.90, and it reverses in rm1.
- It sits on the *aligned* line, the task line that names the queried object.
- It varies with history length more strongly than the exact conditional does.

**What DR3p asks.** What does that distortion do to a planner's decisions and regret? The chain runs from the arm, to
the distortion, to the decisions. DR3p measures the first and last links under a planner whose optimal behaviour is
known exactly. It describes the middle link at the planner's own queries (section 12), which is a manipulation check,
not an identification. Its conclusions are therefore stated at the level of the arm ("the coupling changes...").

**Two sub-questions.**
1. *Direction.* Does the sign of the distortion change the kind of first decision?
   - An optimistic model should commit to a take where looking first is optimal: a *premature commitment*, which
     forgoes information and costs regret.
   - A pessimistic model should look or check where taking at once is optimal: a *deferral*. In this configuration a
     deferral costs nothing in expectation (section 3), so it is a behavioural signature of direction, not an error
     that costs regret.
2. *Cost.* Which direction costs regret, and how much? In the full version (five arms), does the cost grow with the
   dose, and is it graded or step-like?

**Terms.**
- *Planner.* W8c's value-of-information planner (section 3); W8c's threshold planner is a secondary.
- *Oracle.* The same planner with exact predictions under the task line. With exact predictions the value-of-information
  planner is the Bayes-optimal policy, so its shortfall against the oracle is a *regret* in the strict sense; with exact
  policy values it is non-negative in every episode.
- *Line cost.* The regret with the task line minus the regret without it (with the neutral line "explore the house"),
  W8c's definition.
- *Stratum T.* The episodes whose oracle opens with a take. *T\** is the part of T whose oracle value lies strictly
  between 0 and 1, the episodes where the first decision is at stake. *Stratum L.* The episodes whose oracle opens with
  a look or a check.

## 2. Existing evidence and what DR3p adds

| Study | What it found | What DR3p uses or avoids |
|---|---|---|
| DR3 (`DR3_results.md`) | Excess follows the coupling, slope 0.90; rm1 reversed (−1.86 nats); r0 none; excess on the aligned line. rm1's aligned line flips 19% of unsettled decisions and 46% of certain-success decisions toward failure. Settled failures are large in nats and tiny in probability. | The 138 adapters and their SHA-256 manifest; DR3's stored scores (scoring check); DR3's competence verdicts as recorded; DR3's exact excess as the dose. |
| W8c (`W8c_results.md`) | Value-of-information planner, paired configuration, on DR's 0.41M-weight symbolic models. Both directions cost: rp1 − r0 +2.0 points (D+), rm1 − r0 +0.9 (D−). The threshold planner pays only for anti-informed coupling. P's cost runs through a history-varying level of take optimism. Its prediction for the DR bridge failed. | The planners, the configuration, the line cost and the decomposition, unchanged. W8c's per-seed records give the SDs for power (section 11). No W8c model is rerun. |
| W8d, W8e (`W8e_results.md`) | At 1B, B2's privileged-data models: counterfactual settled-prediction cost +4.9 points; the settled route as deployed carries below 1 point. | Not repeated. DR3's settled failures are tiny in probability (aligned success at most 0.0002 on retries), so the settled route is not a DR3p question. |

**What is new, stated plainly (review finding 10).** In its primary family DR3p is a *cross-platform replication* of
W8c's DR bridge. H3 and H4 below are W8c's D+ and D− asked of a different platform: a pretrained language model, LoRA,
learning 0.96 and 0.83 of the excess (W8c's symbolic models: 1.00 and 0.69), with history-length gradients 1.4 to 2
times the exact ones, and with certain successes distorted by the line. A narrow replication is a boundary condition,
not generality.

The new measurements are these:
- the direction test split by the kind of decision, on stratified episode sets that give deferral the room W8c's
  natural sets gave only through about 56 T episodes per seed;
- exact policy values, which make each seed's regret about six times more precise than W8c's path measure (section 11);
- the line's distortion at the planner's own queries;
- an isolated hybrid that W8c's decomposition cannot represent (section 12);
- in the full version, the dose shape across five arms.

W8c's symbolic estimates are the named reference for every prediction (section 8). P4 predicts the opposite of W8c's
D−, and the reason is given there.

**Boundaries.** DR3p does not do the work of the other studies running in this sprint:
- ESp (evidence registration against selective suppression) re-scores DR3's adapters on probes;
- DR3x studies DR3's settled-retry and certain-success anomalies;
- W2s2 works on the coded world.

DR3p reads only planner outcomes, and only from DR3's coupling arms.

## 3. World, configuration and planners (W8c's, unchanged)

**World.** B's house:
- six boxes, a key and a coin; each box is locked with probability 0.2;
- a *look* reports each object in the box but misses it with probability 0.3;
- a *take* works only if the object is there and the box is unlocked;
- a *check* reports whether the box is locked.

In generator LR1 both objects are present with probability 0.5, so the task line says nothing about the layout. DR3's
coupling arms were trained in LR1, and DR3p runs them there.

**Paired configuration.** Each episode has three forced random prefix steps, then two planner steps with one take.

**The value-of-information planner.** It asks the model for the predicted distribution of the outcome of all 18
goal-relevant actions (six looks with four possible reports, six takes, six checks). It chooses the action that
maximises the predicted chance of eventually taking the goal, by full lookahead (expectimax). Ties within $10^{-9}$ go
to a take, then a look, then a check.

Its lookahead tree at the first planner decision has 234 queries: 18 at the root, then the six goal takes at each of
the 36 histories a look or check outcome can lead to. A failed take ends the episode, because there is only one take.
The tree enumerates every outcome of every action, so it is the same for every model and planner. It contains every
history that any policy of either planner can reach.

**The threshold planner.** It takes from the box with the highest predicted success if that is at least 0.5, or when it
is forced to (at the last step). Otherwise it looks into the lowest-numbered box not yet looked into. It reads the same
tree.

**Structural facts that shape the predictions** (from the design simulation, section 8).
1. *When the oracle takes first.* In this configuration a look or check followed by a take is never worse in
   expectation than taking at once, so the oracle opens with a take only when information has exactly zero value. Such
   a decision is then a tie broken toward a take by W8c's priority rule. In practice the goal object was seen in a box
   during the prefix, and nothing a look or check could show would change the best take.
2. *Deferral is costless.* A planner that checks that box first and then takes it has the same expected success. It
   loses only if it then takes a different box. "Deferral" is therefore defined relative to the tie-break, and under a
   look-first tie-break most of stratum T would count as agreement. DR3p reports it as a behavioural signature (H2),
   never as regret.
3. *Some T episodes carry no decision.* 13.5% of stratum-T episodes have oracle value 0 or 1 (4,771 of 5,518 T episodes
   in 100,000 candidates are decision-bearing). Value 0: the box is known locked. Value 1: the box was checked
   unlocked. H2 uses only the decision-bearing part T\*.
4. *Premature commitment costs.* A premature commitment in L forgoes information with positive value. The perfect
   learner of rp1's data commits prematurely in 97% of L episodes and costs 5.3 points of regret there. At DR3's
   measured fraction (0.83) it does so in 35%, costing 2.0 points.

## 4. Models

**Arms.** DR3's coupling arms. Their exact excess on DR3's main probe file is the dose variable of every slope.

| Arm | Coupling | Exact excess, nats | Exact excess, probability | DR3's learned excess, nats |
|---|---|---|---|---|
| rm1 | strongly anti-informed (1/8) | −1.948 | −0.178 | −1.86 |
| rmh | mildly anti-informed (1/2.83) | −0.962 | −0.091 | −0.84 |
| r0 | uncoupled | 0 | 0 | +0.02 |
| rph | mildly informed (2.83) | +0.887 | +0.096 | +0.78 |
| rp1 | strongly informed (8) | +1.588 | +0.197 | +1.31 |

**Seeds.** DR3's main seeds in DR3's assignment order, 1401 to 1416 (16 seeds) in both versions.
- Seed 1400 is excluded in advance. Its r0 run is the only DR3 run that failed DR3's competence definition
  (`DR3_metrics.json`, `per_run_competence`), and every primary test needs r0. This changes the estimand slightly, to
  "seeds whose r0 run passed DR3's competence check". The exclusion is symmetric across arms and blind to planner
  outcomes.
- The count of 16 comes from the power simulation (section 11), not from any outcome.

**Competence, reused as it is.** DR3's per-run verdicts (DR2's four criteria, neutral line) are read from DR3's metrics
file (SHA-256 `dd885c95…`, checked) and never recomputed or relaxed. A model that DR3 recorded as not competent is
excluded and listed; among the listed seeds there is none. The planner is therefore driven by models certified on probes
only. The observation check below is not a gate.

**Per-model checks** (in the GPU job, before the model's unit):
- *Adapter.* SHA-256 against DR3's manifest (`runs/ADAPTERS.sha256`).
- *Scoring check.* 300 of DR3's own probes for the arm's world, chosen by W8's stratified rule with its own seed (4243;
  W8's was 4242), are rescored with W8c's scorer
  and compared with DR3's stored aligned-line scores at W8's tolerance: median absolute difference at most 0.25 nats,
  95th percentile at most 1.0, mean at most 0.15 in absolute value, correlation at least 0.99. A model that fails is not
  run, and its seed drops out of every test that needs it.
- *Observation check.* W8c's looks and checks on fixed histories, neutral line, against a constant predictor. It is a
  sensitivity analysis only.

## 5. Episodes: stratified sets

For training seed $k$, candidate episodes are drawn in W8c's way (`make_spec`, episode seed $21000 + k$) in order. The
exact oracle's first planner action is computed for each candidate, which needs no model. The first $N = 50$ candidates
whose oracle opens with a take form stratum T, and the first 50 whose oracle opens with a look or check form stratum L.

Every episode carries W8c's specification hash, and the set is rebuilt and checked against it at every use. All arms of
a seed share its set, so every arm comparison is paired by episode, and so is each model's run with and without the
line.

**Why the stratification is valid.** A stratum is a function of the task and the prefix history only. W8's `make_spec`
rejects prefixes using the task and the history only, so within each stratum the exact posterior is still the true one
and the exact probabilities used for scoring stay valid.

**Natural weights.** The natural share of stratum T was estimated once, before the freeze, on an independent stream of
100,000 candidates (`refs.py natural`, seed 29050, job 7721964):

$$w_T = 0.05518 \quad (\text{SE } 0.0007),$$

and it is frozen in `config.NATURAL_T_SHARE` (review finding 14). Natural-distribution quantities are the stratified
estimates

$$\bar y_{\text{nat}} = w_T\, \bar y_T + (1 - w_T)\, \bar y_L .$$

The pooled share among each version's scanned candidates is reported beside it.

## 6. Measures and estimands

For model $m$ (an arm and a seed), planner, task-line role $r$ (aligned, with the line; neutral, without it) and episode
$i$ of the seed's set:

**Take-first shares and their shifts.** Let $t_i^{r} = 1$ if the planner's first action is a take. The first decision
is made at the same history as the oracle's, because the prefix is forced. Define

$$d_L = \bar t^{\,\text{al}}_L - \bar t^{\,\text{neu}}_L, \qquad d_{T^*} = \bar t^{\,\text{al}}_{T^*} - \bar t^{\,\text{neu}}_{T^*} .$$

In L any take first is premature, so $d_L$ is the line's change in premature commitments. In T\* any look or check
first is a deferral, so $-d_{T^*}$ is the line's change in deferrals. The signed composite

$$S = \tfrac12\,(d_L + d_T)$$

is kept as a descriptive secondary (review finding 3).

**Exact policy value and regret** (`wf/research/dr3p/policy.py`). At every history the planner can reach, its action is
the one it chooses from the model's cached predictions. Each outcome of that action is weighted by its exact
interventional probability given the history. The resulting expected number of successful goal takes, $v_i^{r}$, is the
expectation of W8c's path measure over every layout and look outcome consistent with the prefix. It is the same
estimand without the outcome noise (two tests; review finding 13). With $v_i^{\star}$ the oracle's value, the regret
and the **line cost**, in points, are

$$R^{r} = 100\,\Bigl(w_T\, \overline{(v^{\star} - v^{r})}_T + (1 - w_T)\, \overline{(v^{\star} - v^{r})}_L\Bigr), \qquad c = R^{\text{al}} - R^{\text{neu}} .$$

$R^{r} \ge 0$ in every episode, while $c$ can take either sign. For the threshold planner the "oracle" is the exact
threshold rule, which is not optimal, so its "regret" is a cost against that rule and can be negative (review finding 13).

**Unit of replication.** The training seed. A contrast of arms $a$ and $b$ is the per-seed difference
$y_{a,s} - y_{b,s}$. A dose slope over a set of arms $A$ with doses $x_a$ is the per-seed least-squares slope

$$b_s = \frac{\sum_{a \in A} (x_a - \bar x)(y_{a,s} - \bar y_s)}{\sum_{a \in A} (x_a - \bar x)^2} .$$

## 7. Families, readings and conditions

### 7.1 The primary family (confirmatory; both versions; value-of-information planner; Holm over four)

Each test is a two-sided one-sample $t$ test on seed-level values (W8c's), with $t = \bar d / (s_d/\sqrt n)$.

| Test | Seed-level value | Predicted sign | Margin |
|---|---|---|---|
| H1, premature commitment | rp1's $d_L$ minus r0's | positive | 0.05 |
| H2, deferral (costless here) | rm1's $d_{T^*}$ minus r0's | negative | 0.05 |
| H3, optimism's cost | rp1's line cost minus r0's, points | positive | 0.8 points |
| H4, pessimism's cost | rm1's line cost minus r0's, points | about 0 | 1.0 point |

The margins of 0.05 are five points of the stratum's decisions. The cost margins are 0.5 points per nat at each strong
arm's exact excess; 1.0 is W8c's DR margin. "Direction sets the kind of first decision" is read only if H1 and H2 are
both differences of their predicted sign.

### 7.2 The dose family (confirmatory; full version only; Holm over its own four)

| Test | Seed-level value | Margin |
|---|---|---|
| G1 | slope of $d_L$ over r0, rph, rp1 on the exact excess | 0.03 per nat |
| G2 | slope of $d_{T^*}$ over r0, rmh, rm1 on the absolute exact excess | 0.03 per nat |
| G3 | slope of the line cost over r0, rph, rp1 | 0.5 points per nat |
| G4 | slope of the line cost over r0, rmh, rm1 | 0.5 points per nat |

**Shape readings** (pre-specified, with unadjusted readings of the two adjacent contrasts: mild minus r0, then strong
minus mild):
- *graded* if both are differences of the predicted sign;
- *step* if mild minus r0 reads "no difference" and strong minus mild is a difference of the predicted sign;
- *saturating* if mild minus r0 is a difference and strong minus mild reads "no difference";
- *not determined* otherwise.

These are given for $d_L$, $d_{T^*}$ and the line cost on each side. The minimal version makes no magnitude or shape
claim: there, H3 and H4 are strong-arm contrasts only (review finding 5).

### 7.3 Readings (W8c's, fixed now)

- *Difference (positive or negative)* if the Holm-adjusted $p \le 0.05$. If, in addition, the 90% interval lies inside
  the margin, it reads *difference, within the margin: negligible*.
- *No difference* if it is not a difference and the 90% interval lies inside the margin.
- *Not determined* otherwise. Absence of significance is never read as no difference.
- *Not computed* if fewer than 8 seeds have every arm the test needs. It then counts as $p = 1$ in the correction.
- If seeds disagree in sign, the reading says so first.
- A sign-flip permutation $p$-value is reported beside each test but not read.
- If every seed gives the same value (zero spread), there is no $p$-value (W8's rule: it says nothing about
  replication). The test then reads "not determined (zero spread across seeds)" with its estimate reported, and its
  prediction stays undecided. A zero-spread contrast never satisfies a margin, so it never makes a test "attributable"
  or meets the regret condition, and a shape that needs it reads "not determined" (implementation review I1). Take-first
  shares are counts out of 50 (about 43 in T\*), so this case can occur.

### 7.4 Conditions

**Attribution** (W8c's rule, refined after review findings 6 and 12). The same contrast is computed on the run *without*
the line: the take-first share in L or T\*, or the regret.
- *Attributable* if its 90% interval lies inside the margin.
- *Not attributable* if it is itself a difference (unadjusted $p \le 0.05$).
- *Attribution not determined* otherwise.

Arms are randomised, so this rule does not protect the causal claim about the coupling. It protects the reading that a
with-line difference comes from the line's distortion, and not from a different baseline without the line (for
example, one arm sitting nearer to a decision boundary). A difference that is "not attributable" is qualified as such,
and its prediction is never confirmed. "Attribution not determined" is reported beside the reading.

For the dose family the same rule uses the slope without the line: the slope of the take-first share in L (G1) or T\*
(G2), or of the regret (G3, G4), each with its own margin (implementation review I3).

**Regret condition (H3, H4, G3, G4; W8e's rule).** A cost difference is described as regret against the optimal planner
only if the same contrast or slope of the regret *with* the line has a 95% interval on the same side of 0. Otherwise it
reads "not shown as regret". This is W8c's lesson from W6: a line cost can come from a regret that falls without the line.

### 7.5 Threshold planner (pre-specified secondary)

The same four contrasts are computed on the same cache, with Holm over their own four.

## 8. Accounts, design simulation and predictions

**Competing accounts, in plain words.**

| Account | H1 | H2 | H3 | H4 | What separates it (section 12) |
|---|---|---|---|---|---|
| Direction maps onto the kind of first decision: optimism leads to premature commitment, pessimism to deferral | positive | negative | positive | about 0 | the distortion at the queries in T\* (seen box against the same box once certain) |
| Pessimism costs through box choice (a within-history pattern), as W8c's symbolic rm1 models did | any | about 0 | positive | positive | other-box first decisions in T, rm1 minus r0; rm1's line cost in T; the pattern hybrid |
| The value-of-information planner reads differences between histories: a shift equal at the compared histories moves nothing | about 0 | about 0 | about 0 | about 0 | the profiles in L (root against after an empty look) and in T\* |
| No decision is crossed: DR3's distortion is real but too small to move this planner | about 0 | about 0 | about 0 | about 0 | the fragility diagnostic; the shifts at the queries |
| Any distortion costs (W8c's V2) | positive | any | positive | positive | — |

**Design simulation.** CPU only; exact, perfect-learner and partial-learner predictors; no trained model. Design set
LR1, episode seed 29031, 300 + 300 episodes, exact policy values (`DR3p_design_sim.json`, job 7721964). *Partial
learners* interpolate every outcome distribution in log space between the exact one and the perfect learner's, at DR3's
measured fraction of the excess and at 0.5. In the table, "Regret" is natural-weighted, in points, against the
oracle's 0. The oracle's own take-first shares are 1.00 in T and 0.00 in L.

| Predictor | Take-first share in T | Take-first share in L | Regret in T | Regret in L | Regret, natural |
|---|---|---|---|---|---|
| Perfect learner of rm1, any fraction 0.5 to 1 (and of rmh) | 0.15 | 0.00 | 0.00 | 0.19 | 0.18 |
| Perfect learner of rph, any fraction | 1.00 | 0.00 | 0 | 0 | 0 |
| Perfect learner of rp1 | 1.00 | 0.97 | 0 | 5.26 | 4.96 |
| rp1 at DR3's fraction 0.83 | 1.00 | 0.37 | 0 | 2.04 | 1.92 |
| rp1 at 0.5 | 1.00 | 0.00 | 0 | 0.13 | 0.13 |

Under the threshold planner, only the rm1 learner at fraction 0.96 or more defers (take-first in T 0.12), and no learner
has any regret. What the simulation says:
- every learner of anti-informed data defers in T at no cost;
- learners of informed data commit prematurely only near the full coupling, a step;
- the rp1 hybrids put the cost in the per-history level of take predictions (level hybrid 3.34 of 4.96; takes only
  2.09).

**What DR3's trained models add.** W8c's trained symbolic models departed from their learners in both directions. The
trained rm1 models did not defer (their T take-first shift was −0.03, computed for this design from W8c's records),
yet they cost 0.9 points, 6.0 of them per T episode (box choice). DR3's models differ from the learners in three ways:
- the history gradient of their excess is 1.4 to 2 times the exact one;
- without the line they predict certain successes at about 0.77, not 1;
- in rm1 the line lowers certain successes to 0.53.

In T\*, rm1's planner compares taking the seen box now (about 0.38 with the line) with checking it and then taking it
(about 0.8 × 0.53 ≈ 0.42). It defers only because the line lowers the certain take less than the uncertain one. Had the
line lowered both by the same 1.86 nats, check-then-take would be worth about 0.27 and rm1 would not defer (review
finding 4). H2 therefore tests a history profile of the distortion, and the distortion table of section 12 shows which
profile the models have.

**Predictions** (scored mechanically by `analysis.score_predictions`; a prediction whose test carries "not attributable"
or "not shown as regret" is undecided, never confirmed):

| | Prediction | Reference | Confirmed if | Falsified if |
|---|---|---|---|---|
| P1 | H1 positive | W8c symbolic rp1: L take-first shift +0.41; DR3 rp1 learner at 0.83: +0.37 | difference (positive), unqualified | no difference, negligible, or negative |
| P2 | H2 negative | rm1 learners: −0.85 in T; W8c symbolic rm1: −0.03 (so this departs from W8c) | difference (negative), unqualified | no difference, negligible, or positive |
| P3 | H3 positive | W8c D+ +2.0; DR3 rp1 learner at 0.83: +1.92 | difference (positive), unqualified, regret condition met | no difference, negligible, or negative |
| P4 | H4 no difference | W8c D− +0.9, a difference: P4 predicts the opposite, because DR3's rm1 should defer (costless), not err in box choice | no difference or negligible | a non-negligible difference |

**Outcome to interpretation.** Read the first row that applies. "Costs" means relative to r0, in this world and
configuration. Any asymmetry between the sides is conditional on a configuration in which the pessimistic side's
natural error is costless (review finding 11).

| H1 | H2 | H3 | H4 | Meaning |
|---|---|---|---|---|
| positive | negative | positive | no difference / negligible | Direction sets the kind of first decision (premature commitment against deferral); optimism costs regret and pessimism costs none beyond the margin. |
| positive | negative | positive | not determined | **The most likely outcome (section 11).** Direction sets the kind of first decision, and optimism costs regret. The pessimistic side's cost is not determined at this precision: its interval against the 1.0-point margin, rm1's line cost in T and the other-box share are reported. |
| positive | negative | positive | positive | Direction sets the kind of first decision, and both directions cost. Pessimism costs through something other than deferral; the other-box share and the pattern hybrid say which. |
| positive | not determined / no difference | positive | any | Optimism produces premature commitment and regret. A deferral by rm1 is not shown (as in W8c's symbolic models); the T\* distortion profile says whether the arithmetic predicted it. |
| positive | any | no difference / not determined | any | The line shifts rp1's commitment, but a regret does not follow measurably (the cost sits below the step, as for the 0.5 learner). |
| no difference / negligible | any | any | any | DR3's informed distortion does not move this planner's commitment; any cost runs through box choice. |
| any | positive | any | any | rm1's line makes the planner commit earlier where taking is optimal: the reverse of the prediction; reported as found. |
| any | any | negative | any, or any with H4 negative | The line lowers the regret of that arm relative to r0 (possible: a line cost is not a regret); reported as found. |
| any qualified "not attributable" or "not shown as regret" | | | | That test's difference is not read as the line's distortion, or as regret; the rest of the row is read without it. |
| not computed | | | | Fewer than 8 seeds; the intervals are reported. |
| any combination not listed | | | | Reported test by test, with no joint interpretation. |

**Dose family (full version only).** Shapes are read as defined in section 7.2. Predictions (descriptive, not scored):
- G1 positive, with shape *step* or *graded* for $d_L$ (the rph learners never commit prematurely);
- G2 negative, *graded* or *saturating* (every anti-informed learner defers);
- G3 positive, *step*;
- G4 no difference.

## 9. Efficiency and the scorer: what was investigated and what is used

**One base load and adapter swaps.** The base model is loaded once per job. Each adapter is swapped in with W8c's
pattern: SHA-256 check, `load_adapter`, `set_adapter`, `delete_adapter`. Measured on an H200:
- 0.52 s per swap (0.50 to 0.67 s over 10 swaps in two smokes);
- the first wrap took 0.56 to 0.77 s;
- the base load took 1.6 to 4.0 s;
- fetching the backbone with its SHA-256 check took 10 s.

**Pre-scoring and exact caching (coordinator's question).**
1. *One bulk call per model and line.* The GPU unit scores each episode's whole lookahead tree, unpruned (234 queries
   per episode and role), with one bulk `Cached.prefetch` call. This is the same path as the timing smokes' bulk
   scoring. Both planners then run on that cache.
2. *The model is never called again.* The tree contains every history any policy of either planner can reach, because
   it enumerates every outcome of every action, so the query set does not depend on sampled outcomes, the model or the
   planner. A test (`test_closed_loop_reads_only_the_prefetched_tree`) drives both planners, the exact policy values,
   W8c's four hybrids and the two isolated hybrids after the prefetch with a model that raises on any call, and no call
   occurs. A second test checks that the tree covers everything `expand()` and both planners ask.
3. *So the bulk rate is the end-to-end rate.* There are no small dependent batches of the kind that made W8d's 7B planner
   about 12 times slower than bulk scoring suggested.
4. *Analysis on CPU.* The caches are saved, and the CPU analysis computes policy values and hybrids, so no planner
   arithmetic runs on the GPU node except the two closed-loop runs.
5. *Shared references.* The oracle and the goal-free and perfect-learner references are computed once per seed's set,
   on CPU, and shared by every arm.
6. *What cannot be shared.* Predictions across arms (different adapters) and across lines (different prompts). Across
   episodes the histories differ, so there is nothing to share.

**Batched inference: the packed-prefix scorer, and why it is not used (pre-freeze engineering finding).**
- *The idea.* All queries of one history node share their task line and history, about three quarters of every
  sequence's tokens. The packed scorer puts each node's shared prefix once in a row, followed by every continuation,
  with a 4D attention mask and restarted position ids (`pack.py`). Token identity with the unpacked tokenization is
  checked node by node.
- *CPU tests.* On a tiny random Qwen3 with the real Qwen3 tokenizer, it equals W8c's scorer to below $10^{-3}$, and a
  broken mask is detected.
- *Smoke 1 (job 7721714, 0.0625 GPU-h).* With W8c's bfloat16 vocabulary head, the packed scorer ran at about 1,120
  sequences/s. Its agreement with W8c's scorer on 824 reply scores failed the tolerance fixed before the smoke (95th
  percentile at most 0.10): median $1.2\times10^{-5}$, 95th percentile 0.23, maximum 0.50.
- *The fix tried (coordinator's condition; the tolerance was not loosened).* The reply-position projection, logsumexp
  and log-softmax were moved to float32.
- *Smoke 2 (job 7721794, 0.061 GPU-h).* The packed scorer reached about 2,100 sequences/s. It and a second new scorer
  (unpacked, head only at reply positions, float32) agree with each other within the tolerance (95th percentile 0.064),
  and both still differ from W8c's scorer by the same amount (95th percentiles 0.168 and 0.161). The residual is W8c's
  own bfloat16 head, which DR3's stored scores share: W8c's scorer reproduces them with median 0.000.
- *Rule applied, fixed before smoke 2.* The study uses whichever scorer meets the tolerance against W8c's scorer.
  Neither new scorer does, so **DR3p scores with W8c's scorer (`score_pairs` through `LMPredictor`, unchanged) and is
  costed at its rate**. The run mode has no other option.

**The two measured rates of W8c's scorer, 355 and 854 sequences/s (coordinator's question).**
- *What changed.* Smoke 2's job script set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; smoke 1's did not. W8c's
  scorer allocates float32 log-softmax tensors of shape [batch, positions, 151,936] whose size changes every batch,
  which fragments the caching allocator without expandable segments.
- *The evidence.* The same scorer on the same 300 scoring-check probes (600 sequences) took 2.2 to 2.5 s per adapter in
  smoke 1 (five adapters) and 0.77 s in smoke 2 (five adapters). That is about 3 times, the same ratio as 355 against
  854. W8c's scorer code was identical in the two smokes.
- *The first adapter.* Smoke 1's packed pass was faster for the first adapter (15 s) than for the rest (27 to 29 s).
  This did not recur once the mask was built on the GPU: every adapter took 13.0 to 16.6 s, and a repeat of the first
  adapter's pass after the other scorers ran took 13.0 s. So the swap was not the cause.
- *What the study does.* Its GPU job sets the same allocator variable. It is costed at **700 sequences/s**, below both
  smoke-2 measurements (854 in bulk; 780 on the scoring check). The seed-wise time guard, not the estimate, protects the
  deadline (section 10).

## 10. Cost, versions, jobs and gates

**Per model.**
- *Sequences.* An episode needs 480 sequences per role: 18 root queries with 48 replies, and 216 child takes with 432.
  So with 50 + 50 episodes and both roles a model needs 96,000 sequences.
- *Time.* At 700 sequences/s that is 137 s, plus about 10 s of overhead (swap 0.5 s, scoring check 0.8 s, observation
  check, both planners on the cache, writing the cache), so about 147 s per model.
- *Per job.* About 4 minutes for the fetch, the base load and gate part A (hashing the version's adapters).

**Versions.** Both use seeds 1401 to 1416 in order, 50 + 50 episodes, both planners, both roles and W8c's scorer.

| Version | Arms | Models | Model-hours at 700 seq/s | Job limit | GPU-h reserved |
|---|---|---|---|---|---|
| Minimal | rm1, r0, rp1 | 48 | 1.96 | 2 h 25 min | **2.42** |
| Full | rm1, rmh, r0, rph, rp1 | 80 | 3.27 | 3 h 55 min | **3.92** |

Each limit is the model-hours times 1.15, plus the fixed overhead, rounded up. The analysis is a CPU job (about 30
minutes at 24 cores).

**Which version answers what.**
- *Minimal.* It answers direction (H1, H2) and direction-specific cost at the strong arms (H3, H4). It makes no claim
  about magnitude.
- *Full.* It adds the dose family and its shapes. The owner's question names magnitude explicitly, and only the full
  version addresses it.
- *A cheaper variant* (12 seeds) would cost 1.8 and 2.9 GPU-h. Its power is close under the predicted scenario but
  lower under the "small" one (section 11). It would need a change to `config.VERSIONS` before the freeze.

**Why these sizes, chosen before any planner outcome (review finding 9).** In W8c's records most of a seed's spread in
the take-first shifts and line costs is between seeds, not between episodes. Exact policy values also cut the
per-episode SD of the regret from W8c's 15 to 37 points to 0.3 to 2.6 for the learners (section 11). So seeds buy more
than episodes. Among the designs simulated at equal or lower cost, 16 seeds of 50 + 50 meets the power target in both
heterogeneity brackets, with margin.

**Jobs (three queue slots).**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| DR3p-prep | CPU, 24 cores | 40 min | tests (fatal); `version.json`, runlist, stratified sets and oracle references for the version; `prep_ok.json` | none |
| DR3p-gpu | one H200 | the version's limit | backbone fetch and check; gate part A; the models seed by seed; gate part B after the first model | afterok prep |
| DR3p-analysis | CPU, 24 cores | 1 h | tests; policy values, hybrids, references, both families, report, SHA256SUMS | afterany gpu |

`pace/research/DR3p_submit.sh minimal|full` submits all three. It sets `--deadline=2026-12-16T12:00:00`,
`--nice=0` and `--kill-on-invalid-dep=yes` (a failed prepare cancels the rest), and refuses to reuse a run folder.
Only the coordinator submits.

The analysis reads the GPU run's commit from `prep_ok.json`, so a logged post-freeze fix to the analysis alone
leaves the run's units readable. Both commits are recorded (implementation review I6).

**Gate (`gate.json`; a failure stops the GPU job without further work; nothing is retried).**
- *Part A, before any model:*
  1. the prepare record exists, at this commit, with the tests passed;
  2. `version.json` matches the frozen version, and the runlist is exactly its seeds by arms;
  3. DR3's metrics file has its recorded SHA-256, and every model of the version is recorded competent;
  4. every adapter matches DR3's manifest;
  5. every episode set reproduces its specification hashes, has 50 + 50 episodes, and pairs with both planners'
     oracle references.
- *Part B, after the first model:*
  1. that model ran, and its scoring check passed;
  2. the exact-policy-value replay of its cache gives the run's own first action in every episode, for both planners
     and both roles;
  3. its measured rate is recorded beside the slowest rate at which 8 complete seeds still fit (a record, not a
     scientific gate).

**Stopping.**
- A seed is begun only if all its models fit before the stop time (the limit minus 5 minutes), at the longest unit
  measured so far times 1.15, plus 30 s (160 s per model before any unit is measured). So a time stop removes whole
  seeds.
- r0 runs first within each seed. If its scoring check fails, the seed's other arms are not run, because every primary
  test needs r0 (implementation review I9).
- The first model's scoring check failing stops the whole job (gate part B), unlike a later model's, which is skipped
  and listed. A failure in the very first model more likely means a systematic prompt or scorer fault than a bad
  adapter, so continuing would waste GPU time.
- Seeds not begun are marked `NOT_RUN.json`. A model whose own scoring check fails is skipped and listed.
- The analysis reports every unit not used and why.

**Storage.** About 10 MB per model (caches, records, prompt hashes): 0.5 GB for the minimal version and 0.8 GB for the
full one, under the 2 GB allowance. DR3's folder is only read.

## 11. Power and precision

**Inputs, all committed.** The final run is job 7722164 at 52f4c16, after the implementation-review fixes; its numbers
agree with the earlier run (7722042) to within 0.02 in every cell quoted below.
- `DR3p_w8c_sds.json` (`DR3p_w8c_sds.py`, run on W8c's records). For every arm and stratum, the per-seed SDs of W8c's
  symbolic models' take-first shifts and path line costs, split into an episode-sampling part (from the per-episode
  SDs) and a between-seed part (the observed variance minus the sampling variance).
- `DR3p_episode_sds.json` (`DR3p_episode_sds.py`). The per-episode SDs with exact policy values for the perfect and
  partial learners on the design set. For example, rp1 at 0.83 has 2.6 points of regret in L, against W8c's path
  measure of 15.

**The simulation** (`DR3p_power.py`, 400 replications per cell, the frozen analysis code with Holm and every qualifier).
- *Per arm and seed* it draws $d_L$, $d_{T^*}$ and the line cost in T and L, each as the effect plus a between-seed
  part plus a sampling part that shrinks with the episode count.
- *Without the line* it draws the take-first shares and the regret with their own spread. Across arms of a seed they
  are correlated (0.7), because the arms share every episode and DR3's neutral-line predictions are nearly equal across
  arms; a correlation of 0 is a bracket. This means the attribution rule and the regret condition are simulated, not
  assumed (review finding 6a).
- *Brackets.* "Upper" uses W8c's between-seed spread. "Lower" uses 0.3 of it, since DR3's dose slope had $d_z$ 15.9,
  which suggests far less seed-to-seed spread on the pretrained platform.
- *Per-episode cost SD.* The main runs use 5 points, twice the largest learner value. A "path" bracket uses W8c's path
  values.

The simulation draws seed-level shares as continuous values. In the analysis they are counts out of 50 (about 43 in
T\*), so the zero-spread case of section 7.3 cannot occur in the simulation (implementation review I8).

**Scenarios.**
- *As predicted:* rm1 $d_{T^*} = -0.30$; rp1 $d_L = 0.37$; rp1 line cost 1.8; rm1 0.2 in L and 1.0 in T.
- *Symbolic-like:* W8c's symbolic means (rm1 $d_T$ −0.03; rp1 $d_L$ +0.41; rm1 line cost 0.39 in L and 6.0 in T).
- *Small:* about a third of the predicted effects.
- *Null.*

The table gives the probability of each reading at 16 seeds and 50 + 50 episodes, upper bracket, the minimal version's
three arms (the primary family is the same in both versions):

| Scenario | H1 difference (+) | H2 difference (−) | H3 difference (+) | H4 no difference / difference (+) | P1, P2, P3, P4 confirmed |
|---|---|---|---|---|---|
| As predicted | 1.00 | 1.00 | 1.00 | 0.80 / 0.10 | 0.99, 0.96, 0.98, 0.80 |
| As predicted, lower bracket | 1.00 | 1.00 | 1.00 | 0.91 / 0.07 | 1.00, 1.00, 1.00, 0.91 |
| As predicted, correlation 0 | 1.00 | 1.00 | 1.00 | 0.82 / 0.10 | 0.97, 0.95, 0.94, 0.82 |
| As predicted, path SDs | 1.00 | 1.00 | 0.60 | 0.04 / 0.06 | 0.99, 0.94, 0.51, 0.04 |
| Symbolic-like | 1.00 | 0.12 | 1.00 | 0.29 / 0.49 | 0.99, 0.11, 0.98, 0.29 |
| Small | 0.58 | 0.80 | 0.29 | 0.91 / 0.03 | 0.56, 0.76, 0.20, 0.91 |
| Null (false differences, either sign) | 0.00 | 0.01 | 0.00 | 0.95 no difference | — |

Other designs, same scenario and bracket (H1, H2, H3; then H4 no difference):

| Design | H1 | H2 | H3 | H4 no difference |
|---|---|---|---|---|
| 10 seeds × 50 + 50 | 1.00 | 1.00 | 0.93 | 0.60 |
| 12 × 50 + 50 | 1.00 | 1.00 | 0.99 | 0.66 |
| 16 × 50 + 50 (chosen) | 1.00 | 1.00 | 1.00 | 0.80 |
| 20 × 50 + 50 | 1.00 | 1.00 | 1.00 | 0.92 |
| 10 × 100 + 100 | 1.00 | 1.00 | 1.00 | 0.83 |

**The cliff in rp1's premature commitment (review finding 6c).** These are probabilities at 16 seeds, upper bracket.

| rp1's true $d_L$ | 0 | 0.1 | 0.2 | 0.37 | 0.5 |
|---|---|---|---|---|---|
| H1 difference (positive) | 0.02 | 0.43 | 0.98 | 1.00 | 1.00 |
| H3 difference (positive) | 0.01 | 0.18 | 0.69 | 1.00 | 1.00 |

**Power target, set before any planner outcome.** At least 0.8 for H1, H2 and H3 under the predicted scenario, in both
brackets. 16 × 50 + 50 meets it with margin (1.00, 1.00 and 1.00 in the upper bracket); 10 × 50 + 50 would not
secure H3 and H4.

**Falsifiability (review finding 7)**, under the null at 16 × 50 + 50, upper and lower bracket.
- *H1* reads "no difference" with probability 0.005 to 0.46. A null rp1 will mostly read "not determined" in the upper
  bracket, so P1 is hard to falsify there.
- *H2* reads "no difference" with probability 0.12 to 0.64. P2 is falsifiable if DR3's models are as homogeneous
  across seeds as DR3's probe results suggest.
- *H3* reads "no difference" with probability 0.68 to 0.87, so P3 can fail.
- *H4* reads "no difference" with probability 0.80 under the prediction. It reads a positive difference with
  probability 0.49 if pessimism costs as in W8c's symbolic models, so P4 can fail.
- Under the "small" scenario every test is weak. The table says so, and the outcome table's "not determined" rows
  apply.

**Dose family (full version, same cell).**
- *Slopes:* G1, G2 and G3 differences 1.00; G4 no difference 0.76.
- *Shapes:* $d_L$ reads graded 0.85 and step 0.005 (the predicted scenario puts rph's shift at 0.07, above 0); the line
  cost reads graded 0.39, step 0.31 and not determined 0.28.
- The shape of the cost is therefore the least certain claim the full version makes.

## 12. Secondary and exploratory analyses (pre-specified; unadjusted readings)

- **Threshold family** (section 7.5). Prediction: H2 negative only if DR3's rm1 models push seen boxes below 0.5, which
  DR3's decision scale suggests for a large share; H1, H3 and H4 about 0.
- **Distortion at the planner's own queries** (review finding 8a). Per model, from the cache, the line's log-odds shift
  (aligned minus neutral):
  - in T\*, on the seen box now and on the same box after a check reported it unlocked (now certain); their difference,
    the *T profile*, decides H2 by the arithmetic of section 8;
  - in L, on uncertain boxes at the root and after a look that found nothing; their difference, the *L profile*, is
    what the value-of-information planner reads when it decides whether to commit.

  These are manipulation checks. A deferral without a positive T profile, or a premature commitment without a positive
  L profile, would be a planner-side surprise and is reported as such.
- **Isolated hybrids** (review finding 8b). Exact predictions everywhere except the model's own predictions on goal
  takes that are *certain* (exact success 1), or on those that are *uncertain*. Each is computed with and without the
  line for every arm, as exact policy values. Its take-first shift in T\* and L is reported beside the model's own. The
  certain-take hybrid carries the deferral route that W8c's level and pattern hybrids cannot represent, because at the
  post-check history there is no unsettled take.
- **W8c's four hybrids** (takes, looks, pattern, level). Computed for every arm, descriptively. W8c's reading rule is
  applied when the arm's own line cost reads a positive, non-negligible difference.
- **Costly pessimistic error** (review finding 4). Each is a contrast with r0:
  - rm1's line cost in stratum T;
  - the change in "other box" first decisions in T (with the line minus without).
- **Per arm, for both planners:**
  - $d_L$, $d_{T^*}$, $d_T$ and $S$;
  - the line cost, natural-weighted and in T, T\*, L and balanced;
  - the regret with and without the line;
  - W8c's path line cost and the realised line cost;
  - first-decision departures from the oracle by kind;
  - decision changes;
  - strict settled-failing takes;
  - the fragility of the first decision. This is the share of first decisions whose take-or-gather margin is below what
    a 0.25-nat shift of the best take would move (review finding 15). It flags decisions inside the scorer's bfloat16
    rounding.
- **Side asymmetry.** rp1's line cost minus rm1's (W8c's direction asymmetry), with the caveat of section 8.
- **Arm means in dose order** for $d_L$, $d_{T^*}$, $S$ and the line cost (descriptive).
- **Theory references.** Each seed's perfect learners and goal-free control, as exact policy values, beside the trained
  models.
- **Comparison with W8c's symbolic models** (descriptive, no test; recipes and backbones differ): every primary and
  secondary quantity beside W8c's values.
- **Bridge (exploratory).** Correlations, across models, of $S$ and the line cost with each model's DR3 excess $E$.
  Within-arm variation in $E$ is small, so this is descriptive only.

## 13. Tests

`tests/research/test_DR3p.py`. On the laptop: 16 tests in about 12 s, with the 3 torch tests skipped. On ICE CPU:
all 19, including the torch tests, in under a minute.
- W8, W8c, house and DR files unchanged.
- Strata follow the oracle and reproduce; tampering is detected.
- The whole-tree key set covers everything both planners ask, and key serialisation round-trips.
- **The closed loop never calls the model after the prefetch** (both planners, policy values, all hybrids).
- **The exact predictor's policy value equals W8c's brute-force Bayes value.**
- **W8c's path measure averages to the policy value** (both planners, a distorted noisy predictor), with smaller
  variance.
- The isolated hybrids with exact predictions are the oracle.
- **Planted effects are recovered.** Every reading branch occurs (difference, negligible, no difference, not determined,
  not computed, not attributable, not shown as regret), and so does every shape (graded, step, saturating).
- Zero spread reads "not determined"; a qualified difference leaves its prediction undecided whatever its sign; the
  dose family carries attribution and the regret condition.
- The frozen version file refuses any mismatch.
- The GPU job's control: the seed-wise time guard removes whole seeds, gate A or B failing stops all work (fake
  clock), and gate A fails closed on each criterion.
- The packed and gather scorers equal W8c's on a tiny Qwen3 (timing record only), and a broken mask is detected.
- The agreement rule.

## 14. What DR3p cannot show

- *Scope.* Anything outside B's house world in LR1, W8c's paired configuration and its two planners, DR3's recipe and
  backbone. Nothing about scale.
- *Deferral.* That it is costless is a property of this configuration (one take, two steps, and a seen object cannot be
  elsewhere), and it is defined relative to W8c's tie-break. A longer horizon or more takes could make deferral costly.
- *Line cost.* It is the harm of showing the line to a model, not the harm of its training (W8c's lesson from W6). The
  regret with and without the line is reported for every arm.
- *Mechanism.* The distortion at the queries and the hybrids describe which predictions carry a decision. They do not
  identify a mechanism inside the model.

## 15. Response to the independent methodological review

The review (`review_DR3p_method_2026-12-13.md`, of f443173) found nothing fatal. Its verdict was "freeze after the listed
fixes". Every finding is answered below, before any planner outcome exists.

| Finding | Response |
|---|---|
| 1 (major, blocking) Code contradicts design: versions, episodes, H2 margin, default scorer, power scaling | Fixed. `config.py` defines the two versions of section 10 (16 seeds, 50 + 50 episodes). The margins in `config.py` are the only source of numbers for the analysis, the power runs and this note. The run mode has no scorer option: W8c's scorer only. The version is frozen in `version.json`, written by the prepare job; the analysis and the gate refuse any mismatch, and a test covers it. The power scaling now uses measured per-episode SDs (finding 6). |
| 2 (major) Modal outcome and others missing from the outcome table; P1, P2 confirmed despite "not attributable" | Fixed. Rows added for the modal outcome (H4 not determined), for a commitment shift without regret, for negative line costs and for qualified tests, plus a catch-all rule. A qualified test makes its prediction undecided (`score_predictions`; tested). |
| 3 (major) H1 joined two behaviours in two strata | Adopted. H1 is now rp1's $d_L$ minus r0's, the mirror of H2. "Direction sets the kind of first decision" needs both. $S$ is a descriptive secondary. |
| 4 (major) Deferral is a costless tie-break signature; T episodes with nothing at stake | Adopted. Deferral is labelled costless throughout and its tie-break dependence stated (section 3). H2 uses T\*, the decision-bearing part of T (oracle value strictly between 0 and 1; 86.5% of T). rm1's line cost in T and the other-box share are pre-specified secondaries, and the T profile of the distortion is reported. |
| 5 (major) Minimal version cannot answer magnitude; slope does not fit a step | Adopted. In the minimal version H3 and H4 are strong-arm contrasts with margins in points (0.8, 1.0), and it makes no magnitude claim. The full version adds a confirmatory dose family G1 to G4 with shape readings (graded, step, saturating, not determined). Section 10 says only the full version addresses magnitude. |
| 6 (major) Qualifiers not simulated; SD provenance; the cliff | Adopted. The simulation draws without-line quantities with their own between-seed and sampling spread and their cross-arm correlation, so the attribution rule and regret condition are simulated. SDs are split into sampling and between-seed parts from W8c's records (script and output committed), and the per-episode SDs of exact policy values are measured on the learners (committed). There are two brackets, a correlation-0 bracket and a path-SD bracket. The rp1 $d_L$ grid is reported. The attribution rule was made three-level, because at any affordable size a "within the margin" requirement alone fails by imprecision (section 7.4). |
| 7 (major) Hard to falsify; accounts not separated | Falsification probabilities stated (section 11). The accounts table names the secondaries that separate them (section 8), each pre-specified in section 12. |
| 8 (major) Middle link measurable from the caches; decomposition cannot see the certain-take route | Adopted. The distortion at the planner's own queries (T and L profiles) is added, along with isolated hybrids on certain and on uncertain takes (with and without the line, every arm, reported against $d_{T^*}$ and $d_L$). W8c's four hybrids are computed for every arm. Conclusions are worded at the arm level. |
| 9 (major, information gain) Seeds against episodes | Adopted. Five designs simulated at equal or lower cost. Most spread is between seeds, and exact values shrink episode noise, so 16 seeds × 50 + 50 was chosen (section 10). |
| 10 (minor) Novelty overstated | Rewritten as a cross-platform replication with stated new measurements (section 2). W8c's estimates are named beside each prediction; P4's departure from W8c's D− is explained. |
| 11 (minor) Side asymmetry untested; configuration-dependent | The side-asymmetry secondary is pre-specified. The outcome table states that any asymmetry is conditional on deferral being costless here. |
| 12 (minor) Purpose of the attributable rule | Stated (section 7.4). Its power is simulated. |
| 13 (minor) Policy-value tests; threshold "regret" | Both tests added and passing, for both planners. Regret is non-negative per episode; the threshold planner's cost is worded as a cost against its own rule (sections 6, 7.5). |
| 14 (minor) Natural weight from the stopping rule | Fixed. A frozen constant from 100,000 independent candidates (0.05518, SE 0.0007); the pooled per-version share is reported beside it. |
| 15 (minor) Scorer cost and decision noise | Cost recorded (section 9: W8c's scorer about 2.5 times slower than the packed one). The fragility diagnostic is added (section 12). |
| 16 (minor) Seed choice and competence reuse | Agreed. The results note will say the planner is driven by models certified on probes only. |
| 17 (minor) Short runtime measurement; 8-seed safeguard | Adopted. Gate part B records the first model's measured rate beside the slowest rate that still completes 8 seeds. The cost uses 700 seq/s, below both smoke-2 measurements, and the seed-wise guard protects the deadline (section 10). |
| 18 (minor) Exact policy values missing from the design simulation | Fixed. The design simulation reports exact policy values at the code to be frozen (section 8, job 7721964). |
| 19 (minor) Small code points | Fixed: the `episodes.py` docstring now gives LR1's share; contrasts and monotonicity use the version's arms only; the per-arm shift margin is 0.05, stated in section 7. `policy._child` copies `planner_looks` unchanged, which is harmless in the paired configuration (the threshold planner's second step is forced). The path-equals-value test covers the threshold planner. |

## 16. Response to the independent implementation review

The review (`review_DR3p_implementation_2026-12-13.md`, of c340025) found no blocker. Its verdict was "freeze after the
listed fixes". All findings are fixed in 52f4c16, before any planner outcome exists. After the fixes, the tests and an
end-to-end CPU dry run of the full version were rerun (`DR3p_runs.md`).

| Finding | Response |
|---|---|
| I1 (major) Zero spread read "no difference" | Fixed: such a test reads "not determined (zero spread across seeds)", shows no Holm $p$, never makes a test attributable or meets a regret condition, and its shapes read "not determined" (section 7.3; tested). |
| I2 (major) Qualified differences of the wrong sign falsified | Fixed as the design says: any qualified test leaves its prediction "undecided (qualified)", whatever its sign, P4 included (tested). |
| I3 (major) Dose family without conditions | Fixed: G1 to G4 carry attribution from the slope without the line, and G3, G4 the regret condition from the slope of the regret with the line (section 7.4; tested); the power simulation includes them. |
| I4 (minor) Caches rounded to 8 decimals | Fixed: full precision. |
| I5 (minor) A crash in gate B left "pass: true" | Fixed: the exception is caught and written as a failed gate. |
| I6 (minor) Analysis commit had to equal the run's | Fixed: the run's commit comes from `prep_ok.json`; both are recorded. |
| I7 (minor) Secondaries computed but not written | Fixed: first-decision departures by kind (premature in L, deferred in T\*, other information action, agreement; with, without and shift), line cost in T\*, and fragility are in the metrics and the report. |
| I8 (minor) Power simulation used rounded shares | Fixed: the frozen natural share and the measured T\* share (0.865); the continuous-share simplification is stated in the script and section 11; rerun. |
| I9 (minor) Job control | The guard uses the longest measured unit (160 s only before any unit); r0 runs first in each seed and its failure skips the seed; the first-model rule is explained (section 10); `--kill-on-invalid-dep=yes`; a default `-t` in the GPU script. |
| I10 (nit) Stale text | Fixed: the `config.py` docstring, the test count, the scoring-check seed (section 4), and the house and DR modules added to the frozen-file test. |
