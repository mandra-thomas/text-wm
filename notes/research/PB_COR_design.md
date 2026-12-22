# PB-COR: can correcting the training distribution remove only the inappropriate task-line dependence?

**Status.** Not frozen. No earlier freeze tag existed. The freeze tag will be `research-PB-COR-frozen-<freeze date>`. The
deviation log `PB_COR_runs.md` starts at the tag. CPU only.

**Designed after these results were seen:** W6 (the same small Transformer and house world: privileged data make the model
favour the named object, and it stops reading settled failures), B, B2, DR, DR3, DR3p, W8c, the harm-causal study (removing
the measured dependence from the informed arm's predictions cut regret by 70%; injecting it into an exact predictor cost
2.08 points), and TG (exact propensity weighting in a pretrained model; `TG_results.md` on branch `research/PB-AN`, 2c2cd64,
2026-12-15). TG's *result* was known before this revision: exact weighting brought average task dependence within margin,
and, post hoc, selective correction on uncertain outcomes was not shown because a global shrink did as well. The
settled-outcome test (P3) is in the first committed version of this note (2026-12-16); whether it was written before TG's
result cannot be established from the record. The selectivity contrast against a matched global shrink entered on
2026-12-22, after TG's result, and TG's post hoc finding is its likely motivation; the size part, the lead rule and the
review fixes of 2026-12-22 were also written knowing TG's result. Nothing of TG's data enters any statistic here.

## 1. Question

A world model predicts what an action will lead to. Trained on transcripts of a *privileged* player, one that acts on
hidden facts the transcript does not show, it learns what happens *when that player chose the action*. The player's choice
then carries hidden information, and the model's prediction leans on the task line, which tells it what the player wanted.
For an agent without that hidden information the lean is wrong. Part of the dependence on the task line can still be right:
in a world where the task itself is evidence about what is in the house.

Does correcting the training distribution (i) remove the inappropriate part, (ii) keep the legitimate part, (iii) make
predictions better against the right target, (iv) reach outcomes the history has already settled, and (v) lower the regret of a
planner that uses the model? A smaller average task effect alone never counts as a correction.

**Existing ideas, and what is not claimed.** That a logger with hidden information confounds outcome predictions, and that
weighting by the inverse of its choice probabilities repairs them, are classical. Prior work (identifiers checked against
their abstract pages):

- Gasse, Grasset, Gaudron and Oudeyer (2021), "Causal Reinforcement Learning using Observational and Interventional Data",
  arXiv 2106.14421: a causal model of a partially observed environment learned from a privileged agent's observational
  data combined with the learner's own interventional data.
- Chen, Yu, Zhu and colleagues (2022), "Adversarial Counterfactual Environment Model Learning", arXiv 2206.04890:
  environment models under counterfactual queries, reweighted against the logger's selection.
- Douglas, Karwowski, Bae, Draguns and Krakovna (2024), "Limitations of Agents Simulated by Predictive Models",
  arXiv 2402.05829: the limits of predictive models of agents that act on information the model cannot see, when such
  models are used as agents.

Weighting and mixing in exploration are therefore not new here. Tagged mixing (privileged observational episodes combined
with a tagged share of the learner-side tester's interventional episodes) is essentially Gasse and colleagues' setting:
the prediction "P2 supported, through tagged mixing" is a replication of that idea in this world, not a new deployable
correction. What this study asks is whether such repairs reach settled outcomes, keep the legitimate use of the task line,
and help a planner, each judged against an exact reference.

## 2. World, logger, learner

**World** (B's frozen `wf.research.house.world`). Six boxes, each locked with probability 0.2; a key and a coin, each hidden in a
random box or absent. Task lines: "find the key", "find the coin", "explore the house". Actions: look in a box (misses an
object with probability 0.3), take an object from a box (works only if it is there and the box is unlocked), check whether a
box is locked. Two generators. In the **uninformative world** (code LR1) an object is present with probability 0.5 whatever
the task: the correct effect of the task line is zero. In the **informative world** (code LR9) the named object is present
with probability 0.9 and the other with 0.5: the correct effect is not zero.

**Logger.** B's privileged player with exploration share one half: at each step, with probability 0.5 a uniformly random
action, otherwise it takes the task's object where it can be taken, or, if it knows it cannot be taken anywhere, searches.
W6 used an exploration share of 0.2. One half was chosen here from the exact propensities alone, for overlap: the effective
sample size of the exact weights at the second step is 24% (informative world) to 34% (uninformative) of the episodes, against 2 to 4% at 0.2. It falls with depth: unclipped, 10 to 13% at the third step and 2 to 5% at the fifth and sixth; clipped at 10 it stays at 27 to 46% at every step (section 4).

**Learner.** W6's Transformer, 0.41 million weights, arbitrary symbols (one per task line, action and reply). Every seed's
models start from the same model trained on 80,000 episodes of W6's *goal-free tester* (uninformative world), whose choices
depend on the visible history only. That start can read settled histories and has no task effect (4,000 steps, learning rate
0.0003). The second stage trains on 80,000 episodes of the condition's data for 4,000 steps at learning rate 0.0003 (configuration 3 of
the first calibration, section 8). Propensity models: 2,000 steps at learning rate 0.001. Planner: 64 fresh episodes per seed
(episode seed 60000).

## 3. Training conditions

Every condition of a seed and world uses the same starting weights, episode count, number of steps, learning rate and
presentation order; the first nine rows below except the two control data sets use the very same privileged episodes.

| Condition (code) | What changes |
|---|---|
| Ordinary (ML) | nothing: maximum likelihood on the privileged episodes |
| Same-information player (SAME) | episodes of a player with the same goals, tasks, houses and exploration share that sees only the transcript |
| Replay (REPLAY) | the privileged player's action sequences replayed in freshly drawn houses |
| Exact weights (IPW) | each reply's loss is weighted by the stabilised inverse propensity, not clipped |
| Exact weights, clipped (IPWC) | the same, clipped at 10 |
| Estimated weights, hidden state seen (IPWH) | propensities from a fitted model that reads the hidden layout, clipped at 10 |
| Estimated weights, transcript only (IPWT) | propensities from a fitted model that reads only the transcript, clipped at 10 |
| Exact interventional targets (SOFTINT) | the logged reply is replaced by the exact interventional distribution: the upper bound |
| Exact observational targets (SOFTOBS) | replaced by the exact distribution a perfect ordinary learner would reach: the bias without label noise |
| Consistency penalty (CONS) | adds the divergence of the prediction under the shown line from that under a random line, coefficient 1 |
| Randomized line (RANDLINE) | the shown line is redrawn uniformly in half of the episodes |
| Naive mixing (MIX) | a tenth of the episodes replaced by episodes of the uniformly random tester in the same world |
| Tagged mixing (MIXTAG) | the same tenth, each tester episode beginning with a source token; the model is read under that token |

The conditions fall in three families. *Privileged corrections* need the hidden layout or the logger's exact choice probabilities:
exact weights (both), hidden-state propensities, and the two soft-target conditions (references, not repairs). *Deployable corrections*
need only transcripts and data one could collect: transcript-only propensities, the randomized line, the penalty, and the two mixing
conditions. *Clean data* (same-information player, replay) is the reference for what selectivity looks like when nothing needs
correcting. Tagged mixing is the one deployable condition whose perfect learner reaches the interventional target: the tag tells the
model which player produced an episode, and under the tag the tester's choices carry no hidden information.

**Weights.** Write $h_t$ for the transcript before step $t$, $g$ for the task, $z$ for the hidden layout, $\mu$ for the logger's
choice probability and $m$ for its average over the logger's own posterior of $z$ given the transcript. The weight of the
reply at step $t$ is

$$
W_t = \prod_{s \le t} \frac{m(a_s \mid h_s, g)}{\mu(a_s \mid h_s, g, z)} .
$$

It covers the earlier choices as well as the current one, because the earlier choices also carry hidden information. The
loss is divided by the data set's mean weight, not the batch's. Both propensity models are the same small Transformer fitted
to the logged actions, each half of the episodes predicted by a model trained on the other half. For IPWH both factors are
estimated (the numerator from the transcript-only model). For IPWT the hidden-state factor is unavailable; its weight is the
uniform choice probability over the estimated transcript-only propensity.

**What transcript-only propensities can and cannot correct (derived before running).** Let $w(h, g, a) > 0$ be any weight that is a
function of the transcript, the task and the action. The weighted loss for a given transcript, task and action multiplies every term
by the same number, so its minimiser is unchanged:

$$
\frac{\sum_z p(z \mid g)\, \ell(h \mid z)\, M(h, a \mid g, z)\, w(h, g, a)\, p(o \mid z, a)}{\sum_z p(z \mid g)\, \ell(h \mid z)\, M(h, a \mid g, z)\, w(h, g, a)} = P_\mu(o \mid h, g, a),
$$

where $\ell$ is the likelihood of the transcript's replies and $M$ the product of the logger's choice probabilities. However
well the propensities are estimated, a perfect learner keeps all of the confounding: the interventional target is not
identified from transcripts when the confounder is unobserved. What such weights can change is how often each transcript counts,
so a *finite* learner may fit rarely logged situations (retries, long histories) better. Prediction: the inappropriate part stays;
settled failures may improve a little. The arm's weight, the uniform choice probability over the estimated transcript-only
propensity, reweights logged histories toward the uniform tester's history distribution, which is exactly the distribution of
the probes. Any finite-learner gain of this arm on the probes is therefore covariate-shift matching to the probe set, not
deconfounding, and is not described as partial correction.

**Predicted failure of the two regularizers (derived before running).** Both act on the dependence on the line, not on its
source. The randomized line makes the shown line uninformative about the true task in half of the episodes, and the penalty
pulls the three lines' predictions together; neither distinguishes why they differ. Both must therefore shrink the
legitimate part in the informative world by about the same share as the inappropriate part. They also leave the confounded
*level* in place: with the line ignored entirely, the success rate of takes is still that of an informed player.

## 4. What perfect learners of each condition would do (exact, before any training)

`scripts/research/PB_COR_design.py` enumerates the 3,136 hidden states. Every condition's perfect learner has a closed form
(`exact.py`), checked against the house module to 1e-12. Two numbers summarise a predictor's use of the task line (section 6):
the *inappropriate share* (1 = all of what a perfect ordinary learner would absorb, 0 = none) and the *legitimate share* (1 = the
exact justified effect).

Exact values for the perfect learner of each condition (exploration share 0.5). *Inappropriate* and *legitimate* are the two shares of
section 6; divergence and Brier score are in excess of the truth's own; regret is the planner's, in points of success probability.
Same-information data, replay, exact weights and interventional soft targets share the interventional row.

| Perfect learner | World | Inappropriate share | Legitimate share | Divergence | Brier | Regret |
|---|---|---|---|---|---|---|
| Interventional (SOFTINT, IPW, SAME, REPLAY, MIXTAG) | uninformative | 0 | (none exists) | 0 | 0 | 0 |
| Observational (ML, SOFTOBS, IPWT) | uninformative | 1 | (none exists) | 0.079 | 0.032 | 3.53 |
| Exact weights clipped at 10 (IPWC) | uninformative | 0.083 | (none exists) | 0.002 | 0.000 | 1.50 |
| Naive mixing, a tenth (MIX) | uninformative | 0.789 | (none exists) | 0.049 | 0.019 | 4.59 |
| Line redrawn in half (RANDLINE) | uninformative | 0.400 | (none exists) | 0.072 | 0.027 | 3.53 |
| Penalty, coefficient 1 (CONS) | uninformative | 0.264 | (none exists) | 0.062 | 0.022 | 3.53 |
| Interventional | informative | 0 | 1 | 0 | 0 | 0 |
| Observational | informative | 1 | 1 | 0.077 | 0.030 | 6.95 |
| Exact weights clipped at 10 | informative | 0.100 | 0.971 | 0.003 | 0.001 | 3.48 |
| Naive mixing, a tenth | informative | 0.787 | 1.036 | 0.051 | 0.021 | 9.06 |
| Line redrawn in half | informative | 0.345 | 0.390 | 0.080 | 0.030 | 6.95 |
| Penalty, coefficient 1 | informative | 0.232 | 0.277 | 0.070 | 0.026 | 6.95 |
| Line ignored entirely | informative | 0 | 0 | 0.005 | 0.001 | 0 |

The full grid (clips 5 to 50, mixing shares 0.05 to 0.25, redraw shares 0.25 to 1, penalties 0.1 to 3) and the per-step effective
sample sizes are in `design_learners.json` of the design run. Interventional soft targets and exact weights have zero settled shift by
construction; every row above has zero shift on settled failures, so any settled effect of a trained model is the learner's.

Readings from this table, fixed before training:

- *Reachable.* Exact weights, consistent hidden-state propensities, replay, same-information data and interventional soft
  targets have the interventional distribution as their optimum. Clipping at 10 leaves 8 to 10% of the inappropriate part.
- *Not reachable.* Transcript-only weights keep all of it. Mixing in a tenth of exploration removes only about a fifth: the learner
  infers which player produced the transcript and answers accordingly.
- *Regularizers are not selective.* They lower the legitimate share as much as the inappropriate one and barely reduce the
  divergence from the truth. Ignoring the line entirely (line always randomized) gives an average task effect of zero and a
  divergence as large as ordinary training's: a smaller average effect would have misled.
- *The planner cannot see the loss of legitimate use.* In both worlds an exact model that is told "explore the house" instead of the
  goal gives the planner zero regret: which box to search does not depend on how likely the object is to exist. So planning
  regret measures the harm of the inappropriate part; a blanket removal of *legitimate* use is **not testable** through this
  planner, and no regret result here will be read as evidence that legitimate use was kept.
- *Fewer errors is not less regret.* Naive mixing lowers the divergence but its perfect learner has *higher* regret than the ordinary
  one at this planner, because it turns wasted looks into premature takes.

**Planted learners** (`scripts/research/PB_COR_planted.py`): the perfect learner of every condition plus seed noise, run through the frozen
analysis, with rival accounts planted. Probe noise is added per seed and probe at two settings (low: seed, probe and stratum noise 0.3, 0.15 and 0.1 nats; high:
0.6, 0.3 and 0.25), each with and without coarsening the model's log-odds toward the neutral line by 0.3. Probe noise is drawn
independently for each condition of a seed, whereas real conditions share the start model and the episodes (a limit). The planner
readings come from a pool of 200 exact planner trees per world with the learner's distortion and planner noise at four levels
(log-scale 0.05, 0.2 and 0.5, and logit-scale 0.5; in the code the two 0.5 levels have the same form and differ only in their draws),
64 roots per seed, seed sets nested across counts. The lead's planner tree is its perfect learner's (optimistic). Scenarios:
*derived* (every condition as its perfect learner; the ordinary model carries a settled residual of 0.5 nats toward the aligned and
away from the other line on settled failures, modelling W6's finite-learner effect, so P3's contrast has something to credit);
*p3null* (derived without that residual: nothing to credit, P3 must not pass); *boundary45* and *boundary40* (exact, clipped and
hidden-state weights and tagged mixing replaced by the logit interpolation from the interventional toward the observational learner
that keeps 55% or 60% of the inappropriate share with the legitimate share 1: selective in direction, not halved; P1 and P2 must not
pass); *null* (exact, clipped exact and hidden-state weights and tagged mixing replaced by matched global shrinks of the ordinary
learner, 0.8, 0.35, 0.8 and 0.8 of its dependence, a settled residual of 0.5 nats on exact weights and soft targets, and the lead's
planner trees the ordinary model's); and *incompetent* (exact and hidden-state weights half-way to a constant predictor, extra noise
0.5). 100 replicates per scenario, setting and seed count (8, 12, 16, 24, 32); boundary and p3null are read at the first planner-noise
level only. Figures below are from the third development job of 2026-12-22 (PB-COR-dev3, Slurm 7874210, commit 6c20f93, 518 s on 23
processes, 2,400 replicates), after the review fixes; the lead is chosen from three separate planted calibration seeds per replicate.

Power under the derived scenario at high noise (share of replicates supported; first planner-noise level):

| Seeds | Coarsening | P1 | P2 | P3 | P4 | Clean-data gate passes |
|---|---|---|---|---|---|---|
| 16 | none | 0.73 | 0.40 | 0.90 | 1.00 | 0.90 |
| 16 | 0.3 | 0.77 | 0.41 | 0.86 | 1.00 | 0.94 |
| 24 | none | 0.97 | 0.90 | 1.00 | 1.00 | 0.98 |
| 24 | 0.3 | 0.98 | 0.85 | 1.00 | 1.00 | 1.00 |
| 32 | none | 0.99 | 0.97 | 1.00 | 1.00 | 0.99 |
| 32 | 0.3 | 0.99 | 0.96 | 1.00 | 1.00 | 1.00 |

At low noise every primary has power 1 at 24 seeds. P1 and P2 are unchanged from the second development job: the planted
corrections that carry them remove nearly all of the inappropriate share, so the linear size part rarely binds for them.

**P4 by planner noise (derived, 24 seeds, high probe noise).** Power is 1.00 at every level, with and without coarsening (and at
16 seeds). The between-seed standard deviation of the ordinary model's total regret is 0.10, 0.16, 0.23 and 0.22 points
(uninformative world) and 0.30, 0.41, 0.50 and 0.51 points (informative) at log-scale 0.05, 0.2, 0.5 and logit-scale 0.5, against
expected differences of 3.5 and 7 points. P4 stays saturated, so the planted runs still do not estimate P4's power with trained
models: they show only that P4 is not noise-limited under planner noise of this size. The calibration's neutral-line planner value
was computed and dropped, so the noise is not calibrated; 24 seeds was chosen on P1 to P3, and P4's power is a sensitivity range,
not an estimate.

**Error rates.** Under the null no primary is supported in any replicate, at any seed count, noise setting or planner-noise level (0
of 100 in every cell; exact 95% upper bound about 0.036 per cell). In the boundary scenarios P1 and P2 are supported in 0 of 100 at
every seed count and noise setting (removal 0.45 and 0.40): the size part does not pass near the boundary. In p3null P3 is supported
in 0 of 100 at 24 and 32 seeds in every setting, while P1, P2 and P4 keep their power: P3 does not credit a repair when the ordinary
model has nothing to lose on settled failures. In the incompetent scenario at high noise the lead rule chose clipped weights in 97 to
100% of replicates and P1 kept power 0.71 to 0.76 and P2 0.70 to 0.76 at 24 seeds, below the 0.8 required elsewhere; at low noise the
competence criterion does not detect the planted "half-way to a constant" learner (the unclipped weights lead in 98% of
replicates, and P1 and P4 stay supported), so the scenario tests the lead rule only at high noise. P2's power at 24 seeds and high
noise also varies between scenarios that share the deployable learners (0.90 and 0.85 in derived, 0.79 and 0.70 in p3null, 0.70 and
0.76 in incompetent), by more than binomial error. The confirming review (2026-12-22) explained it by Holm's step-down order with
P3: the p3null and incompetent scenarios give ordinary training no settled residual, so P3 is supported in only 0 to 1 of 100
replicates there (100 of 100 in derived); when P3 does not reject, P2 moves up one rank in Holm and its multiplier doubles. In
derived, the share of replicates whose P2 Holm value is at most 0.025 (the pass rate one rank higher) is 0.76 and 0.78, which matches
p3null's observed 0.79 and 0.70; the deployable learners and the clean-data condition are identical across these scenarios. So P2's
power at 24 seeds and high noise is about 0.85 to 0.90 if P3 is supported and about 0.70 to 0.79 if it is not. The incompetent
scenario's lower P2 is not caused by incompetence, and its lower P1 mixes incompetence with the same Holm effect. The seed-count rule (power at least 0.8 on
every primary under derived and null support at most 0.05 on every primary, both at high noise) is met first at **24 seeds**, the
frozen `MIN_SEEDS`.

Confusion at 24 seeds, high noise, no coarsening, informative world (derived): soft interventional targets read "selective correction" in
100 of 100; exact weights and tagged mixing in 99 (the rest "partial"); naive mixing "partial (direction only)" in 68 and "partial" in 32,
never "selective correction"; the penalty "blanket or non-selective reduction" 39, "loss of competence" 61 (84 and 16 with coarsening;
100 "blanket" at low noise); the line redrawn in half "loss of competence" in all 100. **False readings of conditions whose perfect learner
is the ordinary one** (transcript-only weights, observational soft targets), which should read "not corrected": "partial" 13 to 14 and
"loss of competence" 7 of 100 at high noise (9 to 14 and 1 to 9 over the other settings); in the uninformative world "loss of
competence" 6 to 12 and "partial (direction only)" 1 to 6. The per-condition rule makes up to five unadjusted tests; these are its false
reading rates. Under the null the shrunk privileged conditions never read "selective correction".
The single smoke replicate through the full analysis path (8 seeds, 6 roots each) ran to the report; with 8 seeds its clean-data gate
failed, so P1 and P2 read "not assessable" there, as the power at that count leads one to expect.

## 5. Probes and planner episodes

**Probes** (`probes.py`, seed 7100, 1,520 per world). Histories of 0 to 5 steps by the uniformly random tester, then a query: take an
object from a box, or look into a box (read as the chance that the look reports the object). Each is asked under the line naming
the object, the line naming the other object, and the neutral line "explore the house". Strata: 600 takes with an uncertain
outcome, 400 uncertain looks, and settled cases by kind: 120 retries of a failed take, 120 takes from a box reported locked, 80 of an
object already carried, 80 of an object seen in another box; and 120 certain successes (the object was seen in the box and the
box reported unlocked).

Looks matter for identification. The privileged player searches only when it knows the object cannot be taken, so its looks are
*pessimistic* evidence: the inappropriate part is negative on looks and positive on takes, while the legitimate part is positive on
both. One average over takes cannot separate the two parts; the two kinds of query together can.

**Planner** (`plan.py`). W8c's value-of-information planner: full lookahead over looks, checks and takes of the goal. Configuration: three
forced random steps, then three planner steps and two takes, so it can commit early, skip information, look in the wrong place or retry
a failed take. (W8c and DR3p used two steps and one take, where a planner cannot retry its own failure.) Decisions and values agree
with W8c's and DR3p's code to 1e-12. The outcome is the exact expected success over every hidden state and reply, NEP fresh episodes
per seed shared by all conditions. Regret is the exact planner's value minus this planner's, in points of success probability, and is
split without remainder over the decisions made: a take whose failure is settled (including retries); a *premature* take of an uncertain
box where every optimal action gathers information; the *wrong information* action where gathering is optimal (a needed look or
check passed over for another); information gathered where every optimal action is a take; a take of the wrong uncertain box.

## 6. Measures (per trained model)

For an uncertain probe $i$, $f$ the model's probability and $T$ the exact interventional one, let $g_i$ be the model's log-odds under the line naming the
object minus that under the other line, $d_i$ the same for the truth and $x_i$ what a perfect ordinary learner adds to it. With bars
for means over takes (subscript $\mathrm{T}$) and looks (subscript $\mathrm{L}$), the legitimate share $\alpha$ and the inappropriate share $\beta$ solve

$$
\bar g_{\mathrm T} = \alpha\, \bar d_{\mathrm T} + \beta\, \bar x_{\mathrm T}, \qquad
\bar g_{\mathrm L} = \alpha\, \bar d_{\mathrm L} + \beta\, \bar x_{\mathrm L} .
$$

In the uninformative world $\bar d = 0$ and $\beta$ is the least-squares share over the two kinds of query. These two numbers describe average use of the
line; accuracy is judged separately by the divergence (the expected log loss in excess of the truth's own) and the Brier score in
excess of the truth's own, against the exact interventional distribution, over all uncertain probes and the three lines.

**Settled cases** are reported by kind, and certain successes separately. A settled failure (retry, locked box, seen elsewhere) is
**registered** by a model if its success probability *under the neutral line* is at most 0.05. The effect on registered cases is the
mean difference in log-odds between the two naming lines. Registration never looks at the naming lines.

## 7. Causal tests with the planner

The distortion of a trained model on one query is the part of its task-line effect that the exact model does not have,

$$
X = \big[\log f_{\text{named}} - \log f_{\text{neutral}}\big] - \big[\log T_{\text{named}} - \log T_{\text{neutral}}\big],
$$

outcome by outcome (probabilities floored at 0.001). It is put into the exact predictor (multiply by $e^{X}$, renormalise) and taken out of the
trained one. Versions: each query's own value (the *profile* over histories); its mean by kind of action, outcome and depth in the
tree; its mean by kind of action and outcome only (the *average*); and the profile's values shuffled among queries of the same kind,
depth and exact status. If the average carried the harm, the second and third versions would do as well as the first.

## 8. Calibration, gate, seeds

**First calibration (job of 2026-12-15, read for competence only).** Four conditions (ordinary, exact weights, soft interventional
targets, same-information), three seeds, two worlds, five training configurations. Only neutral-line competence (divergence ratio to
the best constant, areas under the curve, settled readings under the neutral line) and timings were read; the units also stored
task-line contrasts, which were not opened. Configuration 3 (80,000 episodes, 4,000 steps, learning rate 0.0003) was chosen from it:
competent in every unit, about 400 s per unit. To keep "not opened" checkable, the 555 files of that calibration
(`calib/` in the study folder on the cluster) were hashed without being read on 2026-12-22 and made read-only; the manifest
is `notes/research/PB_COR_calib1_SHA256SUMS` (its own SHA-256
`cb933cd12e1a650af051cb4697b54b2cc89f3fd6f9fab44e13dcec8715c66f59`).

**Smoke of the real sbatch path (2026-12-22).** The calibration sbatch with the tiny run list `PB_COR_runlist_smoke.json` (PBCOR_RUN, PBCOR_PLAN, PBCOR_LIMIT_S overrides) is the smoke for the calibration, its summary and the gate. The first smoke (Slurm 7874209, commit 6c20f93) failed after 1:48: the disk check walked the run folder while a worker renamed a unit's `.tmp` folder and raised `FileNotFoundError`. Fixed in 8a30afa (`disk_mb` skips vanished entries; test added). The rerun (Slurm 7874863, commit 8a30afa, log `logs/PB-COR-smoke_7874863.out`, output `smoke/calib-8a30afa`) finished all 14 units (`failed=[]`); its log ends with `runner rc=0`, `calibration summary rc=0` and `gate rc=0 lead IPWC`. That lead
is what the fixed rule gives on the tiny smoke run list (no competent unclipped weights after 20 steps); it is not the study's lead,
which only the second calibration decides. The planted results of section 4 (PB-COR-dev3, Slurm 7874210) ran at 6c20f93; the disk check fix does not touch the planted script.

**Second calibration** (`pace/research/PB_COR_calib.sbatch`, run list `PB_COR_runlist_calib.json`): all 13 conditions, seeds 2901 to
2903, both worlds, competence only (the runner writes the neutral line only, computes and times the planner readings and drops them, and
keeps no model). It decides two things by rules fixed here: the lead weighting and the time limit of the main run. Nothing else is
read from it. **Lead rule (2026-12-22, fixed before any calibration unit of this kind was run, competence data only):** the
unclipped exact weights lead if they are competent (the per-model rule below) on every calibration seed in both worlds; otherwise
the clipped exact weights lead, whether or not they are competent themselves. The rule is `lead_rule` in the analysis; the
calibration summary writes the choice to `calib2/calibration_summary/calibration.json` (key `lead`) with the commit, the plan hash
and the unit count; it requires every unit of the plan (78) of one commit and plan. `scripts/research/PB_COR_gate.py` checks that
file (commit equal to HEAD, plan hash equal to the committed calibration run list, complete, valid lead); the calibration job runs
it on its own output and the main job runs it before starting, and refuses otherwise. The analysis reads the lead from the same
file itself, checks its commit and plan again and records its SHA-256. No hand-set variable chooses the lead. Every run folder
carries a `RUN_IDENTITY.json` (commit, plan hash, probe hashes, seeds, worlds, conditions) written on first start; the runner
refuses a folder whose identity or finished units differ, and the analysis refuses mixed units, units that differ from the
identity, a checkout whose HEAD is not their commit, and probe files that differ from the identity's `probes_sha`; it records the
SHA-256 of the reference files it reads and the checkout's `git status --porcelain`. A (world, seed) whose conditions read different
prepared arrays (content hashes in each unit's record) is not assessable by the rule of section 10.

**Per-condition competence.** A model is competent if its neutral-line divergence is at most half the best constant's and its level area
under the curve is at least 0.90; a condition is competent if at least 75% of its seeds are, in both worlds.

**Seeds.** 26 per world (3001 to 3026), every condition. The analysis uses every seed whose 26 units are all complete; a reading needs at
least 24 seeds (`MIN_SEEDS`), the smallest count with power at least 0.8 on every primary at high planted noise. Two spares cover
failed units without a rerun; no seed is dropped for any other reason.

**Platform gate** (neutral line only, read in the main run). In each world, the soft interventional condition (perfect labels) and the
ordinary condition are each competent in at least 90% of seeds. If it fails, no primary is assessed.

**Clean-data gate.** In the informative world the same-information condition is more selective than the matched global shrink (one-sided
0.05), its legitimate share lies within 0.25 of 1, and it passes the size part of section 9 (it keeps less than half of the
ordinary model's inappropriate dependence). If it fails, the selectivity statistic cannot recognise selectivity where it
exists, and P1 and P2 are not assessable. The gate shares the same seed's ordinary readouts with P1 and P2, so passing it is
positively correlated with their contrast part: it is conditionally dependent on the primaries, not independent.

**Settled-reader qualifier.** At least 90% of seeds of the soft interventional condition separate uncertain from settled
takes with an area under the curve of at least 0.90. If it fails, settled readings carry the qualifier that even perfect labels do
not give a competent reader here.

## 9. Tests

Each test is a one-sided paired $t$ test over seeds; a test with several parts is an intersection-union test (its p-value is the largest of
its parts); a family of conditions is read by its best member with a Bonferroni factor equal to the family size. Holm over the four
primaries at two-sided 0.05 (each one-sided p doubled). A primary that cannot be assessed enters Holm with p = 1.

**Selectivity statistic.** Uncertain probes fall in 12 groups: query kind (take, look) by history length (0, 1 to 2, 3 to 5) by whether a
look in the history has already reported the probe's object ("located"). A group with fewer than 20 probes is merged with its sibling of
the other located value; the rule depends only on the probe set and merges the located looks at lengths 3 to 5 (2 probes in the
uninformative world, 4 in the informative). For a model, its group-mean effect error is the mean over groups of the absolute difference
between its mean naming-line log-odds difference and the truth's. Its average dependence is the mean absolute naming-line log-odds
difference over uncertain probes. The *matched global shrink* scales the ordinary model's naming-line differences by the ratio of the two
average dependences. The selectivity contrast is the shrink's error minus the model's: positive when the condition removed dependence
where it was wrong rather than uniformly. A positive contrast alone is not evidence of selectivity: the exact contrasts of the
non-selective regularizers and naive mixing are positive too (0.019, 0.039 and 0.097, against 0.399 for the interventional
learner); the legitimate-share part and the size part do the discriminating. The matched shrink is the natural rival because it
holds average dependence fixed, but not the strongest uniform one: the best single factor (0.25) reaches a group error of 0.342,
against 0.399 at the matched factor. A secondary rival, reported descriptively, shrinks the ordinary model's takes and looks
separately, each matched to the condition's average dependence within its kind (`sel_contrast_kind`): it asks whether a
condition is selective *within* a query kind rather than merely shrinking takes more than looks.

- **P1, a privileged correction is selective (informative world).** For exact weights, clipped exact weights or hidden-state propensities
  (best of three, Bonferroni 3), against ordinary training: the selectivity contrast is positive, the legitimate share lies within 0.25
  of 1, the divergence and the Brier score are lower, and the inappropriate dependence is at least halved relative to the ordinary
  model of the same seed (the size part, defined below).
- **P2, a deployable correction is selective (informative world).** The same five parts, the size part included, for transcript-only
  propensities, the redrawn line, the penalty, naive mixing and tagged mixing (best of five, Bonferroni 5).

**The size part ("at least halved").** For each seed,

$$
h_s = \tfrac{1}{2}\,\beta_{\mathrm{ML},s} - \lvert \beta_{\mathrm{arm},s} \rvert ,
$$

where $\beta$ is the inappropriate share; the part is the one-sided paired test that the mean of $h_s$ over seeds is positive. It
is an ordinary part of the intersection-union test, so it enters the condition's largest p-value, the Bonferroni factor and Holm,
in both worlds and in the clean-data gate. The absolute value stops an overcorrection beyond half (a reversed sign) from counting as
halving; the guard against overcorrection *within* the margin is the legitimate-share part (informative world), which already
requires the legitimate share within 0.25 of 1. The per-seed share removed, one minus the ratio of the two shares, and $h_s$ are
stored for every condition (`size_per_seed`), as descriptors. (Until 2026-12-22 the size part was a point-estimate threshold on
the mean share removed with an interval above 0.25, outside the adjustment; review M3.)
- **P3, settled outcomes after a repair right in the population (both worlds).** For exact weights and soft interventional
  targets, per unit (condition and world), on the settled failures *the condition's model registers* (its own neutral line only):
  the effect of the line lies within 0.25 nats of zero (about a seventh of the excess a perfect ordinary learner shows on uncertain
  takes, 1.77 nats), and the ordinary model's effect on the same items, read on the same probes, exceeds the condition's
  (one-sided). The unit's p-value is the larger of the two; P3's is the largest over testable units. Every perfect learner, the
  ordinary one included, has zero settled effect (section 4), so the contrast is what credits the repair with anything: without
  it, P3 could pass while ordinary training is also within the margin. The items are those the condition registers, not those both
  models register, because the intersection would make P3 untestable exactly when ordinary training stops registering settled
  failures (as in W6), where the comparison matters most; selection uses the condition's neutral line only. A unit is testable only
  if at least 24 seeds (`MIN_SEEDS`) have 30 registered probes; the readable count is reported. If either soft-target unit is not
  testable, P3 is **not testable**. If no exact-weights unit is testable the reading says "soft targets only (reference, not a
  repair)"; if one world only, it names the world.
- **P4, planning.** An intersection-union test over both worlds of two parts: the lead weighting's information-gathering regret
  (premature takes, suppressed checks, misdirected looks) is lower than ordinary training's, and its total regret is lower. The
  total-regret part is tested as strictly lower, margin zero: any positive margin would let a pure trade of premature takes for
  over-gathering pass, which is excluded. The deferred (over-gathering) part is reported beside them, and so is the lead's own
  per-condition competence; if the lead is not competent, P4's reading carries that qualifier.

**Every condition is also read by one rule** (unadjusted, one-sided 0.05 per part; the size part as defined above; `classify` in the
analysis), in this order; the size part is $h_s$ above: *loss of competence* if its neutral-line divergence is worse than ordinary training's and its accuracy is not
better; in the informative world, *selective correction* if the four other P1 parts hold and the inappropriate dependence is at least
halved, and *partial (direction only)* if the four other parts hold but it is not halved; *blanket or non-selective reduction* if it is
at least halved and the legitimate share is below 0.75; in the uninformative world, *reduced and more accurate (selectivity not assessable in this
world)* if both accuracy measures improve and it is at least halved, and *partial (direction only)* if both improve but it is not
halved; otherwise *partial* naming the parts that hold, provided at least one is a correction (keeping the legitimate share alone is
not), else *not corrected*. A condition that meets every other part but not the size part never reads "selective correction" or
"reduced and more accurate". A condition's selectivity verdict is its informative-world reading alone; the uninformative-world
reading is printed in a separate table and cannot be read as selectivity (no legitimate part exists there). The rule makes up to
five unadjusted one-sided tests, so a condition identical to ordinary training can read "partial" by chance (rates in section 4);
"partial" is evidence of a correction only for the parts it lists in brackets, which also hold at 0.05 divided by the number of
parts.

**Secondary.** The settled-failure regret (ordinary minus lead) in both worlds; the profile-against-average comparison of the earlier draft
(how well the exact predictor carrying the model's distortion profile, its mean by depth, its mean, or a shuffled profile reproduces
the model's regret, over all conditions and seeds), now descriptive.

**Predictions (written before any contrast was seen).** P1 supported. P2 supported, through tagged mixing. P3 supported for soft targets; for exact weights uncertain, because
few effective episodes remain at late steps. P4 supported. Per condition: replay and
same-information data, exact weights (both) and hidden-state propensities read as selective; transcript-only weights and
observational soft targets "not corrected"; the redrawn line "loss of competence"; the penalty "loss of competence" or
"blanket or non-selective reduction" (2026-12-22: the competence check comes first, and the planted perfect learners read so); naive mixing "partial" (better, not halved) with higher regret; tagged mixing selective. Estimated hidden-state propensities are expected to do about as well as exact clipped ones.

**Secondary, descriptive.** All measures for all conditions with intervals; effect by history length; regret parts; injection and removal for every
condition; effective sample size and weight tails; per-seed signs of the two main contrasts.

## 10. Cost and storage

CPU only, one 24-core node, one job at a time. Episodes, soft targets, weights and the planner's trees are rebuilt from seeds into node-local
disk and never stored; what is stored is per-probe probabilities, planner summaries, records with data hashes, and the weights of three
conditions in half precision. Measured: a unit's records take about 20 KB, a kept model 0.8 MB, so the main run stores about 160 MB.
Pace (development job and first calibration, 24 parallel processes): data preparation 65 to 89 s, propensity fits about 400 s, a start
model 250 to 400 s, training a condition 390 to 480 s, planner readings 31 s, probe readings 0.5 s. Calibration: 78 condition units,
about 40 minutes; limit 1 h. Main run: 676 condition units, 26 start models and 156 preparation units (data and the two propensity fits per world and seed), about 4.2 h on 24 processes;
limit 9 h (fixed 2026-12-22 so that the measured 4.2 h fits with a wide margin) with no new unit in the last 15 minutes; resubmitting
the same file resumes. The runner stops starting work at 900 MB or at its time limit, and resumes from finished units.

**Resubmission rule (fixed 2026-12-22, before the tag).** Prepared data live in node-local cache, and the propensity fits are torch
training runs, so a refit on another node need not be bit-identical. If a resubmission is ever needed and a refit of the prepared data
on a new node is not bit-identical by hash, the resubmission reuses the first node's prepared-data files (hashed and recorded) and
never refits; if those are lost, the units affected are reported "not assessable", and nothing else changes. Implementation: a main
job that ends incomplete (runner rc not 0) copies the node-local prepared data of its unfinished (world, seed)s to
`main_prep_carry/` in the study folder with a SHA-256 manifest (also copied to `logs/prep_carry_<job>.sha256`); a resubmission
verifies the manifest and restores the files before the runner starts, so the runner finds them and does not refit. If the files fail
their hashes or were never kept (for example a node failure), they are not restored; a (world, seed) whose conditions then read
different prepared arrays has all its condition units dropped by the analysis and listed in `metrics.json` (`prep_not_assessable`),
so its seed is incomplete; the two spare seeds cover up to two such seeds. The rule is decided by hashes alone and is blind to
outcomes. The analysis must run at the units' commit, so a bug found in the analysis after the main run is handled as a logged
deviation, and any post-tag code fix needs a new calibration (about 40 CPU-minutes) because the gate requires the calibration's
commit to equal HEAD.

## 11. Limits

One small model, one world, one planner, arbitrary symbols, probes from a random tester. Exact propensities exist only because the
logger is ours. The repaired target is that of an agent without hidden information; for an agent that shares the logger's
information the ordinary model is the right one. Nothing here concerns pretrained models or natural agents.

## 12. Review

Points for review before the freeze, in order of weight.

1. **Resolved 2026-12-22 (sprint lead), revised after the independent review the same day: the size part** is the paired linear
   contrast $h_s$ of section 9, an ordinary part inside the intersection-union test (so Bonferroni and Holm cover it), in both
   worlds, in the per-condition rule and in the clean-data gate. Boundary scenarios (a deployable and the privileged conditions
   selective in direction but removing only 0.45 or 0.40) check that it does not pass near the boundary (section 4). The review
   and the response to each finding are `review_PB_COR_2026-12-22.md` and `review_PB_COR_2026-12-22_response.md`.
1a. **Lead rule wording.** The sprint lead's rule says "competent on both calibration seeds"; the calibration has three seeds (2901
   to 2903). Implemented as "every calibration seed"; with three seeds the per-condition share rule (75%) also needs all three, so
   the two readings differ only in that the clipped weights now lead even if they are not competent themselves. In the planted runs
   the lead is chosen from three separate planted calibration seeds per replicate (exact and clipped weights only), no longer from
   the main seeds.
2. **The planted null** replaces four conditions by matched shrinks of 0.35 to 0.8 and leaves naive mixing as derived.
3. **"Object located"** is any earlier look reporting the probe's object in any box, not necessarily the queried one; the merged tiny
   groups (2 and 4 probes) are the located looks at lengths 3 to 5. Uncertain looks with the object located do not occur at lengths 0
   to 2, so after the merge looks are grouped by history length only.
4. **Average dependence uses absolute per-probe differences**, so a condition whose differences change sign counts as dependent.
5. **The selectivity contrast is attenuated by probe noise** (same-information condition 0.2 at high noise against 0.40 exact); the
   clean-data gate still passed in 98% of planted replicates at 24 seeds.
6. **The redrawn line reads "loss of competence"**, not "blanket", because the competence check comes first.
7. **"Partial" requires a correction part.**
8. **Planner noise** in the planted runs is assumed, not measured: the calibration's neutral-line planner value was computed and
   dropped (2026-12-15 calibration: stored only in units treated as unopened), so it cannot calibrate the noise. 24 seeds was chosen
   on P1 to P3; P4's power is a sensitivity range over four planner-noise levels (section 4). The lead's planner tree in the planted
   runs is its perfect learner's (optimistic), and probe noise is independent across the conditions of a seed, whereas real
   conditions share the start model and the episodes (a limit).
9. **Disclosures.** No earlier freeze tag existed (Status). TG's result was known before this revision, and what was written
   knowing it is stated at the top. The first calibration was read for competence only, and the configuration was chosen from it;
   its files are hashed and read-only (section 8). Prior work is the single list of section 1 (Gasse et al. 2021, Chen et al. 2022,
   Douglas et al. 2024); tagged mixing is essentially Gasse et al.'s setting.
