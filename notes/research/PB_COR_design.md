# PB-COR: can correcting the training distribution remove only the inappropriate task-line dependence?

**Provenance, 2026-12-16.** This file was untracked until its first commit. The status line below names
`research-PB-COR-frozen-2026-12-15`. That tag is not in this repository and not on origin (only `PB-COR-dev1` and
`PB-COR-dev2` exist). This note is not frozen. The extra `allrefs_*.npz` write in `PB_COR_design.py` is part of the same
draft.

**Status.** Design note, 2026-12-15. The following sentence is retained and is not a freeze: it claimed a freeze at the
annotated tag `research-PB-COR-frozen-2026-12-15`; before that tag only exact calculations, planted learners and
competence readings under the neutral line existed (section 8). Changes after the tag are logged in `PB_COR_runs.md`.
CPU only. No `PB_COR_runs.md` was present when this provenance line was added.

**Designed after these results were seen:** W6 (the same small Transformer and house world: privileged data make the model
favour the named object, and it stops reading settled failures), B, B2, DR, DR3, DR3p, W8c, the harm-causal study (removing
the measured dependence from the informed arm's predictions cut regret by 70%; injecting it into an exact predictor cost
2.08 points) and the design (not the results) of TG, which applies exact propensity weights in a pretrained model.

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
weighting by the inverse of its choice probabilities repairs them, are classical. Gasse, Grasset, Gaudron and Oudeyer
(2021, arXiv 2106.14421) learn a causal model of a partially observed environment from a privileged agent's observational
data combined with the learner's own interventional data. Chen and colleagues (2022, arXiv 2206.04890) study
environment models under counterfactual queries and reweight against the logger's selection. Weighting and mixing in
exploration are therefore not new here. What this study asks is whether such repairs reach settled outcomes, keep the
legitimate use of the task line, and help a planner, each judged against an exact reference.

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
sample size of the exact weights at the second step is 24 to 34% of the episodes, against 2 to 4% at 0.2 (section 4).

**Learner.** W6's Transformer, 0.41 million weights, arbitrary symbols (one per task line, action and reply). Every seed's
models start from the same model trained on 80,000 episodes of W6's *goal-free tester* (uninformative world), whose choices
depend on the visible history only. That start can read settled histories and has no task effect. The second stage trains on
CFG_TEXT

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
settled failures may improve a little.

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

EXACT_TABLE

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
analysis, with rival accounts planted. PLANTED_TEXT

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

CALIB_TEXT

**Gate** (neutral line only, read in the main run on the interventional-target condition, which has perfect labels). *Uncertain outcomes:*
in each world, at least 90% of seeds have a divergence at most half of the best constant's and rank high above low probes with an area
under the curve of at least 0.90. If it fails the study stops. *Settled outcomes:* at least 90% of seeds separate uncertain from settled
takes with an area under the curve of at least 0.90. If it fails, settled readings carry the qualifier that even perfect labels do
not give a competent reader here.

## 9. Tests

NSEEDS Each test is a one-sided paired $t$ test over seeds; a test with several parts is an intersection-union test (its p-value is the
largest of its parts). Holm over four at two-sided 0.05 (each one-sided p doubled). The lead repair is exact weights without clipping:
the only repair that is both exact in the population and uses only logged replies.

- **P1, selective correction (informative world).** Against ordinary training, exact weights leave at most half of the inappropriate
  share, *and* the legitimate share lies within 0.25 of 1, *and* the divergence *and* the Brier score are lower.
- **P2, settled outcomes after a correct repair (both worlds).** On registered settled failures the effect of the line lies within
  0.25 nats of zero, for exact weights *and* for interventional soft targets, in both worlds. 0.25 nats is about a seventh of the excess
  a perfect ordinary learner shows on uncertain takes (1.77 nats). *If it is supported*, what remains on settled cases after
  ordinary training was the confounded signal generalizing. *If an effect remains beyond the margin*, it belongs to the learner.
  A model needs 30 registered probes, and 75% of seeds must have them; otherwise the reading is **not testable**.
- **P3, planning.** Exact weights have lower regret than ordinary training in both worlds.
- **P4, profile against average.** For the ordinarily trained models, the regret of the exact predictor carrying the model's profile is closer
  to the model's own regret than that of the exact predictor carrying only its average, in both worlds (paired absolute errors).

**Every condition is also read by one rule** (unadjusted, 95% intervals; `classify` in the analysis): *selective correction* if the
inappropriate share is at least halved, the legitimate share lies within 0.25 of 1 and both accuracy measures improve; *blanket
removal* if the inappropriate share is at least halved and the legitimate share is below 0.75; *loss of competence* if the neutral-line
divergence is worse and accuracy is not better; otherwise the parts that hold are named.

**Predictions (written before any contrast was seen).** P1 supported. P2 supported for soft targets; for exact weights uncertain, because
few effective episodes remain at late steps. P3 supported. P4 supported (from the harm-causal study). Per condition: replay and
same-information data, exact weights (both) and hidden-state propensities read as selective; transcript-only weights and
observational soft targets "not corrected"; both regularizers blanket removal; naive mixing "better, not halved" with no lower
regret. Estimated hidden-state propensities are expected to do about as well as exact clipped ones.

**Secondary, descriptive.** All measures for all conditions with intervals; effect by history length; regret parts; injection and removal for every
condition; effective sample size and weight tails; per-seed signs of the two main contrasts.

## 10. Cost and storage

CPU only, one 24-core node, one job at a time. Episodes, soft targets, weights and the planner's trees are rebuilt from seeds into node-local
disk and never stored; what is stored is per-probe probabilities, planner summaries, records with data hashes, and the weights of three
conditions in half precision. STORAGE_TEXT The runner stops starting work at 700 MB or at its time limit, and resumes from finished units.

## 11. Limits

One small model, one world, one planner, arbitrary symbols, probes from a random tester. Exact propensities exist only because the
logger is ours. The repaired target is that of an agent without hidden information; for an agent that shares the logger's
information the ordinary model is the right one. Nothing here concerns pretrained models or natural agents.

## 12. Review

REVIEW_TEXT
