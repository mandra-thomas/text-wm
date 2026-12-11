# Hypotheses program: why does a trained world model let the task line move its predictions?

**Status.** 2026-12-11, exploratory. Written after the results in `theory_validation_results.md`. The candidate results in
section 3 were derived after A's numbers were read, so A does not test them. Section 4's predictions for W6
were written before we had seen any W6 score. Nothing here claims novelty for a standard identity (section 5).

## 1. What has to be explained

A model fine-tuned on an agent's trajectories predicts success more often when the task line names the action's object,
even when the history already settles that the action fails. Four facts constrain any account:

1. In A, the size does not follow the association between task and success in the training data. Across the arms with
   real task lines the order is reversed (results note, section 2.3).
2. A's randomized-goal arm, whose data carry almost no such association, keeps about 1.1 nats. It appears in the first
   seventh of training and does not shrink afterwards in nats, while the probability shift falls about twelvefold.
3. In A the effect is large for some reasons for failure and small for others, in every arm.
4. In B, where the truth is known, the settled effect appears only in arms whose training data carry an excess. There it
   falls from about 0.4 in probability, for kinds of settled failure seen a few dozen times, to zero for kinds seen more than
   500 times (post hoc). B's own randomized arm, unlike A's, keeps no effect.

## 2. The hypotheses, and what separates them

Five hypotheses. They are not exclusive; a model can combine them.

- **H1, coarsening.** The model sometimes misreads the history and falls back on a summary that keeps the task. *Signature:*
  the effect exists only where the fallback's training cases really differ by task, and its probability shift scales with
  the misreading rate.
- **H2, additive goal bias.** The model adds a fixed amount to its log-odds when the task names the object, on every item.
  *Signature:* the same effect on settled and unsettled items, on failures and successes.
- **H3, shortcut learning through the training path.** The model reads the history perfectly, but gradient descent on
  finite data leaves a task coefficient it no longer has a reason to remove. *Signature:* the effect is set by the *counts*
  of training cases, and duplicating cases moves it by a known amount (section 3).
- **H4, pretrained tendency.** The association "the task names it, so it works" comes from pretraining, and training does not
  remove it. *Signature:* present with a randomized task line; absent in a model trained from random weights.
- **H5, unfamiliar kinds (the leading hypothesis).** A version of H1 in which the model misreads a *kind* of settled failure
  until it has seen enough examples of it, and until then treats it as unsettled, so the data's task excess carries over.
  *Signature:* the effect is roughly the excess times an unfamiliarity that falls with the number of training examples of
  that kind. It needs both, so it is zero without an excess.

| Manipulation | H1 coarsening | H2 additive bias | H3 training path | H4 pretrained | H5 unfamiliar kinds |
|---|---|---|---|---|---|
| Randomize the task line | gone | gone, unless pretrained | gone | **stays** | gone |
| Train from random weights, randomized task line | gone | gone | gone | gone | gone |
| Add examples of one settled kind, balanced by task | same for every kind | no change | no change | no change | **that kind only falls** |
| More training, real task line: nats | unchanged | follows unsettled items | settles at a count-set value | unchanged or slow decline | falls |
| More training: probability shift | falls with misreading | falls | falls | falls | falls |
| Add noise to settled replies in training | **probability shift rises** | no change | nats rise to the full log odds ratio | **nats fall** | little change |
| Copy settled failures that match the task, four times | falls by up to 1.4 nats | little change | **falls by 0.7 to 1.4 nats** | little change | falls |
| Determined successes against failures | equal | equal | **add up to the log odds ratio** | equal | unrelated |

Where things stand: H1 with uniform misreading and H2 are contradicted in B, and descriptively in A; H3 fits A roughly and fails in B (section 3.2);
H4 is needed for A's randomized arm and not for B's; H5 fits B and the within-arm pattern in A but not A's arm order.

One consequence bears on designs already written: under H1 the nat-scale effect does not depend on how often the model
misreads; only the probability shift does. A design that reads "the nat effect falls with data or capacity" as support for
coarsening is reading the wrong scale.

## 3. Candidate theoretical results

### 3.1 On settled outcomes the log-odds effect is not fixed by the population optimum

The theory note's Proposition 2 says that a perfect learner gives every settled failure probability 0 under every task
line. Its log-odds are then minus infinity under both, and their difference is undefined. So the proposition fixes the
probability shift (zero) and says nothing about the effect in nats. A model that has fitted the data almost perfectly
can show any nat effect. What picks the value is the *path* of training.

This helps explain why the project's scales disagree, and why nats should not be read as a size of belief on settled items.

### 3.2 A sum rule

Take four kinds of training case, all settled by the history: success or failure, with the task naming the object or
not. Let $n_{S,1}, n_{S,0}, n_{F,1}, n_{F,0}$ be their weighted counts (S success, F failure; 1 match, 0 no match).
Suppose a model with logit linear in features of the case (or a wide network in its linear regime) is trained by
gradient descent on the logistic loss, and its features treat match and no match symmetrically. Let $G_F$ and $G_S$ be its task
effect on settled failures and successes. Then as training continues

$$
G_F + G_S \;\longrightarrow\; \Lambda = \log \frac{n_{S,1}\, n_{F,0}}{n_{S,0}\, n_{F,1}}.
$$

How the total is split depends on the model. One shared task coefficient splits it evenly, which is the additive limit:

$$
G_F = G_S = \tfrac{1}{2}\Lambda .
$$

A model with a separate logit for each kind of case splits it by counts, which is the tabular limit:

$$
G_F = \log\frac{n_{F,0}}{n_{F,1}}, \qquad G_S = \log\frac{n_{S,1}}{n_{S,0}} .
$$

*Sketch.* When every case is fitted, the loss is a sum of exponentials of minus the margins. The common margin grows without
bound, and the part of the weights that does not change the smallest margin converges to the point that balances the
remaining exponentials, so each case's margin ends with an offset equal to the log of its count, up to a term fixed by the
features (Soudry et al. 2018). Match symmetry makes that term cancel between the two match cases of the same
outcome, leaving the log count ratios. $\square$ (Sketch only; the general statement needs a proof that all four cases
are support vectors.) `scripts/research/theory_dynamics_sim.py` checks it: for counts taken from A's take verb,
$\Lambda = 9.04$ and the computed sums are 9.01 to 9.04 for every model tried, with the split changing from even to count-based.

**A's numbers, post hoc.** The sum of the observed effects on failures and successes, divided by $\Lambda$, is 0.80 in the
privileged arm, 0.95 with more exploration and 0.46 in the same-information arm; in OLMo 2 7B it is 1.10 and 1.05 (privileged and
same-information). Four of five are within 20% with no fitted parameter; the fifth is off by a factor of two. With the failures
restricted to named objects, as in T5, the ratios are 0.68, 0.72, 0.48, 0.84 and 1.12. The randomized arm breaks the
rule in both backbones (1.3 nats observed against 0.24), which H4 would have to supply. This is suggestive only: the rule
was derived after the effects were seen, and A's test items are mostly of kinds its training data lack.

**B speaks against the tabular split.** B has almost no settled successes, so only the failure half applies. The tabular limit
predicts −3.8 and −4.3 nats for carried objects in the privileged arm, which matches B (−4.4 and −5.0), but also −3.8 and −4.3 for the
soft-target arm and −2.1 and −2.7 for the same-information arm, where B shows −0.4 to 0. The additive limit is right in those two arms and wrong in the
privileged one. So neither limit holds across arms.

### 3.3 When does training remove a pretrained bias?

Let the history settle every outcome, let the task line be random, and let the model start with a task bias. Write $M$ for
the margin by which it reads the history, $\beta$ for half the task effect, and $\kappa$ for how fast the model learns from the
task relative to the history (the squared ratio of the two features' scales). Gradient flow gives

$$
\frac{d\beta}{dM} = -\kappa\,\frac{\sinh\beta}{\cosh\beta + e^{-M}},
$$

so once the margin is large, $\sinh(\beta)\,e^{\kappa M}$ is conserved. The margin grows only like the logarithm of
training time, so **the bias decays only as a power of training time**, with exponent $\kappa$, while the probability shift
falls one power faster. If reading is perfect and the task is a weak feature ($\kappa$ small), the bias is in effect
frozen.

Imperfect reading reverses this. If a fraction $\eta$ of cases is misread, the loss never vanishes and the bias decays
exponentially, at a rate proportional to $\eta(1-\eta)$. So **a better reader keeps a pretrained bias longer**, the opposite of
what coarsening predicts. This is the sharpest separation between H1 and H4.

A's randomized arm looks like the frozen case. From the first checkpoint to the end of training the effect changes
by −0.05 nats (95% interval −0.50 to 0.40) while the log of the probability shift changes by −2.5 (−3.3 to −1.7) and the
margin rises. That is the predicted pattern, but it was seen before the equation was written. W2 and T0
(`research/X-items`) have already reported that A's effect appears in the first sixth of training.

### 3.4 Two limits that do not commute

Train forever with perfect reading and the failure effect ends at the split of section 3.2. Let reading be even slightly
noisy and it ends at the full $\Lambda$, after a time that grows like $1/\eta$. So as capacity grows and misreading
vanishes, the nat effect does not go to zero: it moves from $\Lambda$ to a smaller, count-set value. Only the probability shift
vanishes. A capacity sweep that expects the nat effect to vanish would look like a failure of the theory when it
is the theory's prediction.

### 3.5 When is coarsening optimal?

If a model has limited capacity, it should read the history only where that saves loss. The saving available per case, once
verb and match are known, is the remaining uncertainty

$$
V = H(y \mid \text{verb}, \text{match}).
$$

From A's weighted counts $V$ is 0.17 nats in the privileged arm, 0.13 with more exploration and only 0.05 in the
same-information arm, because match alone nearly settles the outcome there. A capacity account would therefore have the
same-information model read the history least and show the largest effect. It shows the smallest. So the simplest version of this
route is already contradicted, and it is not a priority.

### 3.6 Observational against interventional learning

B shows where a model learns the observational conditional rather than the interventional one. On the empty history and after one
or two steps the privileged models learn all of the excess (about 100%). After three or more steps they learn under half.
Short histories recur often in the training data; most longer tester histories never do. So the model learns the selection
where it has seen the history many times and generalizes something weaker elsewhere.

That suggests a sample-size result: with more data, the excess on *uncertain* outcomes should rise towards its full
value, while the spillover onto *settled* outcomes should fall (H5). The two would move in opposite directions. Coarsening with a
shrinking error rate predicts the first but, in nats, not the second. W6's data-volume sweep (5,000, 20,000 and 80,000 trajectories) tests both.

### 3.7 Which route is most promising

First, H5's dose-response made into a result: a bound on the settled effect as the excess times the model's error on that kind of
history, with the error controlled by how many examples of the kind were seen. Section 9 of the theory note asked for exactly
such a bound. It is testable on a CPU (E1). Second, section 3.3, the frozen bias: one parameter, a sign opposite to
coarsening's, and an unexplained fact in A to account for. The sum rule (3.2) is third: elegant, but B already speaks against
half of it.

## 4. Discriminating experiments

### 4.1 Predictions for W6 and B2, made before their scores

We have read W6's design but no score. For W6's primary condition (symbolic, 20,000 trajectories), at both generators, on settled
probes whose true success probability is 0. "Shift" is the probability shift.

| Prediction | Follows from | Contradicted by |
|---|---|---|
| W6-1. Privileged arm: shift for locks larger than for retries, and for retries larger than for carried objects | H5 | equal shifts (H1), or none (H4) |
| W6-2. Same-information, replayed and random arms: no type's mean shift above 0.05 | H5, H1 | a larger shift in any of them |
| W6-3. Privileged arm: carried shift below 0.05 in absolute value, and its nat effect negative | B's regularity | a positive nat effect (H1, H2) |
| W6-4. More exploration: retry shift smaller than the privileged arm's | H5 | equal or larger |
| W6-5. From 5,000 to 80,000 trajectories: the learned share of the excess on long histories rises while lock and retry shifts fall | H5 and 3.6 | both moving together |
| W6-6. If W6's privileged arm shows no settled shift at all while it learns the excess | H4 (pretraining is needed) | H5, H1 |

W6-5 and W6-6 carry the most information. W6-1 to W6-4 also apply to B2's new seeds, where they are replications of patterns
seen in B, not fresh predictions.

### 4.2 E1, support dose crossed with excess (first choice; W6, CPU)

Vary only how many settled lock failures the training set holds, by adding episodes in which a lock is reported and then tried, with
task lines balanced so the added cases carry no task information. Doses: none added, 5 times, 25 times. Cross this with the
privileged and the replayed data (excess and none). H5 predicts the lock shift falls with the dose in the privileged arm, the retry
shift does not move, and neither appears in the replayed arm. Uniform coarsening predicts no change or a common fall. An additive bias, a
pretrained tendency and the count rule predict no change (the added cases are balanced). Uninformative generator, 2 × 3 cells,
10 seeds: 60 runs of W6's small model. The exact references must be recomputed only if the added cases alter unsettled
histories, which they need not.

### 4.3 E2, the frozen bias (B2 or W2 checkpoints, and W6)

The randomized-goal arm, from pretrained weights and from random weights, scored at each checkpoint. H4 predicts an effect
from the pretrained start only, with the conserved quantity of section 3.3 flat across checkpoints. Adding a second arm with a
small share of settled replies flipped separates H4 (the bias goes faster) from H1 (the probability shift grows).

### 4.4 E3, capacity and data (W6's own expansion)

W6 already plans more data and more capacity. Under H1 the probability shift falls and the nat effect does not. Under H3 the
nat effect falls to a count-set value and stops there. Under H5 it falls for the kinds of failure the extra data contain.
**W6 should read its D and K tests on both scales**, since its note expects the nat effect to shrink under the coarse
account.

### 4.5 E4, settled successes (W6, new probes)

The house world has no settled successful takes, so the sum rule cannot be tested there. A variant in which a look never misses
and the box is known to be unlocked makes some successes certain. W6's milestone M2 (varying the miss rate) provides it.

### 4.6 E5, count ratio (W6)

Multiply the loss weight of settled failures whose task line names the object by 1, 4 and 16. Every exact conditional is unchanged. The
tabular limit of section 3.2 predicts the settled effect falls by the log of the multiplier (1.4 and 2.8 nats); every other account predicts
little change. Given B's evidence, we expect this to fail; it is the cheapest way to settle it.

## 5. What is standard, and what might be new

**Standard.** That training on logged data gives the observational rather than the interventional conditional, and that this is
selection bias. Its form in sequence models conditioned on a demonstrator's choices: Ortega et al. (2021), "Shaking the
foundations" (arXiv:2110.10819), the auto-suggestive delusion; Rezende et al. (2020, arXiv:2002.02836). Causal
confusion in imitation: de Haan et al. (2019). World models learned from demonstrations by agents with intent: a July 2026 preprint,
"Learning Implicit Causal World Models from Multi-Agent Demonstrations" (arXiv:2607.26336), which we have seen only
in summary. Also standard, and the direct ancestors of section 3:

- Soudry et al. (2018), "The implicit bias of gradient descent on separable data" (JMLR; arXiv:1710.10345): the growing margin and
  bounded remainder used in 3.2.
- Nagarajan, Andreassen and Neyshabur (2021), "Understanding the failure modes of out-of-distribution generalization"
  (ICLR; arXiv:2010.15775). Their "statistical skew" theorem is the closest result: even when a fully predictive feature
  exists, gradient descent keeps a spurious component whose size depends on the log odds of the spurious
  agreement and fades like one over the log of time. Our additive limit and slow decay are versions of it.
- Qiu, Kuang and Goel (2024), "Complexity matters" (arXiv:2403.03375): spurious features persist after the core
  feature is learned. Puli et al. (2023, arXiv:2308.12553), Hermann et al. (2024, arXiv:2310.16228).

**What might be new**, if it survives a fresh test and a proper literature search: the dose-response law of H5 for
task-conditioned world models, if it can be proved; the point that the project's nat scale is not fixed by the
population optimum on settled items; the reversal in section 3.3, that better reading protects a pretrained bias; and
the non-commuting limits of section 3.4. Each is a short argument from known results. We searched briefly and would expect
some of it to be known.
