# Hypotheses program: why does a trained world model let the task line move its predictions?

**Status.** 2026-12-11, exploratory. Written after the results in `theory_validation_results.md`. The candidate results in
section 3 were derived after A's numbers were read, so A does not test them. Section 4's predictions for W6
were written before we had seen any W6 score (tag `research-W7-W6-predictions-2026-12-11`). Revised the same day after an independent
review (`review_theory_validation_results_2026-12-11.md`), which changed sections 1 to 5 substantially. Nothing here claims novelty for a standard identity (section 5).

## 1. What has to be explained

A model fine-tuned on an agent's trajectories predicts success more often when the task line names the action's object,
even when the history already settles that the action fails. Four facts constrain any account:

1. In A, the size does not follow the association between task and success in the training data (results note, section 2).
2. A's randomized-goal arm, whose data carry almost no such association, shows about 1.1 nats. The untrained backbone shows 0.1. So
   this effect is *acquired* in training, within the first seventh of the steps, and is not lost afterwards. B's randomized arm
   shows none.
3. In both studies the effect differs sharply between kinds of settled failure. We do not know why; how often a kind appears
   in training is not shown to be the reason (results note, section 4.1).
4. In B, soft targets that remove the excess remove the settled effect, even in runs that read the history badly.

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
- **H4, pretrained tendency.** The association "the task names it, so it works" is latent in the pretrained model and appears once the
  model learns the format. *Signature:* present with a randomized task line; absent in a model trained from random weights.
- **H5, kind-specific misreading.** A version of H1 in which some kinds of settled failure are misread far more than others, for
  reasons not known. *Signature:* for a misread kind, the model treats the item as if the settling event had not happened.

Every entry below is the predicted change in the settled effect **in nats**. The probability shift is left out because any
model that fits its data better shows a smaller one, so it separates nothing here.

| Manipulation | H1 coarsening | H2 additive bias | H3 training path | H4 pretrained | H5 kind-specific |
|---|---|---|---|---|---|
| Randomize the task line | gone | gone | gone | **stays** | gone |
| Train from random weights, real task line | stays | stays | stays | **gone** | stays |
| Settled failures added mainly under one task line | falls somewhat, for the line that gets more | no change | **moves by the log of the imbalance** | no change | as H1 |
| Compare with the same item, settling event removed | **same ratio of probabilities** | **same ratio of odds** | unrelated | unrelated | same ratio of probabilities, misread kinds only |

**Evidence for and against.** H1 with uniform misreading: contradicted in A's same-information arm (T1), and wrong about kinds in both
studies. H2: wrong in B about how the excess varies with the history. H3: fits A roughly if one takes the sum rule below at
face value, but its count version fails in B. H4: the randomized arms disagree (A has the effect, B does not), and A's backbone
does not predict which kinds show it. H5: describes the pattern but does not explain it, and by itself predicts nothing for A's
randomized arm. No hypothesis is favoured.

One consequence for existing designs: under H1 the nat effect does not depend on how often the model misreads. A design that takes "the
nat effect falls with data or capacity" as support for coarsening is using the wrong scale.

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
Suppose a model whose logit is linear in features is trained by gradient flow on the logistic loss, every case of a kind has the same
features, and those features treat match and no match symmetrically. Let $G_F$ and $G_S$ be its task
effect on settled failures and successes. Then as training continues

$$
G_F + G_S \;\longrightarrow\; \Lambda = \log \frac{n_{S,1}\, n_{F,0}}{n_{S,0}\, n_{F,1}}.
$$

How the total is split depends on the model. A single task coefficient, with no interaction at all, splits it evenly (the *additive limit*):

$$
G_F = G_S = \tfrac{1}{2}\Lambda .
$$

Any interaction between the task and the outcome features, however small, eventually splits it by counts (the *tabular limit*):

$$
G_F = \log\frac{n_{F,0}}{n_{F,1}}, \qquad G_S = \log\frac{n_{S,1}}{n_{S,0}} .
$$

*Sketch.* When every case is fitted, the loss is a sum of exponentials of minus the margins. The common margin grows without
bound, and the rest of the weights converge to the point that balances the exponentials, so each kind's margin ends offset
by the log of its count, up to a term fixed by the features (Soudry et al. 2018). Match symmetry makes that term cancel,
leaving the log count ratios. $\square$ The simulation (`scripts/research/theory_dynamics_sim.py`) agrees.

**Two limits on this.** It is a statement about very large margins. At margins like A's (about 8 nats) and slow task learning, the
review's simulation reaches only 3 to 23% of the sum. And it fails for wide networks in the linear regime, which an earlier draft claimed it
covered: when each history has its own features, the effect keeps growing with the margin instead of settling (this is the *geometric* skew of Nagarajan et al. 2021).

**A's numbers, post hoc.** The observed effects on failures and successes, added and divided by $\Lambda$, using the failures the
pre-registration chose as the comparison for successes (those whose object is named): 0.68 privileged, 0.72 more exploration, 0.48
same-information; in OLMo 2 7B, 0.84 and 1.12. With all failures: 0.80, 0.95, 0.46, 1.10, 1.05. The randomized arm is far off in both
backbones. Given the limits above, the agreement may be luck.

**B speaks against the tabular split.** B has almost no settled successes, so only the failure half applies. The tabular limit
predicts −3.8 and −4.3 nats for carried objects in the privileged arm, which matches B (−4.4 and −5.0), but also −3.8 and −4.3 for the
soft-target arm and −2.1 and −2.7 for the same-information arm, where B shows −0.4 to 0. The additive limit is right in those two arms and wrong in the
privileged one. So neither version holds across arms.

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
what one might expect. The gain from imperfect reading only appears after training time of order $1/\eta$.

**It does not explain A's randomized arm.** An earlier draft said it did. But the equation lets a bias only shrink, and A's grew tenfold
from the untrained backbone's. It also needs the task to be a slow feature, while the sum rule needs it to be a fast one, so
the two cannot both describe A. And A used AdamW, which largely cancels the difference in feature speed that $\kappa$ measures. The
equation remains a correct statement about gradient flow, close to known results on gradient starvation (section 5).

### 3.4 Two limits that do not commute

Train forever with perfect reading and the failure effect ends at the split of section 3.2. Let reading be even slightly
noisy and it ends at the full $\Lambda$, after a time that grows like $1/\eta$. So as capacity grows and misreading
vanishes, the nat effect does not go to zero: it moves from $\Lambda$ to a count-set value, which can be smaller or, when one half is negative, larger in absolute size. Only the probability shift
vanishes. A capacity sweep that expects the nat effect to vanish would look like a failure of the theory when it
is the theory's prediction.

### 3.5 When is coarsening optimal?

If a model has limited capacity, it should read the history only where that saves loss. The saving available per case, once
verb and match are known, is the remaining uncertainty

$$
V = H(y \mid \text{verb}, \text{match}).
$$

In A, match nearly settles the outcome on its own, most of all in the same-information arm, so $V$ is smallest there. A capacity account
would then have that model read least and show the largest effect; it shows the smallest. We have not computed this with committed
code, so it is an indication only. The route is not a priority.

### 3.6 Observational against interventional learning

B shows where a model learns the observational conditional rather than the interventional one. On the empty history the privileged
models learn all of the excess; after one or two steps about 80%, and after three or more about 60% (ratios of means). Short
histories recur often in the training data; most longer tester histories never do.

That suggests a sample-size result: with more data, the excess on *uncertain* outcomes should rise towards its full
value, while the settled effect in nats, under H1, should not change. W6's data-volume sweep varies the number of distinct
trajectories at a fixed number of training steps, so it tests the first with distinct examples, not exposures.

### 3.7 Which route is most promising

The best candidate for a real theorem is a bound: the settled effect is at most the model's probability of misreading that kind of
history times the effect it would show if it had misread it. Section 9 of the theory note asked for a bound of this kind. It
needs the misreading probability to be measured independently of the task line, which E1 below provides. The sum rule and the bias
equation are correct in their narrow settings but are close to known results and do not describe our data.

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

**Addendum, 2026-12-11, after review and before any W6 score was seen.** The table above is kept as tagged. How it will be read:

- **Scoring.** Each prediction is read per generator from seed means with 95% *t* intervals. W6-1 holds if both paired differences
  (locks minus retries, retries minus carried) have intervals above zero. W6-2 and the shift part of W6-3 hold if the interval
  lies inside 0.05 of zero. The nat part of W6-3 holds if the interval is below zero. Anything else is "not determined" unless the interval
  lies on the opposite side.
- **Where.** W6-4 and W6-5 need W6's conditional expansion, which runs at the uninformative generator only.
- **Withdrawn as discriminating.** W6-5, because every hypothesis predicts that the probability shift falls with more data; W6-6, because W6
  also differs from B in size, encoding and training method, so its result cannot be put down to pretraining.
- **W6-1 is weak evidence.** Any account in which better-read kinds have lower success probability gives the same order.

For B2's new seeds, W6-1 to W6-4 are replications of patterns seen in B, not fresh predictions.

### 4.2 E1, settled twins (first choice; no training)

Take B's reported-lock probes and remove the lock report, giving pairs that differ only in the settling event. Score both under both task
lines, in W6's models (CPU) and, if adapters are restored, B's. Coarsening says the settled item's success probability is a fixed fraction of its twin's, so
the *ratio of probabilities* between task lines matches. The additive bias says the *ratio of odds* matches. These differ widely when
the twin's probability is high, as for aligned takes by a privileged player. The fraction itself estimates the misreading rate, which the bound in section 3.7 needs. B has only 15 to 28 lock
probes per run, so new ones are needed. The twin's exact probability must be computed, since removing the report changes it.

### 4.3 E2, imbalanced settled failures (W6, CPU)

Add the same number of settled lock failures to the privileged data in two ways: nine in ten under the task line that names the object, or
nine in ten under the line that names the other. The training-path account says the two arms' lock effects differ by about 4.4 nats (twice
the log of nine). An additive bias or a pretrained tendency predicts no difference; coarsening predicts a small one. B's carried objects,
naturally imbalanced about 40 to 1, suggest this account will fail. Uninformative generator, 2 arms, 10 seeds.

### 4.4 E3, where the randomized arm's effect comes from (W2)

W2 already plans arms with no task line and with symbolic task lines, which is the right test of H4 against a lexical match. We add one
request: score the kinds of failure separately, since they differ several-fold.

### 4.5 E4, settled successes (W6 or B, new probes)

The sum rule needs settled successes. B's probe file has 26, and a take from a box that was seen to hold the object and
checked unlocked is one, so no new world is needed, only more probes.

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
  exists, gradient descent keeps a spurious component whose size, *relative to the true one*, depends on the log odds of the
  spurious agreement and shrinks like one over the log of time. Our additive limit is a version of it; their geometric skew is why 3.2 fails for wide networks.
- Pezeshki et al. (2021), "Gradient starvation" (arXiv:2011.09468), and Salman et al. (2022), on biases that survive fine-tuning
  (arXiv:2207.02842): the closest results to section 3.3.
- Byrd and Lipton (2019): the effect of importance weights fades in separable training. Log-count margin offsets, as in 3.2, are
  standard in work on class imbalance.
- Qiu, Kuang and Goel (2024), "Complexity matters" (arXiv:2403.03375): spurious features persist after the core
  feature is learned. Puli et al. (2023, arXiv:2308.12553), Hermann et al. (2024, arXiv:2310.16228).

Three of these (Pezeshki, Salman, Byrd and Lipton) were suggested by the reviewer and have not been re-read here.

**What might be new**, if it survives a fresh test and a proper literature search: that on settled items the nat scale is
not fixed by the population optimum, so nats and probabilities can disagree without contradiction; and the settled-twin test, which
measures a model's misreading rate separately from its use of the task. Both are short. We searched briefly and expect
some of it to be known.
