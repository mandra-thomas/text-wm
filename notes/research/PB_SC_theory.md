# How much of a privileged logger's distortion does a finite learner acquire? Three learner models

2026-12-15. Written after W6's results (and B's, DR3's and DR3p's) were read. It explains existing numbers first and
then predicts new ones; the predictions, frozen before any new run, are in `PB_SC_predictions/` and the test is
[PB_SC_design.md](PB_SC_design.md). It extends `theory_agent_experience.md` (branch `research/theory-agent-experience`),
whose notation it uses.

## 1. The question

A world model trained on the transcripts of a player that sees the hidden house learns what happens *when that player*
acts. With unlimited data and capacity it converges to the **logged** (observational) conditional, whose excess over the
**interventional** one is exactly computable. Small Transformers trained in W6 did not simply learn a fraction of that
excess. On histories of 0, 1 to 2 and 3 to 5 steps they learned 4.69 of 4.57 nats, 2.97 of 3.14 and 0.03 of 0.86. On
*settled* failures (takes the history already shows must fail), where the exact excess is 0, they showed a large one:
the same box retried after a failure got 0.45 with the object named and 0.06 with the other object named. The earlier
theory had no account of either fact.

## 2. Prior work, and what is left to add

**The problem is known, for world models too.** Gasse, Grasset, Gaudron and Oudeyer (2021, arXiv 2106.14421, "Causal
Reinforcement Learning using Observational and Interventional Data") study learning the transition model of a partially
observed environment when some of the data come from another agent that acts on hidden information. In their notation
the logging policy is $\pi_{prv}(a_t \mid h_t, s_t)$ and the object to learn is the model
$\hat q(o_{t+1} \mid h_t, a_t)$ that a planner will use. This is the setting of our privileged player and our world
model. They state that actions are then not independent of the hidden state given the history, that the interventional
query is not identifiable from such data alone, and that fitting by maximum likelihood as if it were "might result in a
non-causal model, and in non-optimal planning" (their section 3.2). They propose a latent-variable model with a regime
indicator that combines both kinds of data, prove asymptotic bounds on the recovered model, and test it on two toy
problems (a door bandit and the tiger problem, 512 observational samples, 10 seeds), reporting the error of the model
and the reward when planning with it. One of their baselines, "naive", pools confounded and interventional data as if
they were alike. Our mixtures of privileged and goal-free episodes are that naive pooling.

**The bias of the limit is known as well.** Ortega et al. (2021, arXiv 2110.10819) describe the same confounding in
sequence models that generate their own actions ("auto-suggestive delusions"). Douglas, Karwowski, Bae, Draguns and
Krakovna (2024, arXiv 2402.05829, "Limitations of Agents Simulated by Predictive Models") build on it. Their trader
example is the uninformed planner's error: trained on an expert who sees the hidden state, the model predicts that any
trade it makes itself will profit. They state that such limitations "cannot be resolved by training a larger model on
more examples of the same data", because a perfect predictor has them too. They add a second failure, in which the
model's own guess about *which policy* is acting is the confounder. In a padlock game, with a small Transformer, they
report that their delusion measure fell from 1.39 to 0.18 after fine-tuning on the model's own play.

**So the following are not findings of this programme, but consequences of a known identity:** that a world model
trained on a privileged logger is wrong for a planner without the privilege; the direction of the error; its reversal
when the logger is anti-informed; its absence when choices are not coupled to the hidden state; and that more of the
same data does not remove it from a perfect learner (Proposition 4(ii) below).

**A correction to the earlier note.** Section 2 of `theory_agent_experience.md` (branch
`research/theory-agent-experience`) says of the works it names that they do not address "the **predictor** (world model)
trained on such logs and then used by a different planner". It does not cite Gasse et al., who address exactly that. Its
point (i) and any statement that the problem was open for world models should be read with this correction. That branch
is not edited from here.

**What is left to add is quantitative.** In a world where the logged and the interventional conditionals are both known
exactly: how much of the known gap a finite neural learner acquires, at which histories, and how that depends on the
number of episodes, the number of steps, the network and the mix of data; and what the learner does where the history
already *settles* the outcome, so that the identity gives a gap of zero and any error is the learner's own. Neither
paper reports these: Gasse et al. vary the amount of interventional data with tabular latent models, and Douglas et al.
report one model size and one data set for the hidden-state failure. Both were read for this note in full text (Gasse
et al. without its appendix). No systematic search for other work was made, so "not reported in these two papers" is
all that is claimed.

## 3. One idea: the learner does not resolve which box an event was about

A *coarse state* is a function of the task line, the history and the queried action. Three nested ones are used, for a
query "take object o from box b":

- **C0, the goal relation:** does the task line name the queried object, the other object, or none?
- **C1, box-blind:** C0 plus the collection of past events with their box numbers erased (how many looks showed
  nothing, how many takes of this object failed, how many locks were reported, and so on).
- **C2, box-aware:** C1 plus, for each event, whether it concerned the queried box or another one.

C2 settles every failure the full history settles except a few found by elimination, and its conditionals differ from
the full history's by under 0.013 on every average used here. C1 does not: it cannot say *which* take failed.

Write $Z_\pi(h,a \mid g)$ for the probability that player $\pi$, shown line $g$, reaches history $h$ and then chooses
the query $a$, and $S_\pi(h,a\mid g)$ for the same with the take succeeding. For a coarse state $\varphi$,

$$
P_\pi(\text{success} \mid \varphi) = \frac{\sum_{h \in \varphi} S_\pi(h,a \mid g)}{\sum_{h \in \varphi} Z_\pi(h,a \mid g)} .
$$

These sums are computed exactly, by enumerating every ordered history of up to five events (75,012 box-aware classes,
seven players; `wf/research/pb_sc/coarse.py`). They agree with the frozen world module to rounding and with simulation.

## 4. Propositions

**Classical facts used.** (K1) The best predictor under log loss among functions of $\varphi$ is
$P_\pi(\cdot\mid\varphi)$: this is the KL projection. (K2) The logged conditional minus the interventional one is a
confounding covariance. (K3) A mixture of whole episodes teaches the source-posterior mixture of the sources'
conditionals (Proposition D of the earlier note). It holds unchanged at any coarse state, because $Z$ and $S$ of a
mixture are the mixtures of $Z$ and $S$. None of these is new, and (K2) was stated for exactly this setting by
Gasse et al. (2021). Propositions 1 to 5 are elementary consequences; part (ii) of Proposition 4 restates a point
Douglas et al. (2024) make in general. What is added here is the application and the exact numbers.

**Proposition 1 (no common fraction).** Let $f_\varphi = P_\pi(\cdot\mid\varphi)$ and let $\Delta f(h)$ be the
prediction under the line naming the object minus that under the other line. (i) If $\varphi$'s class at $h$ contains no
other history that the player logs, then $\Delta f_\varphi(h) = \Delta P_\pi(h)$: the distortion is learned in full.
(ii) If $h$ is settled, $\Delta P_\pi(h) = 0$, while $\Delta f_\varphi(h)$ is non-zero whenever the class's success
rates differ between the lines. So if both kinds of history occur, no single fraction $c$ gives $\Delta f_\varphi = c\,
\Delta P_\pi$.
*Proof.* (i) The sums have one term. (ii) Settled histories have $S=0$ under either line, so the exact contrast is 0; the
class rates are by assumption different. A common $c$ would have to be 1 at (i) and would give 0 at (ii). $\square$

For C1 the empty history is case (i): its class is a single history. That is why learning is complete at length 0.

**Proposition 2 (twin identity).** Let $h$ contain one failed take of $o$, from box $b$, and let $h'$ be the same
history with that take moved to another box $b'$. A box-blind learner gives "take $o$ from $b$" the same probability
after $h$ and after $h'$, under each task line. Hence its settled shift equals its open twin's goal effect exactly.
*Proof.* $h$ and $h'$ have the same C1 class. $\square$
W6 found 95% for this ratio, after the fact.

**Proposition 3 (a same-information player can produce an excess, but not a retry shift).** If a player's choices depend
on the observed history and not on the house, $P_\pi(\cdot\mid h)$ is interventional at every full history, but
$P_\pi(\cdot\mid\varphi)$ need not be: it is a $Z_\pi$-weighted average over the class, and the weights depend on the
line. *Proof.* $S_\pi(h) = Z_\pi(h)\,T(h)$, with $T$ the interventional value, so the ratio is a weighted mean of $T$ over
the class with weights $Z_\pi(h \mid g)$. $\square$
W6's same-information models had an unexplained excess. The exact C1 values show why: that player takes its object from
the box where it was *seen*, so a box-blind learner credits the line (0.275 against 0.086 on open probes of length 1 to
2). On retries the same calculation gives 0.055 against 0.055: no shift, as observed (0.049 against 0.051).

**Proposition 4 (what more resources do).** Let the learner be a convex combination, at each history, of C0, C1 and C2
conditionals of the player's data. As the weight on C2 goes to 1, (i) the settled shift goes to 0, and (ii) the effect
on open histories goes to the logged conditional's, not to zero. *Proof.* C2 resolves the settled failures considered
(retry, reported locked, carried), where $S=0$; on the rest continuity gives the C2 conditional, which here equals the
logged one to within 0.013. $\square$
So resources that buy resolution remove the error on settled outcomes and *keep* the error on open ones. The open error
is a bias of the target, not of estimation.

**Proposition 5 (planning: what a box-blind learner does).** In the two-step, one-take planning problem, if the take
predictions depend on C1 only, then at every history all six boxes have the same predicted success. The planner therefore compares one number at the root with the
outcome-weighted average of one number per look result, and after a look it picks a box by its tie-break, not by what the
look showed. *Proof.* Moving the queried box changes only the relation of events to the query, which C1 drops. $\square$
So the planning harm of a coarse learner has two parts: unresolved boxes (present for replayed data too) and the goal
tilt at the root against that after a look. The privileged-minus-replayed regret isolates the second.

## 5. Three learner models

Each maps a training condition (player mixture, episodes $N$, steps, network) to a prediction at every history. Each
has at most one number, fixed on W6's existing scores and not changed afterwards.

**A. Finite data.** Shrinkage down the chain, with expected counts $n_k = \tfrac{N}{3} Z(\varphi_k)$ of logged takes of
the same query in the class:

$$
f_k = \frac{n_k\,P(\varphi_k) + \kappa f_{k-1}}{n_k + \kappa}, \qquad k = 0,1,2,
$$

starting from $f_{-1}$, the interventional prediction the starting model already has. The resolution is local: a class
that is rarely logged falls back on the coarser one. Number: the prior strength $\kappa$. Steps and network size do not
enter.

**B. Restricted state.** $f = P(\cdot\mid C1)$, always. No number. Episodes and steps do not enter. Networks at or below
the reference size are C1 learners and the large one is a C2 learner; this map is a guess, not derived.

**C. Optimisation time.** The steps from C0 to C1 and from C1 to C2 are acquired at a rate proportional to the loss each
removes on the training distribution:

$$
f = P(C0) + w_1\,[P(C1) - P(C0)] + w_2\,[P(C2) - P(C1)], \qquad w_k = 1 - e^{-U G_k/\tau},
$$

where $G_k$ is the exact expected reduction in loss per supervised token and $U$ the number of steps weighted by the
learning rate (warm-up and cosine included, peak 1). The resolution is global: all histories sharpen together. Number:
the time constant $\tau$. Episodes and network size do not enter.

**What is conjecture.** The propositions are proved. That a Transformer behaves like A, B or C is conjecture in every
case: the chain itself, one $\kappa$ for all classes, the exponential law with one $\tau$, and B's size map.

## 6. What the models say about W6, after the fact

Fitted on mean probabilities in 17 existing LR1 conditions (five players, three data volumes, four checkpoints), six
history groups, two lines. The fit is not evidence: these data suggested C1.

| Model | Number | Mean absolute error |
|---|---|---|
| A, finite data | prior strength 0.089 | 0.047 |
| B, box-blind, nothing fitted | none | 0.044 |
| C, optimisation time | time constant 8.9 | 0.033 |
| exact learner | none | 0.117 |
| one shrinkage fraction (best is 0.99) | 0.99 | 0.117 |
| zero (interventional) | none | 0.149 |

**Already wrong in W6, so known before the new runs.**
- At a fixed number of steps the settled shift *rises* with the number of episodes (0.21, 0.35, 0.40 for 5,000, 20,000
  and 80,000). Model A predicts a fall; B and C predict no change.
- None of the three contains overfitting. At 5,000 episodes and 51 passes W6's models predict held-out episodes badly,
  and their excess overshoots.
- All three put the open effect at 3 to 5 steps too high (W6: +0.15; A +0.37, B +0.30, C +0.25).
- None predicts the small-network result (a settled shift slightly larger than the reference's).

## 7. Where the models disagree

| | More episodes, same steps | More steps, same episodes | Larger network | More privileged share |
|---|---|---|---|---|
| A | settled shift falls | no change | no change | rises, following counts |
| B | no change | no change | falls to 0 (large one) | rises, following the C1 source posterior |
| C | no change | settled shift falls | no change | rises, damped |

On open histories all three move toward the logged conditional or stay near it; none moves toward the interventional
one, except by changing *which data* are logged. This is the distinction the new runs test: estimation resources against
composition.
