# Iterated learning from agent experience: exact dynamics in a small house-like world (W9, exploratory)

**In short.** A predictor is trained on an agent's experience, an agent then acts on the predictor, and the new
experience trains the next predictor. In small worlds where everything can be computed exactly, the loop behaves in four
ways:
- it corrects errors when the agent has no hidden information and keeps exploring;
- it locks in pessimistic errors when it does not explore;
- it preserves a privileged agent's bias for ever;
- it oscillates when the predictor lumps together situations that the agent tells apart.

A bias can grow from round to round when the experience mixes, step by step, choices of a privileged agent with choices
of an agent that uses the predictor. Then a pessimistic bias makes the predictor-using agent act less, which leaves the
privileged agent's choices more influential, and the bias feeds itself. In the house world this happens as predicted
once a confound in the first round is removed. The informed version alternates, also as predicted.

**Status (2026-12-14).** Exploratory, CPU only. Version history:
- **2026-12-13.** Sections 0 to 3 and a list of remaining work (now section 7): a reduced world, reviewed once.
- **2026-12-14.** Added section 5 (a collector mixing privileged and predictor-driven choices; finite samples) and
  section 6 (W9's exact house loop). Reviewed once more; the review and the responses are in
  `review_theory_agent_experience_2026-12-14.md`.

**Code:**
- `wf/research/theory_ae/iterated.py`: the reduced loop;
- `wf/research/theory_ae/scenarios.py`: the scenarios, output `theory_ae_scenarios.json`, about 1 s;
- `wf/research/theory_ae/house_loop.py`: the house loop. It uses W9's `wf/research/iterated/`, copied unchanged from
  `origin/research/W9-iterated` at 69f5fc7.

**Tests:** `tests/research/test_theory_ae.py`.

**Predictions written before reading.** Before the house loop was implemented or run, its qualitative predictions were
committed in `theory_ae_preregistration_2026-12-14.md` (addendum, local commit 9737438). Section 6 compares them. No
result here was compared with any training study.

## 0. Summary in plain words

The loop is: train a predictor on experience, let an agent plan with it, collect the agent's experience, retrain. With
exact (infinite-data) retraining in a small world, four things happen, each under a stated condition:

1. **Correction.** If the collecting agent has no hidden information and still sometimes tries the action, every
   prediction error is corrected. When old data are retained, a pessimistic error below the decision threshold is
   corrected more slowly, because a pessimistic predictor makes the agent stop trying and the error decays only through
   exploration until it crosses the threshold; an optimistic predictor makes the agent try the action and see the
   outcome. Without retention both are corrected in one generation.
2. **Lock-in.** If the agent never explores, a pessimistic error below the decision threshold is never corrected: every
   such value is a fixed point. A pretrained prior that pulls toward a middling value can create the same lock-in **even
   with exploration**, making the loop bistable: the starting error decides whether the agent ends up taking or
   avoiding a profitable action.
3. **Preservation.** If the collecting agent is privileged (its choices are coupled to the outcome), the loop converges
   to the logged conditional, which carries the coupling in full. More generations neither remove nor grow it.
4. **Oscillation.** If the learner pools situations that the agent tells apart, which situations get tried depends on
   the current prediction, and the pooled prediction can cycle (period 2 or 3 here) rather than settle.

While each situation's logged success is fixed, every iterate stays inside the range spanned by the starting value, the
logged successes and the prior centre. This is proved below, for any pooling and any take rates. For a fine learner it
means that no **amplification** occurs beyond the one-round logged bias. A pooled learner can still be far from a given
cell's own success probability.

**Amplification does occur (section 5) when the collector's coupling depends on the predictor.** This is the case when
a privileged component and a predictor-driven same-information component share the decisions, as in W9's policy rule.
The more often the same-information part takes, the more the coupling is diluted. The rule is the same for both
directions: the bias grows exactly when the deploying agent's takes become rarer.
- **Pessimistic bias (from an anti-informed component)** reduces takes, so it feeds itself, up to the undiluted coupling
  of the privileged component.
- **Optimistic bias (from an informed component)** increases takes, so it limits itself. It settles, or it alternates
  when the rule is sharp.

With finite samples, a bistable loop whose exact iteration settles in the less biased of its two stable points can be
carried by sampling noise into the more biased one. At 1,000 episodes per round, 92% of runs sit there after 300 rounds,
and escapes back are rare. At 5,000 episodes per round this almost never happens (1.5%). At 200 episodes or fewer the
noise moves runs back and forth across the boundary many times (S9).

**In the house (section 6)** the predicted alternation under an informed component appears. The pre-registered
predictions about the first round failed: the change of policy rule between round 0 and round 1 dominates there.

## 1. The loop as a dynamical system

**World.** Finitely many decision situations ("cells") $i$, visited with weights $w_i$ (summing to 1). In cell $i$ the
goal action succeeds with interventional probability $q_i$; the alternative is worth $c$. The learner maps each cell to
a class $k(i)$ and holds one predicted success probability $p_k$ per class (a fine learner has one class per cell; a
coarse learner pools cells).

**Agent.** In cell $i$ the agent reads its prediction and, optionally, a same-information cue $\sigma_i$ (in log-odds)
that the learner does not resolve. It takes the goal action with probability

$$
a_i(p) = \varepsilon + (1 - \varepsilon)\,\mathbf 1\{\operatorname{sigmoid}(\operatorname{logit} p_{k(i)} + \sigma_i) > c\},
$$

where $\varepsilon$ is the exploration probability. A **privileged** collector additionally tilts its takes inside the
cell by the log odds ratio $\beta$, so the logged success in cell $i$ is
$s_i = \operatorname{sigmoid}(\operatorname{logit} q_i + \beta)$ (Proposition B of `theory_agent_experience.md`); a
same-information collector has $\beta = 0$ and $s_i = q_i$.

**Retraining.** Each generation collects $N$ episodes, keeps old data with effective weight $R$ (replay), and fits a
prior of pseudo-count $A$ centred at $p_0$. The exact maximum-likelihood update for class $k$ is

$$
p_k' = \frac{N \sum_{i \in k} w_i\, a_i(p)\, s_i + R\, p_k + A\, p_0}{N \sum_{i \in k} w_i\, a_i(p) + R + A}.
$$

When the denominator is 0 (no data, no retention, no prior), the class is left unchanged. The map is piecewise smooth:
it is smooth inside each **decision region** (fixed set of cells taken) and jumps where a cell's score crosses $c$.

**What changes across generations, separated.** The four quantities the task asks to distinguish map onto the model
as follows: *visited states* are the cell weights $w_i$, held fixed here (the agent's choice affects only whether the
goal action is taken, not which cells are reached; a multi-step version would let it); *action selection* is
$a_i(p)$; *available information* is the cue $\sigma_i$ and the coupling $\beta$; *outcome frequencies* in the data are
$\sum_i w_i a_i s_i / \sum_i w_i a_i$ per class.

## 2. Results that can be derived

**Fine learner, single cell.** Inside a decision region the map is affine,
$p' = (N a\, s + R\, p + A\, p_0)/(N a + R + A)$, with slope

$$
r = \frac{R}{N a + R + A}.
$$

Its fixed point is $p^* = (N a\, s + A\, p_0)/(N a + A)$, which is the logged success $s$ when $A = 0$. The fixed
point is consistent (an actual fixed point of the full map) only if it lies in the region that produced it: above $c$
for $a = 1$, at or below $c$ for $a = \varepsilon$.

*Correction, and its asymmetry.* Take $A = 0$ and $\beta = 0$. The fixed point is $q$ in either region. The contraction
factor is $R/(N + R)$ above $c$ and $R/(N\varepsilon + R)$ below it. With $N = 1000$, $R = 900$ and
$\varepsilon = 0.05$ these are 0.474 and 0.947. From 0.9 the loop converges in 36 generations. From 0.3 it takes 55,
of which about 20 are spent below the threshold at the slow rate; after that the fast rate applies. The convergence
tolerance is successive iterates within 1e-12. With $R = 0$ both starts are corrected in one or two generations, so the
asymmetry needs retention.

*Lock-in without exploration.* With $\varepsilon = 0$ every $p \le c$ is a fixed point with slope 1, so it is
neutrally stable. The error is preserved for ever, with regret $q - c$ per visit: 10 points in scenario S1, where
$q = 0.6$ and $c = 0.5$.

*Bistability from a prior.* With $A > 0$ there are two candidate fixed points, a low one and a high one:

$$
p_{\text{lo}} = \frac{N\varepsilon q + A p_0}{N\varepsilon + A}, \qquad p_{\text{hi}} = \frac{N q + A p_0}{N + A}.
$$

Both are stable whenever $p_{\text{lo}} \le c < p_{\text{hi}}$. With $q = 0.6$, $c = 0.55$, $p_0 = 0.5$,
$\varepsilon = 0.01$, $N = 1000$ and $A = 100$, they are 0.509 and 0.591. Started at 0.3, the loop locks in with
regret 5 points. Started at 0.9, it ends at 0.591 and takes correctly (scenarios S4 and S5; test
`test_prior_makes_loop_bistable`). In words: the low point exists when the prior's pull outweighs the explored data,
and the high point exists when the full data outweigh the prior. The two conditions are displayed below. If only the
first holds, the loop locks in from every start; if only the second holds, it corrects from every start.

*Preservation under a privileged collector.* With $\beta \ne 0$ the fixed point is
$s = \operatorname{sigmoid}(\operatorname{logit} q + \beta)$, so the learned bias equals the one-round logged bias.
With $\beta = \ln 8$ and $q = 0.3$ the fixed point is 0.774, and a same-information user of that predictor takes where
it should not (regret 20 points per visit). With $\beta = -\ln 8$ and $q = 0.6$ it is 0.158, and the user never takes
(10 points). The anti-informed case combines preservation with lock-in: the collector itself stops taking, so
convergence runs at the slow rate 0.947.

The two conditions for bistability (corrected after review finding 12) are

$$
A\,(c - p_0) \ge N\varepsilon\,(q - c) \qquad \text{and} \qquad N\,(q - c) > A\,(c - p_0).
$$

The first needs a prior centre below the threshold and rare exploration. At $A = 10$ in scenario S4 the first holds
with equality, so the run ends exactly on the threshold and depends on floating-point rounding; that scenario was moved
to $A = 12$.

**No amplification with fixed logged successes.** Each update is a convex combination of $p_k$, the logged
successes $s_i$ of the cells taken, and $p_0$. Hence $p_k'$ lies in the interval spanned by $p_k$, the $s_i$ and $p_0$,
and by induction every iterate lies in the interval spanned by the initial value, the logged successes and the prior
centre. The argument uses neither a fine learner nor fixed take rates; it uses only that each cell's logged success
$s_i$ does not depend on the predictor. Take rates that depend on the predictor only re-weight points that are already
inside the range, so they cannot move an iterate outside it.

For a **fine learner** (one cell per class), the error relative to that cell's $q$ can therefore never exceed the largest
of three quantities: the initial error, the logged bias and the prior's offset. For a **pooled class** there is no
single $q$. The iterate stays in the range of the pooled cells' logged successes, but its error against any one cell can
be larger than that cell's logged bias: in S3 the pooled value is 0.867 for a cell with $q = 0.2$ and no bias. Leaving
the range requires logged successes that move with the predictor. That needs a collector whose coupling depends on the
predictor (section 5).

**Coarse learner: composition and cycles.** Two cells with $q = (0.9, 0.2)$, equal weights, pooled into one class, cue
$\sigma = (+\sigma_0, -\sigma_0)$, $c = 0.5$, $\varepsilon = 0.05$, no replay. The poor cell is taken exactly when
$p > p_\sigma = \operatorname{sigmoid}(\operatorname{logit} c + \sigma_0)$. If both cells are taken, the update gives
the visit mean 0.55; if only the good one, the take-weighted mean
$(0.5 \cdot 0.9 + 0.025 \cdot 0.2)/0.525 = 0.867$. Therefore:

There are three cases.
- **Switching point below 0.55** (cue strength 0). The fixed point is 0.55, the agent takes in both cells, and the
  regret is 15 points, because it takes the poor cell.
- **Switching point above 0.867** (cue strength 3, where it is 0.953). The fixed point is 0.867, the agent takes only
  the good cell, and the regret is 0, apart from exploration.
- **Switching point between 0.55 and 0.867** (cue strength 1, where it is 0.731). There is **no fixed point**. The
  iterates alternate between 0.867 and 0.55 (period 2), and the agent alternates between correct behaviour and taking
  the poor cell, with regret alternating between 0 and 15 points. With replay the cycle persists around the switching
  point with a smaller amplitude: period 2 at a replay weight of 500, period 3 at 2000 (scenario S3r).

The fixed point at 0.867 is "biased" against the visit-weighted target 0.55 but correct for the agent's own takes,
which is Proposition A of the theory note in miniature: a predictor fitted to the data of the policy that will use it
is right for that policy and wrong for any other.

## 3. Relation to existing theory

This is performative prediction (Perdomo, Zrnic, Mendler-Dünner and Hardt 2020, ICML): the data distribution depends on
the deployed predictor, and repeated retraining is their repeated risk minimisation. Their convergence result for
repeated risk minimisation needs the distribution map to be sensitive enough to move, but not more sensitive than the
loss's strong convexity relative to its smoothness allows. The threshold agent of section 1 has an infinitely sensitive
(discontinuous) map. The soft rule of section 5 is Lipschitz, but with a small temperature its sensitivity is large.
Both lie outside that regime, which is consistent with the cycles found here. Lock-in of a pessimistic estimate under greedy action is the "incomplete learning" of myopic policies, known in economics
and bandits since Rothschild (1974, *Journal of Economic Theory*, "A two-armed bandit theory of market pricing") and
McLennan (1984, *Journal of Economic Dynamics and Control*, "Price dispersion and incomplete learning in the long run").
In dynamic pricing it appears in Harrison, Keskin and Zeevi (2012, *Management Science*, "Bayesian dynamic pricing
policies: learning and earning under a binary prior distribution"). These three were verified by web search on
2026-12-14.

Section 5's amplification is a different mechanism. It is not incomplete learning of a fixed quantity: the quantity
being learned (the logged conditional) itself moves with the policy. That is performative prediction with a sign-dependent distribution map.

Self-reinforcing data collection is studied as "degenerate feedback loops" in recommender systems by Jiang, Chiappa,
Lattimore, György and Kohli (2019, AIES, verified on 2026-12-14). There a user's interest drifts to an extreme under
repeated recommendation, even with some random exploration. Section 5's positive-feedback branch is of the same family.
What section 5 adds, as far as this note can tell (no systematic search), is the sign rule for a *mixed* collector:
- the direction of the privileged component's coupling decides whether the loop feeds itself or limits itself;
- the mechanism is dilution of the coupling (the theory note's Proposition E), not drift in the environment.

The fixed-point facts in section 5 are standard one-dimensional dynamics (results 2 and 3: a decreasing map has one
fixed point, with a 2-cycle when it is unstable; an increasing map has monotone orbits). Runaway feedback when data are collected where the model points is
discussed by Ensign et al. (2018, FAT*) for predictive policing. Training on a model's own generated outputs
(Shumailov et al. 2024, *Nature*, "model collapse") is a different loop: there the observations come from the model,
here from the real environment. What is specific here is the privileged-collector case: the bias the loop preserves is
the selection bias of section 1.3 of the theory note, not an estimation error, so no amount of on-policy retraining by
the same collector removes it; only a change of collector (same-information, with exploration) does.

## 5. A collector that mixes privileged and predictor-driven choices step by step (added 2026-12-14)

**Why this case.** Section 2's range argument requires each cell's logged success to be fixed. The natural way it fails
is a collector whose coupling depends on the predictor. W9's policy rule is one. At every decision a privileged
component chooses with probability $\eta$; otherwise the predictor-driven same-information rule chooses. (The code calls
$\eta$ `lam`.)

**Model.** There is one decision situation. The take succeeds with interventional probability $q$, and the alternative
is worth $c$. The privileged component takes with probability $\pi_1$ in states where the take succeeds and $\pi_0$ in
states where it fails. It is informed if $\pi_1 > \pi_0$ and anti-informed if $\pi_1 < \pi_0$. The same-information
component takes with probability

$$
\alpha(p) = \varepsilon + (1 - \varepsilon)\,\operatorname{sigmoid}\!\big((p - c)/\tau\big),
$$

where $p$ is the current predictor, $\varepsilon$ is a floor and $\tau$ is a softness. W9's temperature is 0.05, and as
$\tau \to 0$ the rule becomes a threshold. In round 0 there is no predictor, and the component takes with a fixed
probability $\alpha_0$.

By Proposition E of the theory note, the data of a round whose same-information take probability is $\alpha$ have
logged success $s(\alpha) = \operatorname{sigmoid}(\operatorname{logit} q + \gamma(\alpha))$, with

$$
\gamma(\alpha) = \ln \frac{\eta\pi_1 + (1-\eta)\alpha}{\eta\pi_0 + (1-\eta)\alpha}
$$

(the code's `coupling`). In fresh mode (exact retraining on the round's data only) the generation map is

$$
p_{k+1} = F(p_k) = \operatorname{sigmoid}\big(\operatorname{logit} q + \gamma(\alpha(p_k))\big).
$$

Retention and a prior enter as in section 1 (`iterated.mixed_map`).

**Derived results.**

*The sign of the feedback is the sign of the coupling.* The take probability $\alpha$ is increasing in $p$.
Proposition E says $\gamma$ is decreasing in $\alpha$ for an informed component and increasing for an anti-informed one.
So $F$ is decreasing for an informed component (negative feedback) and increasing for an anti-informed one (positive
feedback).

*Informed: one fixed point.* A decreasing map of the unit interval has exactly one fixed point $p^*$. This is standard
one-dimensional dynamics, as is the rest of this paragraph. The fixed point is locally stable in fresh mode when
$|F'(p^*)| < 1$. When it is unstable, the iterates in these scenarios approach a period-2 cycle (scenario S7s). With
retention $R$, the slope of the map at a fixed point becomes

$$
F_R'(p^*) = \frac{n}{n + R}\,F'(p^*) + \frac{R}{n + R},
$$

where $n$ is the expected number of takes per round. Retention can therefore stabilise an unstable fixed point. In
scenario S7r the slope moves from −2.08 to +0.39.

*Anti-informed: monotone orbits, possibly bistable.* An increasing map has monotone orbits. Suppose round 1's
pessimistic predictor makes the same-information part take less than round 0 did. Then every later round is more
pessimistic still, which is amplification, until the next fixed point below.

*Bound.* The size of the coupling is at most its least-diluted value, $|\gamma(\varepsilon)|$, reached when the
same-information part takes only at its floor. The learned bias can never exceed it. For this collector this bound
replaces section 2's range.

*A unified rule.* For both signs, the bias in round $k+1$ is larger in size than in round $k$ exactly when the deploying
agent's same-information takes become rarer. With an informed collector, optimism increases takes and corrects itself.
With an anti-informed collector, pessimism reduces takes and feeds itself.

**Exact simulations** (`scenarios.py`, output `theory_ae_scenarios.json`). Unless stated, the privileged share is 0.5,
the floor 0.05, the softness 0.05, the threshold 0.5 and the round-0 take probability 0.5, in fresh mode.

| Scenario | Setting | Bias in round 1, nats | Bias at the end, nats | What happens |
|---|---|---|---|---|
| S6 | anti-informed, q 0.6, pi1 0.05, pi0 0.5 | −0.60 | −1.68 (bound −1.70) | amplification by 2.8 times in 5 rounds; the same-information agent almost stops taking (p 0.22 against q 0.6; take probability 0.05, regret about 9.5 points per visit) |
| S7 | informed, q 0.4, pi1 0.5, pi0 0.05 | +0.60 | +0.50 | damped alternation (slope −0.64); bias settles below its round-1 value; the agent takes wrongly (p 0.52) |
| S7s | as S7, softness 0.01 | +0.60 | cycle +0.36 / +0.88 | unstable fixed point (slope −2.08); in alternate rounds the bias exceeds its round-1 value |
| S7r | as S7s, retention 2000 | +0.60 | +0.45 | retention stabilises the fixed point (slope +0.39) |
| S8 | anti-informed, q 0.65 | −0.60 | −0.48 | three fixed points (p 0.27 stable, 0.45 unstable, 0.54 stable); from round 1 the exact loop reaches the upper stable point, where the bias is smaller than in round 1 but not zero |

**Finite samples (S9; revised after review finding 3).** Each round now draws $N$ episodes and fits the success
frequency. In the bistable setting S8, sampling noise can push a round's estimate below the unstable point 0.449. Below
it, positive feedback pulls the loop toward the lower, more biased point (bias −1.64). The runs are 200 independent
runs of 300 rounds each.

| Episodes per round | Share below the unstable point at round 40 | Share at round 300 | Share of rounds 101 to 300 below | Downward / upward crossings per run |
|---|---|---|---|---|
| 50 | 0.57 | 0.48 | 0.49 | 31.6 / 31.4 |
| 200 | 0.55 | 0.59 | 0.59 | 14.7 / 14.3 |
| 1000 | 0.34 | 0.92 | 0.81 | 1.7 / 0.8 |
| 5000 | 0.01 | 0.015 | 0.011 | 0.02 / 0.01 |

**Reading.**
- **Up to 200 episodes per round**, the sampling noise in one round (about 6 to 25 takes) moves runs back and forth
  across the boundary many times. The share below it is a snapshot of noise, not a choice of basin.
- **At 1,000 episodes per round**, crossings are rare. Runs that fall into the lower basin mostly stay, and the share
  in it grows with the horizon (0.34 at round 40, 0.92 at round 300). So a loop whose exact iteration settles at the
  less biased point ends, with noise, mostly at the more biased one. The lower basin is long-lived, not strictly
  absorbing.
- **At 5,000 episodes per round**, almost no run leaves the upper basin.

The 2026-12-14 draft's 40-round table and its claim that the lower basin is "absorbing" were wrong in this respect.

In the informed setting S7, noise only adds spread around the exact fixed point $p^* = 0.524$. Over rounds 21 to 60 of
100 runs, the median and interquartile range of the predictor are:

| Episodes per round | Median | Interquartile range |
|---|---|---|
| 50 | 0.539 | 0.458 to 0.630 |
| 200 | 0.528 | 0.486 to 0.574 |
| 1000 | 0.525 | 0.506 to 0.546 |
| 5000 | 0.525 | 0.516 to 0.534 |

These are reported on the probability scale, because the earlier log-odds summary depended on a clipping constant
(review finding 18).

## 6. Port to the house: W9's exact loop (added 2026-12-14)

**Setup** (`house_loop.py`, output `theory_ae_house_loop.json`, about 30 min on one CPU). The world is the house in
generator LR1, where the task line carries no information. The policy is W9's `SoftPolicy`: exploration 0.2, look value
0.2, temperature 0.05. It mixes in a privileged component step by step with probability 0.5, of one of two kinds:
- **informed:** B's privileged player;
- **anti-informed** (defined in `house_loop.py`): when the goal is not carried, it takes the goal object uniformly from
  the boxes where the take would fail.

The predictor of round $k$ is the **exact** logged conditional of round $k$'s policy (W9's `ExactLearner`, fresh mode),
and it drives round $k+1$'s same-information component. So these are population dynamics with no sampling error in the
predictor.

Four quantities are reported separately for each round's policy, by Monte Carlo over 2,000 fresh goal episodes:
- **visited states:** boxes looked into before the first goal take;
- **action selection:** goal takes per episode, and the same-information component's share of them;
- **available information:** the mean exact logged-minus-interventional log odds at the goal takes actually made, that
  is, the coupling in the data;
- **outcome frequencies:** the logged success of goal takes, and the share of episodes in which the goal is obtained.

The excess $E_k$ is exact, on W9's fixed probe set: 300 unsettled probes, set SHA-256 004b38b3….

Round 0 has no predictor. In the pre-registered setup, round 0's same-information component is B's same-information
player. A second start was added **post hoc**, after the first run had been read. In it, round 0 already uses the soft
rule, driven by the exact interventional predictor, so that from round 0 to round 1 only the predictor's error changes.

**Results, excess by round (nats):**

| Run | E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 |
|---|---|---|---|---|---|---|---|---|
| informed (pre-registered) | +2.21 | −0.11 | +0.66 | +0.23 | +0.58 | +0.29 | +0.57 | +0.32 |
| informed, soft-rule start (post hoc) | +1.33 | −0.08 | +0.64 | +0.18 | +0.62 | +0.24 | +0.59 | +0.28 |
| anti-informed (pre-registered) | −1.51 | −1.15 | −1.12 | −1.115 | −1.115 | −1.115 | −1.115 | −1.115 |
| anti-informed, soft-rule start (post hoc) | −0.86 | −1.08 | −1.11 | −1.114 | −1.115 | −1.115 | −1.115 | −1.115 |

**Results, behaviour of the policy in rounds 0, 1 and 7:**

| Run and round | Boxes looked into before the first goal take | Goal takes per episode | Same-information share of goal takes | Coupling at taken goal takes, nats | Logged success of goal takes | Goal obtained |
|---|---|---|---|---|---|---|
| informed, round 0 | 1.22 | 0.64 | 0.09 | +2.73 | 0.61 | 0.39 |
| informed, round 1 | 0.52 | 2.31 | 0.76 | −0.11 | 0.17 | 0.39 |
| informed, round 7 | 0.41 | 1.77 | 0.70 | +1.04 | 0.22 | 0.40 |
| anti-informed soft start, round 0 | 0.52 | 3.31 | 0.20 | −1.09 | 0.035 | 0.12 |
| anti-informed soft start, round 1 | 0.68 | 3.02 | 0.13 | −1.42 | 0.030 | 0.09 |
| anti-informed soft start, round 7 | 0.70 | 2.99 | 0.12 | −1.47 | 0.034 | 0.10 |

For reference, the same rule with no privileged component and the exact predictor obtains the goal in 0.20 of episodes.

**Comparison with the pre-registered predictions** (addendum of `theory_ae_preregistration_2026-12-14.md`):

| Prediction | Outcome |
|---|---|
| Informed: alternation (round 1 below round 0, round 2 above round 1) | **Holds** (+2.21, −0.11, +0.66), and the alternation continues, damped, to round 7 |
| Informed: rounds 1 and 2 both positive | **Fails**: E1 = −0.11. The coupling at the takes actually made is also slightly negative (−0.11) |
| Anti-informed: rounds 0, 1, 2 increasingly negative (amplification) | **Fails** in the pre-registered setup: −1.51, −1.15, −1.12, so the pessimism shrinks |
| Visited states, informed: fewer boxes looked into after an optimistic predictor | **Holds** (1.22, then 0.52) |
| Visited states, anti-informed: more boxes looked into after a pessimistic predictor | **Fails** in the pre-registered setup (0.86, then 0.73) |

**Why the anti-informed predictions failed, and the post hoc check.** In the pre-registered setup, round 0's
same-information component is B's player, which almost never takes before seeing the object. Round 1's soft rule takes
far more often, even with an accurate predictor: at an empty history six takes at about 0.08 compete with one look at
0.2, under temperature 0.05. Its share of goal takes rises from 0.03 to 0.11. By Proposition E that dilutes the coupling,
and the change of rule outweighs the predictor's error.

The prediction overlooked this confound. The post hoc soft-rule start removes it. Then the anti-informed loop shows the
predicted amplification, −0.86, then −1.08, −1.11 and −1.115, a 30% growth in size. The mechanism is visible directly:
- the same-information share of goal takes falls (0.20, 0.13, 0.12);
- the coupling at the takes made grows (−1.09, −1.42, −1.47);
- more boxes are looked into before taking (0.52, 0.68, 0.70).

This is a post hoc confirmation of the mechanism, not of the pre-registered prediction. Both anti-informed starts reach
the same value (−1.115 nats). Two starts cannot show that the fixed point is unique, so whether this setting is bistable
is not established.

**A pilot run, disclosed (review finding 4).** The pre-registration addendum was committed first. After that, a smoke
run of the anti-informed loop was made to check the code: 2 rounds, 16 probes, 20 episodes. Its output was read. It
showed the round-1 excess less negative than round 0's (−1.14 against −1.51). That output is what prompted the post hoc
soft-rule start, which was added before the full pre-registered run finished. The smoke output was not kept. All
commits of this session were local when made, because pushes were refused (see the handoff), so their timestamps carry
no external guarantee.

**The two privileged components are not mirror images (review finding 12).** B's informed player looks into boxes when
it does not know where the goal can be taken. The anti-informed component defined here never looks: it takes at every
step at which it chooses. The informed variant therefore has a look-based second channel (its non-take choices carry
evidence), and the anti-informed variant has none by construction. This asymmetry is relevant to the account of the
negative E1 below, and it limits any comparison of the two variants' sizes.

**Why E1 is negative in the informed loop.** This is post hoc and untested. Round 1's same-information component takes
in 76% of goal takes, so the goal-take channel is diluted almost to nothing. What remains is the privileged player's
non-take choices: it looks because it does not know a takeable box. These carry negative evidence about success. This
is the second channel of Proposition B, and when the first is diluted it dominates. The one-dimensional model of section
5 has no second channel, so it cannot produce a sign change.

**The four quantities.** Across rounds, all four move together, and none moves alone:
- visited states (fewer looks after optimism);
- action selection (more same-information takes);
- available information (weaker coupling);
- outcome frequencies (lower logged success).

The excess on fixed probes, which removes the visited-state change, follows the coupling in the data. That is what
Proposition E and W9's specification (section 2.4, item 2) say: for a perfect learner the visit frequencies cancel, and
only the choice probabilities along the queried history matter.

The share of episodes in which the goal is obtained hardly moves: 0.37 to 0.41 informed, 0.09 to 0.12 anti-informed.
The privileged component dominates success, so the predictor's error costs little *in this loop*. A same-information
user of these predictors would be affected differently (theory note, section 4.5).

**Limits.** These are population dynamics with an exact learner. The finite-sample effects of section 5 (S9) were not
simulated in the house. The probe set and behaviour statistics come from one fixed seed. Monte Carlo standard errors of
the behaviour statistics at 2,000 episodes are about 0.01 to 0.03.

## 7. What remains (updated 2026-12-14)

The handoff's list from 2026-12-13 is now done:
- the house port (section 6);
- a predictor-dependent collector (section 5);
- finite samples in the reduced world (S9).

The comparison with W9's toy run was not made. That run is an infrastructure test with a lookup-table learner, labelled
"not a finding", so its contraction rates would say nothing about these population dynamics.

Still open:
- finite samples in the house loop;
- a trained (not exact) learner in the house loop, whose compute W9's specification gates;
- a test of the second-channel account of the informed sign change (section 6), for example with a privileged component
  that never looks.
