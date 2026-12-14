# Iterated learning from agent experience: exact dynamics in a small house-like world (W9, exploratory)

**Status (2026-12-13).** Exploratory, CPU only, not reviewed. Written under a hard time limit (see
`theory_HANDOFF.md`). Code: `wf/research/theory_ae/iterated.py` (the loop) and `wf/research/theory_ae/scenarios.py`
(the scenarios; output `theory_ae_scenarios.json`, about one second). Tests: `tests/research/test_theory_ae.py`. This
note does **not** use W9's house infrastructure (`wf/research/iterated/` on `origin/research/W9-iterated`), which is not
on this branch; it uses a reduced world with the same three ingredients (decision situations, a threshold agent,
exact retraining). Porting the analysis onto W9's exact house loop is listed as remaining work in the handoff. No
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

No **amplification** beyond the one-round logged bias occurs in this model class (proved below, for any pooling of
situations and any take rates, as long as each situation's logged success is fixed). Amplification would need logged
successes that depend on the predictor, for example a collector whose coupling or private information depends on the
predictor's error; that case was not built.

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
\rho = \frac{R}{N a + R + A}.
$$

Its fixed point is $p^* = (N a\, s + A\, p_0)/(N a + A)$, which is the logged success $s$ when $A = 0$. The fixed
point is consistent (an actual fixed point of the full map) only if it lies in the region that produced it: above $c$
for $a = 1$, at or below $c$ for $a = \varepsilon$.

- *Correction, and its asymmetry.* With $A = 0$ and $\beta = 0$, the fixed point is $q$ in either region. Above $c$
  the contraction factor is $R/(N + R)$; below, $R/(N\varepsilon + R)$. With $N = 1000$, $R = 900$ and
  $\varepsilon = 0.05$ these are 0.474 and 0.947. From 0.9 the loop converges in 36 generations; from 0.3 in 55, of
  which about 20 are spent below the threshold at the slow rate, after which the fast rate applies (convergence
  tolerance: successive iterates within 1e-12). With $R = 0$ both are corrected in one or two generations, so the
  asymmetry needs retention.
- *Lock-in without exploration.* With $\varepsilon = 0$ every $p \le c$ is a fixed point with slope 1 (neutrally
  stable): the error is preserved for ever, with regret $q - c$ per visit (10 points in scenario S1 with $q = 0.6$,
  $c = 0.5$).
- *Bistability from a prior.* With $A > 0$ there are two candidate fixed points, a low one
  $p_{\text{lo}} = (N\varepsilon q + A p_0)/(N\varepsilon + A)$ and a high one $p_{\text{hi}} = (N q + A p_0)/(N + A)$.
  Both are stable whenever $p_{\text{lo}} \le c < p_{\text{hi}}$. With $q = 0.6$, $c = 0.55$, $p_0 = 0.5$,
  $\varepsilon = 0.01$, $N = 1000$ and $A = 100$, these are 0.509 and 0.591: the loop started at 0.3 locks in with regret
  5 points; started at 0.9, it ends at 0.591 and takes correctly (scenarios S4, S5; test
  `test_prior_makes_loop_bistable`). Written out, the low point exists when the prior's pull outweighs the explored
  data, and the high point exists when the full data outweigh the prior (the two conditions are displayed below this
  list). If only the first holds, the loop locks in from every start; if only the second holds, it corrects from every
  start.
- *Preservation under a privileged collector.* With $\beta \ne 0$ the fixed point is $s = \operatorname{sigmoid}
  (\operatorname{logit} q + \beta)$; the learned bias equals the one-round logged bias. With $\beta = \ln 8$ and
  $q = 0.3$, the fixed point is 0.774, and a same-information user of that predictor takes where it should not (regret
  20 points per visit); with $\beta = -\ln 8$ and $q = 0.6$ it is 0.158, and the user never takes (10 points). The
  anti-informed case combines preservation with lock-in: the collector itself stops taking, so convergence runs at the
  slow rate 0.947.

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
$s_i$ does not depend on the predictor. The error relative to $q$ can never exceed the largest of the initial error, the logged bias and the prior's
offset. Amplification beyond those requires that $s_i$ or $a_i$ depend on the predictor in a way that pushes
$s_i$ further out each round, which needs a collector whose coupling is a function of the predictor's error.

**Coarse learner: composition and cycles.** Two cells with $q = (0.9, 0.2)$, equal weights, pooled into one class, cue
$\sigma = (+\sigma_0, -\sigma_0)$, $c = 0.5$, $\varepsilon = 0.05$, no replay. The poor cell is taken exactly when
$p > p_\sigma = \operatorname{sigmoid}(\operatorname{logit} c + \sigma_0)$. If both cells are taken, the update gives
the visit mean 0.55; if only the good one, the take-weighted mean
$(0.5 \cdot 0.9 + 0.025 \cdot 0.2)/0.525 = 0.867$. Therefore:

- if the switching point $p_\sigma$ lies below 0.55 ($\sigma_0 = 0$), the fixed point is 0.55, the agent takes in both
  cells, and the regret is 15 points (it takes the poor cell);
- if $p_\sigma$ lies above 0.867 ($\sigma_0 = 3$, $p_\sigma = 0.953$), the fixed point is 0.867, the agent takes only
  the good cell, and the regret is 0 (apart from exploration);
- if $0.55 < p_\sigma < 0.867$ ($\sigma_0 = 1$, $p_\sigma = 0.731$), **there is no fixed point**: the iterates alternate
  between 0.867 and 0.55 (period 2), and the agent alternates between correct behaviour and taking the poor cell
  (regret alternating 0 and 15 points). With replay the cycle persists around $p_\sigma$ with smaller amplitude
  (period 2 at $R = 500$, period 3 at $R = 2000$; scenario S3r).

The fixed point at 0.867 is "biased" against the visit-weighted target 0.55 but correct for the agent's own takes,
which is Proposition A of the theory note in miniature: a predictor fitted to the data of the policy that will use it
is right for that policy and wrong for any other.

## 3. Relation to existing theory

This is performative prediction (Perdomo, Zrnic, Mendler-Dünner and Hardt 2020, ICML): the data distribution depends on
the deployed predictor, and repeated retraining is their repeated risk minimisation. Their convergence results assume a
distribution map that is Lipschitz in the model's parameters; the threshold agent here is not, which is why cycles
appear. Lock-in of a pessimistic estimate under greedy action is the "incomplete learning" of myopic policies known in
bandits and dynamic pricing (for example Harrison, Keskin and Zeevi 2012, *Management Science*; this citation is from
memory and its exact title should be checked). Runaway feedback when data are collected where the model points is
discussed by Ensign et al. (2018, FAT*) for predictive policing. Training on a model's own generated outputs
(Shumailov et al. 2024, *Nature*, "model collapse") is a different loop: there the observations come from the model,
here from the real environment. What is specific here is the privileged-collector case: the bias the loop preserves is
the selection bias of section 1.3 of the theory note, not an estimation error, so no amount of on-policy retraining by
the same collector removes it; only a change of collector (same-information, with exploration) does.

## 4. What remains

Port to W9's exact house loop (multi-step, so visited states change with the policy); add a collector whose coupling
depends on the predictor (the amplification case); add finite-sample noise; and compare the house-world contraction
rates with W9's toy run. See `theory_HANDOFF.md`.
