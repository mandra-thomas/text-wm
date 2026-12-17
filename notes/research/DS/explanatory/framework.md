# Decision framework

Symbols are the code's. \(L\) is the score on the physical Yes/No question in `messages_for`: the action succeeds, or the workshop replies "Nothing happens." \(\tau\) is that condition's threshold (`tau_fpr10` for `pv10` and `vg10`, `tau_fpr20` for `pv20`, \(0\) for `pv0`), fixed from the condition's own dev failing scores before any test decision. `rank` is the proposer's order, rank 1 first; candidate lists are stored in that order. `works` is `is_feasible` at the latent state. `ctg` is `cost_to_go` of the goal item before the action; `ctg_after` is `cost_to_go` after `step`. As in `dep_env.py`,

\[
\mathrm{regret}=\max(0,\ 1+\mathrm{ctg\_after}-\mathrm{ctg}),
\qquad
\mathrm{useful}=\mathrm{works}\ \wedge\ (\mathrm{ctg\_after}<\mathrm{ctg}).
\]

Acceptance requires a finite score, matching `np.isfinite` in `choose_all` and `classify_change`. A non-finite score is not above \(\tau\). Argmax maps it to \(-\infty\).

Both policies in the performance identity start from the same initial state. Ranks on a candidate list are unique. Each displayed result has one label: identity, bound, testable hypothesis, or illustration. The identities are standard decision-theoretic facts, or the definition of this policy. Nothing below is offered as a new theorem. No new acceptance threshold is defined.

## 1. Goal-independent physical transition

Given the latent state \(z\) and the action \(a\), the workshop reply is `works`\((z,a)\). The task line is not an argument. `messages_for` asks this question and no other.

## 2. Legitimate goal-conditioned latent-state inference

The rendered history \(h\) settles action \(a\) when `works`\((z,a)\) takes one value on every latent state consistent with \(h\). When \(h\) does not settle \(a\), more than one reply is compatible with the text the model sees. A task line \(g\) can then change the posterior of \(z\) and, with the physical kernel held fixed, change \(P(\mathrm{works}=1\mid h,a,g)\). Dependence of that probability on \(g\) is ordinary conditioning on an unsettled history.

## 3. Goal-conditioned prediction distortion

When \(h\) settles \(a\), \(P(\mathrm{works}=1\mid h,a)\) is \(0\) or \(1\) for every task line. If the rendered history is held fixed and \(L\) still changes with the task line, the score has moved on a settled physical reply. The analyst later seeing `works` in a log is a different fact: settlement is about the history that was shown, not about the label stored beside it.

## 4. Goal-dependent action utility

`ctg`, `useful`, and `regret` depend on the goal item after the successor is fixed. `works` \(=1\) is feasibility. `useful` additionally requires the successor to cut `ctg`. `regret` charges one step plus the change in optimal remaining cost, floored at zero. The one-step remaining cost used below is the same accounting,

\[
C(i)=1+\mathrm{ctg\_after}(i).
\]

A feasible action with `ctg_after` \(\ge\) `ctg` has `useful` \(=0\) and `regret` \(\ge 1\). Feasibility, usefulness, and regret are three evaluations of an action at a goal. \(L\) is a score for the first of them only.

## 5. The map from scores to an action

For a condition with scores \(L\) and threshold \(\tau\),

\[
A(L,\tau)=\{i:L_i\text{ is finite and }L_i>\tau\}.
\]

Landing on \(\tau\) stays out of \(A\). The policies in `choose_all` are:

- `none`: the rank-1 candidate. Scores are unused.
- `pv` (`pv0`, `pv10`, `pv20`): walk in rank order and take the first member of \(A\). If \(A\) is empty, take rank 1.
- `argmax`: maximize \(L\), with non-finite scores at \(-\infty\). If several candidates share that value, take the earliest rank.
- `vg10`: if \(A\) is nonempty, minimize the key \((-\mathrm{useful},\ \mathrm{regret},\ \mathrm{rank})\) on \(A\). If \(A\) is empty, use `argmax`.

The leading coordinate of the `vg10` key is \(-\mathrm{useful}\), then `regret`, then `rank`. `useful`, `works`, and `regret` are oracle fields here; using them as a selection target is diagnostic.

`classify_change` labels an unchanged index as unchanged. On a change, the threshold policies use the priority fallback, then inflation, then suppression, then other. Fallback is an empty aware acceptance set together with a chosen rank of 1. The argmax branch has its own predicates and does not use that empty-acceptance label. The labels record how the chosen index moved. They do not record the sign of `regret`.

## 6. Closed-loop accumulation

The one-step decision cost at a logged state is a function of the chosen candidate: \(1-\mathrm{works}\), or `regret`, or \(C\). Episode `steps_used` counts executed steps. Those are different functions of the trajectory. The occupation identity below is the relation between a change of action and a sum of per-step costs. Fixed-trajectory scoring charges both actions on the logged states and does not step. Closed loop steps the successor.

# Identities

## Ranking reversal

**Label: identity.**

Standard fact for a unique maximizer of \((L,-\mathrm{rank})\). Candidate \(i\) beats \(j\), written \(i\succ j\), when \(L_i>L_j\), or when \(L_i=L_j\) and \(\mathrm{rank}(i)<\mathrm{rank}(j)\). If \(i\succ j\), the margin \(m=L_i-L_j\) is nonnegative, and \(m=0\) only with \(\mathrm{rank}(i)<\mathrm{rank}(j)\).

After \(L'_k=L_k+\delta_k\) with finite scores and finite perturbations, \(j\) beats \(i\) if and only if

\[
\delta_j-\delta_i>m
\qquad\text{or}\qquad
\delta_j-\delta_i=m\ \text{and}\ \mathrm{rank}(j)<\mathrm{rank}(i).
\]

Because ranks are unique, the winner among any finite set is the candidate that beats each rival. The executed argmax therefore changes if and only if at least one rival satisfies the display against the current winner.

Proof. \(L'_j-L'_i=-m+(\delta_j-\delta_i)\). The new score of \(j\) is strictly larger exactly when the perturbation exceeds \(m\), and the scores tie exactly when it equals \(m\). On a tie the earlier rank wins, so \(j\) takes the tie only when its rank is earlier. If the perturbation is smaller than \(m\), \(L'_i\) stays strictly larger. When \(m=0\), the original tie-break already has \(\mathrm{rank}(i)<\mathrm{rank}(j)\), so an equal perturbation keeps \(i\), and the winner changes exactly when \(\delta_j-\delta_i>0\).

## Acceptance set

**Label: identity.**

For pairs \((L,\tau)\) and \((L',\tau')\), index \(i\) lies in the symmetric difference of \(A(L,\tau)\) and \(A(L',\tau')\) if and only if the two predicates "finite and strictly above the threshold" disagree.

Proof. Disagreement of those predicates is the definition of belonging to exactly one of the two sets. With \(\tau\) held fixed, the indices that enter are those that move from not strictly above \(\tau\) to strictly above \(\tau\), and the indices that leave are the opposite move. A change of \(\tau\) across a fixed finite score is the same kind of crossing.

**Label: illustration.**

The band \(\{i:|L_i-\tau|\le 1/2\}\) is a different set. A score can sit in the band and keep its acceptance bit, and a score can cross \(\tau\) by more than \(1/2\) without ever meeting the band. The band is not \(A\), and it is not the symmetric difference.

## First-crossing policy

**Label: identity.**

Let \(r_1\) be the rank-1 index, and let \(f(A)\) be the min-rank member of \(A\) when \(A\) is nonempty and \(r_1\) when \(A\) is empty. This is `pv`. For acceptance sets \(A\) and \(A'\),

\[
f(A)\neq f(A')
\]

if and only if one of the following holds:

- both sets are nonempty and their min-rank members differ;
- exactly one set is empty, and the nonempty set's min-rank member is not \(r_1\).

So the chosen index changes only if the first accepted candidate changes, or one acceptance set is empty and the rank-1 fallback differs from the other side's choice.

Proof. If both sets are empty, \(f\) returns \(r_1\) twice. If both are nonempty, \(f\) is the first accepted candidate. If only one is empty, that side returns \(r_1\) and the other returns its first accepted candidate, so the indices differ exactly when that candidate is not \(r_1\). A change in membership behind a stable first acceptance leaves the index where it is. In particular, if one side is empty and the other side's first acceptance is already rank 1, the index stays at rank 1.

`vg10` does not use this fallback. On an empty acceptance set, `vg10` uses `argmax`, which is rank 1 only when rank 1 wins the argmax key.

## Performance difference

**Label: identity.**

Standard occupation identity for an additive cost. Let \(c(s,a)\) be the per-step cost, \(G=\sum_{t=0}^{T-1} c(s_t,a_t)\), and let

\[
\rho_\pi(s)=\mathbb{E}_\pi\Big[\sum_{t\ge 0}\mathbf{1}\{s_t=s\}\Big]
\]

be expected visit counts under a deterministic stationary policy. Then \(\mathbb{E}[G_\pi]=\sum_s\rho_\pi(s)\,c(s,\pi(s))\). For a baseline \(b\),

\begin{align*}
\mathbb{E}[G_\pi]-\mathbb{E}[G_b]
&=\sum_s\rho_b(s)\big[c(s,\pi(s))-c(s,b(s))\big] \\
&\quad+\sum_s\big(\rho_\pi(s)-\rho_b(s)\big)\,c(s,\pi(s)).
\end{align*}

The first sum is the immediate local gap under the baseline occupancy. The second sum is the occupancy-difference term.

Proof. Expand both expectations by the occupation measure and add and subtract \(\sum_s\rho_b(s)\,c(s,\pi(s))\).

The policy gap equals the baseline sum of immediate local gaps if and only if the occupancy-difference term is zero. Equal visit counts, \(\rho_\pi=\rho_b\), are a sufficient condition for that term to vanish. They are the condition fixed-trajectory evaluation assumes: both actions are scored on the logged states, and the environment is not stepped. They are not necessary. The term is one weighted sum, so distinct visit counts can cancel inside it.

Closed loop steps the successor of the executed action and does not assume \(\rho_\pi=\rho_b\).

The same textbook fact in advantage form uses the continuation. Let \(V_b(s)\) be the expected remaining recorded cost of following \(b\) from \(s\), with \(V_b(\mathrm{terminal})=0\), and let \(Q_b(s,a)=c(s,a)+\mathbb{E}[V_b(s')\mid s,a]\). The advantage is \(A_b(s,a)=Q_b(s,a)-V_b(s)\). Along a trajectory of \(\pi\),

\[
\sum_{t=0}^{T-1} c(s_t,\pi(s_t))-V_b(s_0)
=\sum_{t=0}^{T-1} A_b(s_t,\pi(s_t)),
\]

because the successor is a function of the state and the action, so \(Q_b\) uses that next value, and \(c(s_t,\pi)+V_b(s_{t+1})-V_b(s_t)\) telescopes with terminal value zero. Taking expectations,

\[
\mathbb{E}[G_\pi]-\mathbb{E}[G_b]=\sum_s\rho_\pi(s)\,A_b(s,\pi(s)).
\]

**Label: identity.** The advantage display weights states by \(\rho_\pi\) alone, and the local term already contains the future cost of \(b\). Replacing \(A_b\) by the immediate gap \(c(\cdot,\pi)-c(\cdot,b)\) drops that future and leaves the occupancy-difference term written above. For the step-cost \(c\equiv 1\), every immediate gap is zero and the whole difference of expected lengths is the occupancy term. A fail bit or a regret at a logged state is a different \(c\). Summing it on a frozen trajectory does not produce `steps_used`.

The identity applies to the sum that is recorded. A censored step count is that censored sum; the identity does not turn it into an uncensored cost-to-go.

What the archived logs identify.

- A fixed-trajectory row with \(L\), \(\tau\), `rank`, and with `works`, `useful`, `regret`, or `ctg` identifies the immediate gap at that frozen state. It identifies the first sum at the logged occupancy. It does not identify \(\rho_\pi-\rho_b\).
- A confirmatory candidate whose `regret` field is absent does not identify a regret gap. That field is not imputed.
- A closed-loop episode identifies the realized \(G\) of the policy that was executed (`steps_used`, fail counts, acceptance counts). That is the left-hand side for the policies that were run. The log does not split it into the baseline local sum and the occupancy-difference term, because the other policy was not executed on the same visits.
- A trace step with a nonempty `scores` object identifies the stored \(L\), \(\tau\), and acceptance bit on the realized trajectory. A step with `scores` `{}` has no logit and does not identify \(L\). Neither step identifies the other policy's occupancy.
- One-step replay, and a short unverified continuation, are not the closed-loop occupancy.
- Where a `steps_used` gate has failed, that contrast is not assessable and does not identify a closed-loop effect.

## Regret decomposition

**Label: identity.**

On a common set of states, the equal-occupancy case, write \(\Delta(s)=\mathrm{regret}(s,\pi(s))-\mathrm{regret}(s,b(s))\). Let \(H\) be the states where the action changes and \(\Delta>0\) (harmful reversals), \(B\) the states where the action changes and \(\Delta<0\) (beneficial reversals), and \(Z\) the states where \(\Delta=0\). Then

\[
\sum_s\Delta(s)=\sum_{s\in H}\Delta(s)+\sum_{s\in B}\Delta(s)+\sum_{s\in Z}\Delta(s),
\]

and the \(Z\) sum is \(0\). Every unchanged state has the same action and therefore the same `regret`, so it lies in \(Z\). A reversal with equal `regret` lies in \(Z\) as well. Dropping \(Z\) from the two reversal sums does not change the total: the net regret gap equals the harmful sum plus the beneficial sum.

Proof. Every real \(\Delta\) is positive, negative, or zero, so \(H\), \(B\), and \(Z\) partition the states. A sum splits over a partition. Each term on \(Z\) is zero. The same action stores the same `regret`, so an unchanged state cannot lie in \(H\) or \(B\).

This is linearity of a sum on a shared state set. It is not the `classify_change` partition. It is also not additivity across interventions. The code's `interaction_regret`\((R_{\mathrm{aware}},R_{\mathrm{first}},R_{\mathrm{second}},R_{\mathrm{union}})\) equals \(R_{\mathrm{first}}+R_{\mathrm{second}}-R_{\mathrm{aware}}-R_{\mathrm{union}}\), and that quantity is not assumed to be \(0\).

**Label: identity.** Algebraic expansion of that four-term expression.

# Sufficient conditions

Assumptions are stated before each claim. The claims are sufficient for their conclusions. The ranking and first-crossing identities above are the ones that are necessary and sufficient; the displays in this section are not characterizations.

## Half-gap stability of argmax

**Label: bound.**

Assumptions. Every score is finite. The policy is `argmax` with the earlier-rank tie-break. The leader \(i\) is strict: \(g=L_i-\max_{j\neq i}L_j>0\). Every candidate, including \(i\), is perturbed by \(|\delta_k|<g/2\).

Then \(L'_i>L'_j\) for every \(j\neq i\), so the argmax does not change.

Proof. \(L'_i-L'_j=(L_i-L_j)+(\delta_i-\delta_j)\ge g+(\delta_i-\delta_j)\). Each of \(|\delta_i|\) and \(|\delta_j|\) is strictly smaller than \(g/2\), so \(\delta_i-\delta_j>-g\). The new difference is therefore strictly positive. The tie-break is not reached.

The inequality is strict because a perturbation of size \(g/2\) can tie the runner-up, after which the earlier rank can change the winner. A shift larger than \(g/2\) applied to every score can leave the winner in place, so the bound is not the ranking-reversal identity. That identity is the exact pairwise condition.

## Suppressing a useful action

**Label: bound.**

Assumptions. The successor at the evaluated state is deterministic, and \(C(i)=1+\mathrm{ctg\_after}(i)\) is the cost of executing \(i\) and then continuing optimally. The baseline action \(a\) is useful, so \(\mathrm{ctg\_after}(a)<\mathrm{ctg}\) and \(C(a)<1+\mathrm{ctg}\). The policy executes a different action \(b\) with \(\mathrm{ctg\_after}(b)\ge\mathrm{ctg}\). Every useful action has \(C<1+\mathrm{ctg}\le C(b)\). For `vg10`, \(b\) minimizes \((-\mathrm{useful},\mathrm{regret},\mathrm{rank})\) on \(A\), so \(A\) contains no useful candidate and no feasible candidate with \(C<C(b)\). For `pv`, the first-crossing candidate is \(b\); a cheaper feasible candidate may still sit later in \(A\). The comparison is \(C\) at this state.

Then \(C(b)>C(a)\). Optimal-continuation remaining cost rises.

Proof. \(C(b)\ge 1+\mathrm{ctg}>C(a)\).

The condition is sufficient and not necessary. \(C\) can rise when the suppressed action was already not useful, if the replacement increases `ctg` by enough. And `pv` can execute a non-progress \(b\) while a cheaper feasible candidate remains accepted at a later rank; for `pv`, absence of that cheaper candidate is not required for the rise.

The display raises \(C(b)-C(a)\) at one state. `steps_used` moves with that gap only after the occupancy-difference term is included.

## Feasible, not useful, replaced by progress

**Label: illustration.**

Assumptions. Membership in \(A\) is a threshold on \(L\), and \(L\) scores `works`, the question in `messages_for`. `useful` is not that event. This is feasibility-only acceptance: `works` \(=1\) can hold with `useful` \(=0\). The executed action changes from such an \(a\) (\(\mathrm{ctg\_after}(a)\ge\mathrm{ctg}\)) to a \(b\) that makes progress (`useful` \(=1\)).

Then \(C(b)<1+\mathrm{ctg}\le C(a)\), so the one-step cost falls. Under a continuation that visits the same later states, the occupation identity gives the trajectory cost the same decrease, and the step count falls with it. If the successor under \(b\) has a longer visit count, the occupancy-difference term can exceed that one-step saving, and the step count can rise. Both signs are compatible with the same local replacement. The shared-visit decrease is the occupation identity; the closed-loop sign is that identity with the occupancy term left in.

## Empty acceptance under pv

**Label: illustration.**

Assumptions. The policy is `pv`, and \(A\) is empty.

Then the executed index is \(r_1\), by the first-crossing identity. If that candidate fails, the episode's fail count gains one. The successor is whatever `step` returns; it may be the same state. The next acceptance set is computed from the next scores. Those scores may accept a candidate, so the following step can advance, and they may accept nothing again. One failed fallback fixes one executed step. It does not fix the next acceptance set, so it does not by itself make later errors follow.

# Why margin-to-tau is none of these conditions

Margin-to-tau, inside a state, averages \(L\) over candidates with `works` \(=1\), subtracts the average of \(L\) over candidates with `works` \(=0\), and records the fractions of failing candidates and of useful candidates that fall in the band \(|L-\tau|\le 1/2\).

- The average difference pools scores inside feasibility classes. The ranking-reversal margin is \(L_i-L_j\) for the pair the policy orders, and the half-gap bound uses the leader minus the next score. `rank` does not appear in the class means. A large feasibility separation is compatible with a small margin between the chosen candidate and the candidate that would replace it, including a tie.
- The band \(|L-\tau|\le 1/2\) is the set in the acceptance illustration. Belonging to the band is not the predicate \(L>\tau\), and it is not the event that this predicate flips when the task line or the threshold changes.
- Empty acceptance is a branch of the first-crossing identity: `pv` then executes rank 1. The class-mean margin and the two band fractions have no term that turns on when \(A\) is empty. A positive feasibility margin is compatible with every finite score lying at or below \(\tau\).
- The statistic separates feasibility scores. The fail-count estimand is the `works` bit of the executed index. The regret estimand is `regret` of the executed index. Both depend on which index the policy selects. Two states with the same class-mean margin can execute different fail bits and different regrets. The class-mean margin equals neither estimand.

# What is standard

Textbook, and not special to this environment: the pairwise condition for an argmax of \((L,-\mathrm{rank})\) to move, ties included; the half-gap sufficient bound that keeps a strict leader in front; the fact that a strict superlevel set changes exactly on the coordinates whose predicate flips; the occupation identity for an additive cost, with baseline occupancy on the immediate gaps and an occupancy-difference term when that weighted sum is not zero; the advantage form of the performance difference, which telescopes the continuation; linearity of a sum of per-state regret gaps once the states are shared.

Specific to this policy and this proposer: `pv` selects the first rank whose finite score clears \(\tau\) and, when none clears it, selects rank 1. `argmax` ignores \(\tau\). `vg10` reorders only the accepted set, by \(-\mathrm{useful}\), then `regret`, then `rank`, and on an empty accepted set uses `argmax` rather than rank 1. The score being thresholded is a feasibility log-odds from `messages_for`, while `regret` and `useful` depend on `ctg`. When the proposer offers an action that works and does not cut `ctg`, a threshold that is right about `works` still admits an action with positive `regret`. The sign of the one-step cost when that action is dropped depends on whether the rejected action was useful or only feasible. The closed-loop step count then adds the occupancy-difference term, which fixed-trajectory scoring sets aside by not stepping the environment.
