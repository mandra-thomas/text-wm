# Predictions written before reading: DR3's model excess by history length (2026-12-14)

**Summary in plain words.** DR3 trained language models on data where a player's choice to take an object is coupled
to whether the take will succeed (informed arm rp1) or will fail (anti-informed arm rm1). The models learned the
anti-informed coupling more fully (in natural-log odds, "nats") than the informed one. One account says this side
asymmetry is a history-length effect. It holds that on probes with an empty history, where the exact excess is the same
size on both sides, the models learn both sides equally. This note fixes the predictions and a decision rule for that
account and for two rivals. It does so before this session opens DR3's committed per-length model metrics.

## What was and was not known when this was written

- **Known.** DR3's pooled results: the slope 0.896, rm1's excess −1.864, rp1's +1.31, and the pooled per-side
  fractions 0.96 and 0.83. Also two sentences elsewhere: DR3p's design says "the history gradient of their excess is 1.4
  to 2 times the exact one", and a heading in `DR3_results.md` says the model's excess "changes with history length
  more than the conditional does". So the *direction* of the length gradient was known. The prediction about the slope
  (rule R4 below) is therefore **not blind**.
- **Not known.** No per-length model value had been opened, in particular none for length 0. Rules R1 to R3 concern the
  length-0 asymmetry and are blind in that sense. The data already exist (DR3, commit 35904ff), so this is a
  prediction written before reading, not one written before the data existed.
- **Exact inputs.** The exact excess by length comes from the exact (model-free) section `exact_excess_by_length` of
  `DR3_metrics.json`. The code is `wf/research/theory_ae/prereg.py`.

## Quantity

Let $E_L(a)$ be DR3's per-seed model excess in arm $a$ on unsettled probes whose history has length $L$. These are the
secondary metrics `a|E_len<L>`. Define the side asymmetry as

$$A_L = E_L(\mathrm{rp1}) + E_L(\mathrm{rm1}) - 2\,E_L(\mathrm{r0}).$$

The last term removes any goal offset common to all arms. $A_L$ is computed per seed and then summarised as the mean
with a 95% $t$ interval over the 23 complete seeds. The exact counterpart is $A^{x}_L = x_L(\mathrm{rp1}) +
x_L(\mathrm{rm1})$. Its values are 0.004, −0.151, −0.281, −0.418, −0.492 and −0.599 nats for $L = 0, \dots, 5$.

## Three hypotheses and their predictions

- **H-uniform** (P-shrink with $1 - \lambda = 0.896$ at every length). It predicts that the model's $A_L$ is 0.896 times
  the exact value: 0.003, −0.136, −0.252, −0.374, −0.441 and −0.537. The slope of $A_L$ on $L$ is then −0.107 per step.
- **H-side** (constant side-specific fractions, 0.83 informed and 0.96 anti-informed, at every length). It predicts
  −0.267, −0.392, −0.493, −0.602, −0.654 and −0.734, with a slope of −0.092 per step.
- **H-length** (the asymmetry is a history-length effect). It predicts that the length-0 asymmetry lies within ±0.10 of
  zero, and that the slope is more negative than H-uniform's −0.107.

## Decision rule (fixed now)

- **R1.** Suppose the 95% interval of $A_0$ contains 0 and excludes −0.267. Then H-side is rejected at length 0, and
  H-length (with H-uniform) is supported at length 0.
- **R2.** Suppose the interval contains −0.267 and excludes 0. Then H-length fails at length 0.
- **R3.** Any other outcome is "not determined at length 0".
- **R4 (not blind).** Compute the per-seed least-squares slope of $A_L$ on $L$. If its 95% interval lies below −0.107,
  read "steeper than uniform". If the interval contains −0.107, read "consistent with uniform".

The comparison is in `theory_agent_experience.md`, section 4.6. It is written after this file was committed.

## Addendum (written before the house loop was implemented or run): iterated learning in the house

**What was known.** Nothing from any house iterated run had been read. The W9 toy run (`W9_toy_infrastructure_test.json`)
uses a lookup-table learner and is labelled "not a finding"; its per-round values were not opened. W9's specification
(section 2.4, item 2) reports that a reviewer's check under its version-1 threshold rule found the excess *shrinking*.
The reduced-world result behind these predictions is derived in `iterated_learning_dynamics.md`, section 5. It was
simulated before this addendum in the reduced world only.

**Setup to be run.** The world is the house in generator LR1, where the task line carries no information. Each round uses
the exact (population) learner, which is W9's `ExactLearner` of the round's policy, in fresh mode. The policy is W9's
`SoftPolicy` (exploration 0.2, look value 0.2, temperature 0.05). At every non-exploratory step it hands the choice to a
privileged component with probability 0.5 and otherwise to the predictor-driven same-information component. There are
two variants of the privileged component:
- **informed**, which is B's privileged component;
- **anti-informed**, which takes the goal object uniformly from the boxes where the take would fail.

The quantity is the excess $E_k$ of the round-$k$ predictor on W9's fixed probe set, averaged over unsettled probes
(nats). Round 1 is the first round that trains on data collected with a predictor in the loop.

**Predictions.** The dilution lemma says that, with the step-level mixture, the coupling in the next round's data
weakens when the same-information component takes more often, and strengthens when it takes less.

- **Informed (negative feedback).** The round-0 predictor is optimistic on goal takes, so the next policy takes more and
  dilutes the coupling. Predicted: $E_1 < E_0$ and $E_2 > E_1$, an alternation. Both are positive.
- **Anti-informed (positive feedback, amplification).** The round-0 predictor is pessimistic, so the next policy takes
  less and the anti-informed component's share of the takes grows. Predicted: $E_0 > E_1 > E_2$, all negative, so
  $|E_k|$ grows. The growth is bounded by the undiluted coupling of the anti-informed component.
- **Visited states.** The informed variant looks into fewer boxes before its first goal take in the round after an
  optimistic predictor. The anti-informed variant looks into more boxes after a pessimistic one.

## Corrections after review (2026-12-14; appended, the text above is left as committed)

**1. The blind status is overstated (review finding 2).** The section "What was and was not known" says that only the
*direction* of the length gradient was known. In fact `DR3_results.md` section 8 contains a numeric table of each arm's
model "length gradient": the excess at length 0 minus its mean at lengths 3 to 5, computed from the same per-length
metrics. For rp1 it is +1.04 and for rm1 −0.39. The first session's author had read that file. This session's author
had seen only the table's header line, in a search result, not its values. Those two numbers imply

$$
A_0 - \tfrac{1}{3}\left(A_3 + A_4 + A_5\right) \approx 1.04 - 0.39 = 0.65 ,
$$

up to the small r0 correction. H-side implies 0.40 for this quantity and H-uniform 0.45. So the known table already
disfavoured H-side's length profile. Rule R1 is therefore **partly informed**, not blind.

**2. Commit order.** Commits 15a1a3d and 9737438 were made locally. Pushes to the remote were refused for the whole
session (HTTP 403), so their timestamps carry no external guarantee.

**3. A pilot run before the house loop's full run (review finding 4).** After the addendum was committed, a smoke run of
the anti-informed house loop was made to check the code: 2 rounds, 16 probes, 20 episodes. Its output was read. Round
1's excess was less negative than round 0's. This prompted the post hoc soft-rule start reported in
`iterated_learning_dynamics.md`, section 6.

**4. Notation (review finding 17).** The symbol $x_L(a)$ denotes the exact excess of a perfect learner of arm $a$'s
data on unsettled probes of history length $L$. It is taken from `exact_excess_by_length` in `DR3_metrics.json`.

The addendum's list items contain inequalities in LaTeX, which the note-writing rules exclude from lists. They are left
as committed, because this file is a record of what was fixed before reading.
