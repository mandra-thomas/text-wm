# W8b: is the task line's cost specific to the privileged-data models?

**Status: post hoc.** Designed on 2026-12-12, after W8's results ([W8_results.md](W8_results.md)) were read, and frozen
before any W8b episode was run. Approved by the coordinator with a cap of 0.6 GPU-h. Changes after the freeze tag go to
`W8_deviations.md`, dated, before the affected results are read.

## 1. Question

In W8, asking B's privileged-data models (P) with the task line, instead of without it, cost the planner 5.6 points of
expected success (95% interval +3.9 to +7.2; test T3). W8 could not say whether that cost comes from training on
privileged data, because no other arm was asked without the task line. W8b asks:

> Is the task line's cost to the planner larger for models trained on the privileged player's episodes (P) than for models
> trained on the same-information player's episodes (S)?

S is the comparator because its training data carry no excess dependence on the task line, and in W8 its models were
competent (cost against the exact planner 1.3 to 1.6 points). It also has no exposure issue in this measure: the line cost
is computed within each arm, on the same episodes, so training coverage of settled failures cancels within the arm.

**What a difference would and would not show.** P and S differ in what their players knew, and also in which actions the
players took. So P minus S is the combined effect of training on P's data rather than S's (as in B's design), not the
information alone.

## 2. Design

Everything is W8's frozen code and configuration (`research-W8-design-frozen-2026-12-11`), unchanged, with two exceptions:

- **Fresh episodes.** Each training seed $k$ uses episode set $3027 + k$ (W8 used $2027 + k$, and 2026 for its simulation),
  1,000 episodes per seed, shared by every arm and deployment of that seed. A test checks that no episode repeats W8's.
- **Every arm both ways.** All 15 restored models (arms P, S, PR, Q, R; LR9; seeds 0 to 2) are asked with the task line and
  without it ("explore the house"): 30 closed-loop runs.

The planner, prompts, scorer, scoring check, outcome (expected success) and episode construction are W8's. The loop is
W8's `lm_loop`, run through `wf/research/w8b/loop.py`, which only sets the episode seed.

## 3. Estimand and test

For arm $a$, training seed $s$ and episode $i$, let $x_{a,s,i}^{\text{with}}$ and $x_{a,s,i}^{\text{without}}$ be the
expected success with and without the task line. The *line cost* is

$$c_{a,s,i} = x_{a,s,i}^{\text{without}} - x_{a,s,i}^{\text{with}},$$

positive when the line costs. The primary estimand, per seed, is the mean over episodes of

$$d_{s,i} = c_{\text{P},s,i} - c_{\text{S},s,i},$$

paired by episode. The test is a two-sided one-sample t on the three seed means (2 degrees of freedom). It is the only
primary test, so there is no multiplicity correction.

**Readings (fixed now).**

- **Comparator not adequate:** S is not competent in every seed, so no other reading is given. *Competent* means that S's
  models asked without the task line cost the planner at most 5 points against the exact planner (95% upper bound), W8's
  control rule.
- **Difference (worse) or (better):** p at most 0.05.
- **No difference:** not a difference, and the unadjusted 90% interval lies within ±2 points (W8's margin).
- **Not determined:** anything else.
- **Not computed:** fewer than three seeds. Never read as no difference.

If the seeds disagree in sign, that is stated first.

**Precision.** In W8 the per-episode spread of P's line cost was 0.15 to 0.16, and its seeds gave 5.2, 6.4 and 5.2 points. With
1,000 episodes, sampling adds about 0.7 points of error to each seed's interaction. If S's line cost is near 0, a true
5-point interaction gives t well above 4.3; a 3-point one is likely, but not certain, to read as a difference.

**Controls on the same episodes (owner's requirements, 2026-12-12, adopted before the freeze).** Every arm is run with and
without the task line on the same episodes (above). On those episodes the *oracle* planner (exact interventional
predictions with the task line) and the *goal-free* planner (exact predictions without it) are also run, on CPU. In this
world the two choose identically (W8, section 6), so the goal-free control should cost 0. Any other value is reported as
found.

**Classification of lost episodes (descriptive, rule fixed now).** For every model asked with the task line, each episode it
loses (realised failure) is placed in exactly one class:

1. **Oracle also fails.** The oracle planner loses the same episode. This is a failure of the planner or the world, not of
   prediction.
2. **Line-mediated.** The oracle wins. At the first step where the two planners' actions differ (their histories are
   identical up to that step), the same model is asked again *without* the task line. If the planner would then have taken
   the oracle's action, the decisive wrong choice followed a prediction moved by the task line.
3. **Not from the line.** The oracle wins, but without the task line the model would still not have chosen the oracle's
   action there. This is a prediction error that the task line did not cause.

Reported per arm and seed: counts, and line-mediated losses per 100 episodes. The rule looks at the first divergence only,
so a later line-driven error after an earlier unrelated one is counted as "not from the line". The extra GPU work (one
re-query per lost episode that the oracle wins) runs after all 30 closed-loop runs.

**Secondary (descriptive; no reading of difference).** P's line cost minus PR's, Q's and R's, each with its comparator's
competence beside it (in W8, PR seed 0 and all Q seeds were not competent with the task line). Also, for every arm: its line
cost, its cost with and without the line, and its strict settled-failing takes.

## 4. Outcome to interpretation

| Result | Meaning |
|---|---|
| Difference (worse) | The task line costs the planner more for models trained on the privileged player's data than on the same-information player's: W8's T3 is attributable to the training data (information and actions together), not to asking any trained model with a task line. |
| No difference | The task line costs both about equally (within 2 points): W8's T3 is not specific to privileged training. |
| Difference (better) | The line costs S's models more than P's. |
| Not determined | Three seeds could not tell; the interval is given. |
| Comparator not adequate | S's planner is poor in some seed; no reading. |

**What this cannot show:** the information alone (P and S also differ in actions); anything beyond B's 1B LR9 models, this world
and this planner configuration. Exposure is engineered, as in W8.

## 5. Gate, cost and jobs

**Gate**, as in W8 (`wf/research/w8/gate.py`, unchanged), on W8b's fresh episode sets. Every criterion must hold at the
frozen commit:
- a CPU smoke that swaps adapters (P, then PR, then P without the line), including the divergence pass;
- scoring checks for P and PR;
- the batched loop matches episodes run one at a time;
- all 15 adapters match the archive's SHA-256;
- availability of at least 50%;
- consequence of at least 10%.

**Jobs:** three queue slots.
1. One CPU job: tests, reference sets, smoke, gate.
2. One GPU job (A100, H100 or H200; the L40S is left out to fit the limit), time limit 35 minutes, 0.58 GPU-h reserved within the 0.6 cap. It runs only if
   the CPU job succeeds and `gate.json` passes.
3. One CPU analysis job, after both, whatever happened.

**Expected time:** about 15 minutes on an H200, at W8's measured rate. P and S run first, so a time
limit can cost only the secondary arms. **Retries:** one, for infrastructure failure only.
